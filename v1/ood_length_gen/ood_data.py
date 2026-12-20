"""Paired MSD & LSD math dataset generator (+1..+4 OOD 8-11 digit carry/borrow panels)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np

# Reuse locked tokenizer & carry mechanics cleanly from v1/arith_scaling_30m
THIS_DIR = Path(__file__).resolve().parent
PR8_DIR = THIS_DIR.parent / "arith_scaling_30m"
if str(PR8_DIR) not in sys.path:
    sys.path.insert(0, str(PR8_DIR))

from math_data import (
    WORD_TEMPLATES,
    canonical_bucket,
    classify_carry_error,
    count_max_borrow_chain,
    count_max_carry_chain,
    in_split,
    _gen_borrow_chain_sub,
    _gen_carry_cliff_add,
    _gen_ordinary_add,
    _gen_ordinary_sub,
)
from tokenizer_util import (
    EOS_TOKEN,
    build_single_digit_bpe_tokenizer,
    load_tokenizer,
    save_tokenizer_with_meta,
    verify_single_digit_invariants,
)
from ood_config import VOCAB_SIZE


def rev_digits(n: int) -> str:
    """Bijective LSD-first digit string for non-negative integer n."""
    return str(n)[::-1]


def unrev_digits(s: str) -> str:
    """Invert LSD-first digit string back to canonical MSD-first string."""
    return s.strip()[::-1]


def format_problem(
    kind: str,
    a: int,
    b: int,
    ans: int,
    digit_order: str,
    word_meta: Tuple[str, str, str, str, int] | None = None,
) -> Tuple[str, str]:
    """Return (prompt, answer_str) in either MSD-first or LSD-first digit order."""
    fmt = (lambda x: str(x)) if digit_order == "msd" else rev_digits
    if kind == "add":
        return f"Add: {fmt(a)} + {fmt(b)} = ", fmt(ans)
    if kind == "sub":
        return f"Sub: {fmt(a)} - {fmt(b)} = ", fmt(ans)
    if kind == "word":
        assert word_meta is not None
        place, item, verb_add, verb_sub, c = word_meta
        prompt = (
            f"Word: A {place} held {fmt(a)} {item}. It {verb_add} {fmt(b)} {item} and "
            f"{verb_sub} {fmt(c)} {item}. Final {item} = "
        )
        return prompt, fmt(ans)
    raise ValueError(f"Unknown kind: {kind}")


def sample_paired_math_train_texts(
    n_examples: int,
    seed: int,
    digit_choices: Sequence[int] = (4, 5, 6, 7),
) -> Tuple[List[str], List[str]]:
    """Generate IDENTICAL underlying train problems formatted in both MSD and LSD order."""
    rng = np.random.default_rng(seed)
    msd_texts: List[str] = []
    lsd_texts: List[str] = []
    for _ in range(n_examples):
        u = float(rng.random())
        d = int(rng.choice(digit_choices))
        if u < 0.35:
            a, b = _gen_ordinary_add(rng, d, "train")
            ans = a + b
            pm, am = format_problem("add", a, b, ans, "msd")
            pl, al = format_problem("add", a, b, ans, "lsd")
        elif u < 0.60:
            a, b = _gen_ordinary_sub(rng, d, "train")
            ans = a - b
            pm, am = format_problem("sub", a, b, ans, "msd")
            pl, al = format_problem("sub", a, b, ans, "lsd")
        elif u < 0.75:
            a, b, _, _ = _gen_carry_cliff_add(rng, d, "train")
            ans = a + b
            pm, am = format_problem("add", a, b, ans, "msd")
            pl, al = format_problem("add", a, b, ans, "lsd")
        elif u < 0.85:
            a, b, _ = _gen_borrow_chain_sub(rng, d, "train")
            ans = a - b
            pm, am = format_problem("sub", a, b, ans, "msd")
            pl, al = format_problem("sub", a, b, ans, "lsd")
        else:
            wd = int(rng.choice([4, 5, 6]))
            place, item, v_add, v_sub = WORD_TEMPLATES[int(rng.integers(0, len(WORD_TEMPLATES)))]
            while True:
                if rng.random() < 0.6:
                    a, b, _, _ = _gen_carry_cliff_add(rng, wd, "train")
                else:
                    a, b = _gen_ordinary_add(rng, wd, "train")
                mid = a + b
                c = int(rng.integers(10 ** (wd - 1), min(mid - 1, 10 ** wd)))
                if in_split(canonical_bucket("word", a, b, c), "train"):
                    ans = mid - c
                    wmeta = (place, item, v_add, v_sub, c)
                    pm, am = format_problem("word", a, b, ans, "msd", wmeta)
                    pl, al = format_problem("word", a, b, ans, "lsd", wmeta)
                    break
        msd_texts.append(f"{pm}{am}\n")
        lsd_texts.append(f"{pl}{al}\n")
    return msd_texts, lsd_texts


def build_ood_eval_panels(seed: int = 202688) -> Dict[str, List[Dict[str, object]]]:
    """Build locked ID (4-7d) + OOD (+1=8d, +2=9d, +3=10d, +4=11d) + probe panels (buckets 95-99)."""
    rng = np.random.default_rng(seed)
    panels: Dict[str, List[Dict[str, object]]] = {}

    def make_item(task, kind, digits, a, b, ans, boundary=None, offset=None, side=None, wmeta=None):
        pm, am = format_problem(kind, a, b, ans, "msd", wmeta)
        pl, al = format_problem(kind, a, b, ans, "lsd", wmeta)
        return {
            "task": task,
            "kind": kind,
            "digits": digits,
            "a": a,
            "b": b,
            "answer": str(ans),  # canonical MSD integer string
            "prompt_msd": pm,
            "answer_msd": am,
            "prompt_lsd": pl,
            "answer_lsd": al,
            "boundary": boundary,
            "offset": offset,
            "side": side,
        }

    # 1. ID Carry-Cliff Add (2,000) & Borrow-Chain Sub (1,000)
    cc_add = []
    for d in (4, 5, 6, 7):
        for side in ("below", "above"):
            for _ in range(250):
                a, b, bnd, off = _gen_carry_cliff_add(rng, d, "test", side=side)
                cc_add.append(make_item("carry_cliff_add", "add", d, a, b, a + b, bnd, off, side))
    panels["carry_cliff_add"] = cc_add

    bc_sub = []
    for d in (4, 5, 6, 7):
        for _ in range(250):
            a, b, bnd = _gen_borrow_chain_sub(rng, d, "test")
            bc_sub.append(make_item("borrow_chain_sub", "sub", d, a, b, a - b, bnd, None, "borrow"))
    panels["borrow_chain_sub"] = bc_sub

    # 2. ID Ordinary (1,000) & Word (500)
    ord_items = []
    for d in (4, 5, 6, 7):
        for _ in range(125):
            a, b = _gen_ordinary_add(rng, d, "test")
            ord_items.append(make_item("ordinary_add", "add", d, a, b, a + b))
            a2, b2 = _gen_ordinary_sub(rng, d, "test")
            ord_items.append(make_item("ordinary_sub", "sub", d, a2, b2, a2 - b2))
    panels["ordinary_arith"] = ord_items

    word_items = []
    for _ in range(500):
        wd = int(rng.choice([4, 5, 6]))
        place, item, v_add, v_sub = WORD_TEMPLATES[int(rng.integers(0, len(WORD_TEMPLATES)))]
        while True:
            a, b, _, _ = _gen_carry_cliff_add(rng, wd, "test") if rng.random() < 0.6 else (*_gen_ordinary_add(rng, wd, "test"), None, None)
            mid = a + b
            c = int(rng.integers(10 ** (wd - 1), min(mid - 1, 10 ** wd)))
            if in_split(canonical_bucket("word", a, b, c), "test"):
                word_items.append(make_item("word_arith", "word", wd, a, b, mid - c, wmeta=(place, item, v_add, v_sub, c)))
                break
    panels["word_arith"] = word_items

    # 3. OOD Length Generalization: +1 (8d), +2 (9d), +3 (10d), +4 (11d) — 500 each = 2,000 total!
    for tag, d in (
        ("ood_plus1_8d", 8),
        ("ood_plus2_9d", 9),
        ("ood_plus3_10d", 10),
        ("ood_plus4_11d", 11),
    ):
        items = []
        for side in ("below", "above"):
            for _ in range(150):
                a, b, bnd, off = _gen_carry_cliff_add(rng, d, "test", side=side)
                items.append(make_item(f"{tag}_add", "add", d, a, b, a + b, bnd, off, side))
        for _ in range(200):
            a, b, bnd = _gen_borrow_chain_sub(rng, d, "test")
            items.append(make_item(f"{tag}_sub", "sub", d, a, b, a - b, bnd, None, "borrow"))
        panels[tag] = items

    # 4. Probe panels: ID (4d/5d overflow) + OOD (+1 8d overflow at 10^8!)
    for split_name, n_per_cell in (("probe_id_train", 1000), ("probe_id_test", 500)):
        split = "val" if split_name.endswith("train") else "test"
        arr = []
        for d, fb in ((4, 10000), (5, 100000)):
            for side, lbl in (("below", 0), ("above", 1)):
                for _ in range(n_per_cell):
                    a, b, bnd, off = _gen_carry_cliff_add(rng, d, split, side=side, fixed_boundary=fb)
                    it = make_item("probe_id", "add", d, a, b, a + b, bnd, off, side)
                    it["overflow_label"] = lbl
                    arr.append(it)
        panels[split_name] = arr

    for split_name, n_per_cell in (("probe_ood8_train", 1000), ("probe_ood8_test", 500)):
        split = "val" if split_name.endswith("train") else "test"
        arr = []
        for side, lbl in (("below", 0), ("above", 1)):
            for _ in range(n_per_cell):
                a, b, bnd, off = _gen_carry_cliff_add(rng, 8, split, side=side, fixed_boundary=10**8)
                it = make_item("probe_ood8", "add", 8, a, b, a + b, bnd, off, side)
                it["overflow_label"] = lbl
                arr.append(it)
        panels[split_name] = arr

    return panels


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _doc_bucket(text: str) -> int:
    digest = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % 1000


def _paired_math_worker(args_tuple):
    take, seed, tok_path_str = args_tuple
    tok_local = load_tokenizer(tok_path_str)
    msd_txts, lsd_txts = sample_paired_math_train_texts(take, seed=seed)
    msd_flat: List[int] = []
    for e in tok_local.encode_batch(msd_txts):
        msd_flat.extend(e.ids)
    lsd_flat: List[int] = []
    for e in tok_local.encode_batch(lsd_txts):
        lsd_flat.extend(e.ids)
    return np.asarray(msd_flat, dtype=np.uint16), np.asarray(lsd_flat, dtype=np.uint16)


def prepare_ood_data(
    out_dir: Path,
    en_train_tokens_target: int = 540_000_000,
    en_val_tokens_target: int = 2_500_000,
    math_train_examples: int = 4_800_000,
    smoke_mode: bool = False,
) -> Dict[str, object]:
    """Build shared FineWeb-Edu, WikiText-2, paired MSD & LSD math shards, and OOD eval panels."""
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if smoke_mode:
        en_train_tokens_target = min(en_train_tokens_target, 20_000_000)
        en_val_tokens_target = min(en_val_tokens_target, 1_000_000)
        math_train_examples = min(math_train_examples, 200_000)

    tok_path = out_dir / "tokenizer.json"
    if tok_path.exists():
        tok = load_tokenizer(tok_path)
        tok_meta = verify_single_digit_invariants(tok)
    else:
        print("[ood_data] Fitting forced single-digit BPE tokenizer on FineWeb-Edu train docs...", flush=True)
        fw_tok = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        tok_texts: List[str] = []
        tok_docs = 6_000 if smoke_mode else 12_000
        for row in fw_tok:
            txt = row["text"]
            if _doc_bucket(txt) < 980:
                tok_texts.append(txt)
                if len(tok_texts) >= tok_docs:
                    break
        m_sample, l_sample = sample_paired_math_train_texts(1500, seed=999222)
        tok_texts.extend(m_sample)
        tok_texts.extend(l_sample)
        tok = build_single_digit_bpe_tokenizer(tok_texts, vocab_size=VOCAB_SIZE)
        tok_meta = save_tokenizer_with_meta(tok, tok_path)
        print(f"[ood_data] Saved verified single-digit tokenizer in {time.time()-t0:.1f}s", flush=True)

    eos_id = tok.token_to_id(EOS_TOKEN)
    assert eos_id is not None

    en_train_path = out_dir / "en_train.bin"
    en_val_path = out_dir / "en_val.bin"
    if not (en_train_path.exists() and en_val_path.exists()):
        print(f"[ood_data] Packing FineWeb-Edu train={en_train_tokens_target:,}, val={en_val_tokens_target:,}...", flush=True)
        fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        tr_chunks, va_chunks = [], []
        n_tr = n_va = 0
        tr_buf, va_buf = [], []

        def flush(buf, dst):
            if not buf:
                return 0
            flat = []
            for e in tok.encode_batch(buf):
                flat.extend(e.ids)
                flat.append(eos_id)
            arr = np.asarray(flat, dtype=np.uint16)
            dst.append(arr)
            return len(arr)

        t_fw = time.time()
        for row in fw:
            txt = row["text"]
            if _doc_bucket(txt) < 980:
                if n_tr < en_train_tokens_target:
                    tr_buf.append(txt)
                    if len(tr_buf) >= 512:
                        n_tr += flush(tr_buf, tr_chunks)
                        tr_buf.clear()
                        if (n_tr // 50_000_000) != ((n_tr - 600_000) // 50_000_000):
                            print(f"  [FineWeb-Edu] {n_tr:,}/{en_train_tokens_target:,} ({time.time()-t_fw:.1f}s)", flush=True)
            else:
                if n_va < en_val_tokens_target:
                    va_buf.append(txt)
                    if len(va_buf) >= 128:
                        n_va += flush(va_buf, va_chunks)
                        va_buf.clear()
            if n_tr >= en_train_tokens_target and n_va >= en_val_tokens_target:
                break
        flush(tr_buf, tr_chunks)
        flush(va_buf, va_chunks)
        np.concatenate(tr_chunks)[:en_train_tokens_target].tofile(en_train_path)
        np.concatenate(va_chunks)[:en_val_tokens_target].tofile(en_val_path)
        print(f"[ood_data] Wrote FineWeb-Edu shards in {time.time()-t_fw:.1f}s", flush=True)

    wt2_path = out_dir / "wikitext2_test.bin"
    if not wt2_path.exists():
        wt2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt2_text = "\n".join(row["text"] for row in wt2 if row["text"].strip())
        np.asarray(tok.encode(wt2_text).ids + [eos_id], dtype=np.uint16).tofile(wt2_path)

    math_msd_path = out_dir / "math_train_msd.bin"
    math_lsd_path = out_dir / "math_train_lsd.bin"
    if not (math_msd_path.exists() and math_lsd_path.exists()):
        print(f"[ood_data] Generating paired MSD + LSD math shards ({math_train_examples:,} examples)...", flush=True)
        t_m = time.time()
        chunk_size = 50_000
        jobs = []
        done = 0
        cidx = 0
        while done < math_train_examples:
            take = min(chunk_size, math_train_examples - done)
            jobs.append((take, 202655 + cidx * 97, str(tok_path)))
            done += take
            cidx += 1
        n_workers = min(8, max(1, (os.cpu_count() or 4) // 2))
        msd_chunks, lsd_chunks = [], []
        if n_workers > 1 and len(jobs) >= 4:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for i, (am, al) in enumerate(ex.map(_paired_math_worker, jobs), start=1):
                    msd_chunks.append(am)
                    lsd_chunks.append(al)
                    if i % 16 == 0 or i == len(jobs):
                        print(f"  [Math] {i}/{len(jobs)} chunks ({time.time()-t_m:.1f}s)", flush=True)
        else:
            for job in jobs:
                am, al = _paired_math_worker(job)
                msd_chunks.append(am)
                lsd_chunks.append(al)
        np.concatenate(msd_chunks).tofile(math_msd_path)
        np.concatenate(lsd_chunks).tofile(math_lsd_path)
        print(
            f"[ood_data] Wrote math_train_msd.bin ({math_msd_path.stat().st_size//2:,} tok) & "
            f"math_train_lsd.bin ({math_lsd_path.stat().st_size//2:,} tok) in {time.time()-t_m:.1f}s",
            flush=True,
        )

    eval_path = out_dir / "ood_eval_panels.json"
    if not eval_path.exists():
        panels = build_ood_eval_panels(seed=202688)
        eval_path.write_text(json.dumps(panels), encoding="utf-8")
        print(f"[ood_data] Wrote ood_eval_panels.json: { {k: len(v) for k, v in panels.items()} }", flush=True)

    files = [tok_path, en_train_path, en_val_path, wt2_path, math_msd_path, math_lsd_path, eval_path]
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "smoke_mode": smoke_mode,
        "tokenizer_meta": tok_meta,
        "token_counts": {
            "en_train": en_train_path.stat().st_size // 2,
            "en_val": en_val_path.stat().st_size // 2,
            "wikitext2_test": wt2_path.stat().st_size // 2,
            "math_train_msd": math_msd_path.stat().st_size // 2,
            "math_train_lsd": math_lsd_path.stat().st_size // 2,
        },
        "sha256": {p.name: _sha256_file(p) for p in files},
    }
    (out_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[ood_data] Complete in {time.time()-t0:.1f}s!", flush=True)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    prepare_ood_data(a.out_dir, smoke_mode=a.smoke)
