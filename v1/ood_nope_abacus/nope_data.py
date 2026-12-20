"""Shared EOS-delimited FineWeb-Edu + LSD Math shards & extended +1..+8 (8-15d) OOD eval panels."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PR8_DIR = THIS_DIR.parent / "arith_scaling_30m"
PR9_DIR = THIS_DIR.parent / "ood_length_gen"
for p in (THIS_DIR, PR9_DIR, PR8_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from math_data import _gen_borrow_chain_sub, _gen_carry_cliff_add
from nope_config import VOCAB_SIZE
from ood_data import build_ood_eval_panels, format_problem, sample_paired_math_train_texts
from tokenizer_util import (
    EOS_TOKEN,
    build_single_digit_bpe_tokenizer,
    load_tokenizer,
    save_tokenizer_with_meta,
    verify_single_digit_invariants,
)


def build_extended_ood_panels(seed: int = 202688) -> Dict[str, List[Dict[str, object]]]:
    """Extend Option 1 eval panels (+1..+4 = 8-11d) with +6 (13d) and +8 (15d) OOD carry chains."""
    panels = build_ood_eval_panels(seed=seed)
    rng = np.random.default_rng(seed + 777)

    for tag, d in (("ood_plus6_13d", 13), ("ood_plus8_15d", 15)):
        items = []
        for side in ("below", "above"):
            for _ in range(60):
                a, b, bnd, off = _gen_carry_cliff_add(rng, d, "test", side=side)
                pm, am = format_problem("add", a, b, a + b, "msd")
                pl, al = format_problem("add", a, b, a + b, "lsd")
                items.append({
                    "task": f"{tag}_add", "kind": "add", "digits": d, "a": a, "b": b,
                    "answer": str(a + b), "prompt_msd": pm, "answer_msd": am,
                    "prompt_lsd": pl, "answer_lsd": al, "boundary": bnd, "offset": off, "side": side,
                })
        for _ in range(80):
            a, b, bnd = _gen_borrow_chain_sub(rng, d, "test")
            pm, am = format_problem("sub", a, b, a - b, "msd")
            pl, al = format_problem("sub", a, b, a - b, "lsd")
            items.append({
                "task": f"{tag}_sub", "kind": "sub", "digits": d, "a": a, "b": b,
                "answer": str(a - b), "prompt_msd": pm, "answer_msd": am,
                "prompt_lsd": pl, "answer_lsd": al, "boundary": bnd, "offset": None, "side": "borrow",
            })
        panels[tag] = items
    return panels


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _doc_bucket(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest(), "little") % 1000


def _lsd_eos_math_worker(args_tuple):
    take, seed, tok_path_str, eos_id = args_tuple
    tok_local = load_tokenizer(tok_path_str)
    _, lsd_txts = sample_paired_math_train_texts(take, seed=seed)
    flat: List[int] = []
    for e in tok_local.encode_batch(lsd_txts):
        flat.extend(e.ids)
        flat.append(eos_id)  # CRITICAL: isolate every arithmetic problem with <|eos|> for NoPE doc-mask!
    return np.asarray(flat, dtype=np.uint16)


def prepare_nope_data(
    out_dir: Path,
    en_train_tokens_target: int = 520_000_000,
    en_val_tokens_target: int = 2_500_000,
    math_train_examples: int = 4_800_000,
    smoke_mode: bool = False,
) -> Dict[str, object]:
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
        print("[nope_data] Fitting forced single-digit BPE tokenizer on FineWeb-Edu train docs...", flush=True)
        fw_tok = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        tok_texts: List[str] = []
        tok_docs = 6_000 if smoke_mode else 12_000
        for row in fw_tok:
            txt = row["text"]
            if _doc_bucket(txt) < 980:
                tok_texts.append(txt)
                if len(tok_texts) >= tok_docs:
                    break
        m_s, l_s = sample_paired_math_train_texts(1500, seed=999222)
        tok_texts.extend(m_s)
        tok_texts.extend(l_s)
        tok = build_single_digit_bpe_tokenizer(tok_texts, vocab_size=VOCAB_SIZE)
        tok_meta = save_tokenizer_with_meta(tok, tok_path)
        print(f"[nope_data] Saved verified single-digit tokenizer in {time.time()-t0:.1f}s", flush=True)

    eos_id = tok.token_to_id(EOS_TOKEN)
    assert eos_id is not None

    en_train_path = out_dir / "en_train.bin"
    en_val_path = out_dir / "en_val.bin"
    if not (en_train_path.exists() and en_val_path.exists()):
        print(f"[nope_data] Packing FineWeb-Edu train={en_train_tokens_target:,}, val={en_val_tokens_target:,}...", flush=True)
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
        print(f"[nope_data] Wrote FineWeb-Edu shards in {time.time()-t_fw:.1f}s", flush=True)

    wt2_path = out_dir / "wikitext2_test.bin"
    if not wt2_path.exists():
        wt2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt2_text = "\n".join(row["text"] for row in wt2 if row["text"].strip())
        np.asarray(tok.encode(wt2_text).ids + [eos_id], dtype=np.uint16).tofile(wt2_path)

    math_eos_path = out_dir / "math_train_lsd_eos.bin"
    if not math_eos_path.exists():
        print(f"[nope_data] Generating EOS-isolated LSD math shard ({math_train_examples:,} examples)...", flush=True)
        t_m = time.time()
        chunk_size = 50_000
        jobs = []
        done = 0
        cidx = 0
        while done < math_train_examples:
            take = min(chunk_size, math_train_examples - done)
            jobs.append((take, 202655 + cidx * 97, str(tok_path), eos_id))
            done += take
            cidx += 1
        n_workers = min(8, max(1, (os.cpu_count() or 4) // 2))
        chunks = []
        if n_workers > 1 and len(jobs) >= 4:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for i, arr in enumerate(ex.map(_lsd_eos_math_worker, jobs), start=1):
                    chunks.append(arr)
                    if i % 16 == 0 or i == len(jobs):
                        print(f"  [Math-EOS] {i}/{len(jobs)} chunks ({time.time()-t_m:.1f}s)", flush=True)
        else:
            for job in jobs:
                chunks.append(_lsd_eos_math_worker(job))
        np.concatenate(chunks).tofile(math_eos_path)
        print(f"[nope_data] Wrote math_train_lsd_eos.bin ({math_eos_path.stat().st_size//2:,} tok) in {time.time()-t_m:.1f}s", flush=True)

    eval_path = out_dir / "nope_eval_panels.json"
    if not eval_path.exists():
        panels = build_extended_ood_panels(seed=202688)
        eval_path.write_text(json.dumps(panels), encoding="utf-8")
        print(f"[nope_data] Wrote nope_eval_panels.json: { {k: len(v) for k, v in panels.items()} }", flush=True)

    files = [tok_path, en_train_path, en_val_path, wt2_path, math_eos_path, eval_path]
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "smoke_mode": smoke_mode,
        "tokenizer_meta": tok_meta,
        "token_counts": {
            "en_train": en_train_path.stat().st_size // 2,
            "en_val": en_val_path.stat().st_size // 2,
            "wikitext2_test": wt2_path.stat().st_size // 2,
            "math_train_lsd_eos": math_eos_path.stat().st_size // 2,
        },
        "sha256": {p.name: _sha256_file(p) for p in files},
    }
    (out_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[nope_data] Complete in {time.time()-t0:.1f}s!", flush=True)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    prepare_nope_data(a.out_dir, smoke_mode=a.smoke)
