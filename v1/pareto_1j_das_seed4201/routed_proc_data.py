"""Priority 6: Procedural Open-Ended Disjoint Formats + Explicit [CALC] Arithmetic Task Routing + Length-Matched Carry Controls (Strictly 4-7d Train!)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
V1_DIR = THIS_DIR.parent
for sub in ("ood_nope_abacus", "ood_length_gen", "arith_scaling_30m"):
    p = str(V1_DIR / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from math_data import (
    WORD_TEMPLATES,
    canonical_bucket,
    count_max_carry_chain,
    in_split,
    _gen_borrow_chain_sub,
    _gen_carry_cliff_add,
    _gen_ordinary_add,
    _gen_ordinary_sub,
)
from ood_data import format_problem, rev_digits
from tokenizer_util import EOS_TOKEN, load_tokenizer
from pareto1j_config import ROUTE_TAG

# Strictly disjoint TRAIN vs. UNSEEN-TEST procedural lexicons (ZERO overlap!)
TRAIN_OPENERS: Tuple[str, ...] = (
    "", "Math: ", "Task: ", "Calc: ", "Problem: ", "Step: ", "Q: ", "Solve: ",
    "Work: ", "Note: ", "Exercise: ", "Item: ",
)
TRAIN_ADD_VERBS: Tuple[str, ...] = (
    "", "Add ", "Sum ", "Combine ", "Total ", "Compute ", "Merge ", "Join ", "Plus ",
)
TRAIN_ADD_OPS: Tuple[str, ...] = ("+", "plus", "and", "with", "&", "added to")
TRAIN_DELIMS: Tuple[str, ...] = (" = ", " -> ", " : ", " equals ", " is ", " => ")
TRAIN_SUB_VERBS: Tuple[str, ...] = ("", "Sub ", "Subtract ", "Minus ", "Diff ", "Reduce ")
TRAIN_SUB_OPS: Tuple[str, ...] = ("-", "minus", "less")

UNSEEN_OPENERS: Tuple[str, ...] = ("[EVAL] ", "Query: ", "Challenge: ", "Prompt: ", "Case: ")
UNSEEN_ADD_VERBS: Tuple[str, ...] = ("Evaluate ", "Find ", "Determine ", "Tally ", "Reckon ")
UNSEEN_ADD_OPS: Tuple[str, ...] = ("augmented by", "together with", "alongside", "paired with")
UNSEEN_DELIMS: Tuple[str, ...] = (" :: ", " yields ", " produces ", " === ", " ? Answer: ")


def _format_add(rng: np.random.Generator, a: int, b: int, routed: bool) -> str:
    ar, br, sr = rev_digits(a), rev_digits(b), rev_digits(a + b)
    tag = ROUTE_TAG if routed else ""
    if rng.random() < 0.25:
        return f"Add: {ar} + {br} = {tag}{sr}\n"
    opener = TRAIN_OPENERS[int(rng.integers(0, len(TRAIN_OPENERS)))]
    verb = TRAIN_ADD_VERBS[int(rng.integers(0, len(TRAIN_ADD_VERBS)))]
    op = TRAIN_ADD_OPS[int(rng.integers(0, len(TRAIN_ADD_OPS)))]
    delim = TRAIN_DELIMS[int(rng.integers(0, len(TRAIN_DELIMS)))]
    if rng.random() < 0.15:
        yr = int(rng.integers(1950, 2025))
        opener = f"In {yr}, {opener}"
    return f"{opener}{verb}{ar} {op} {br}{delim}{tag}{sr}\n"


def _format_sub(rng: np.random.Generator, a: int, b: int, routed: bool) -> str:
    ar, br, sr = rev_digits(a), rev_digits(b), rev_digits(a - b)
    tag = ROUTE_TAG if routed else ""
    if rng.random() < 0.35:
        return f"Sub: {ar} - {br} = {tag}{sr}\n"
    opener = TRAIN_OPENERS[int(rng.integers(0, len(TRAIN_OPENERS)))]
    verb = TRAIN_SUB_VERBS[int(rng.integers(0, len(TRAIN_SUB_VERBS)))]
    op = TRAIN_SUB_OPS[int(rng.integers(0, len(TRAIN_SUB_OPS)))]
    delim = TRAIN_DELIMS[int(rng.integers(0, len(TRAIN_DELIMS)))]
    return f"{opener}{verb}{ar} {op} {br}{delim}{tag}{sr}\n"


def _gen_equal_len_full_carry_pair(rng: np.random.Generator, d: int, split: str) -> Tuple[int, int]:
    for _ in range(64):
        ad_lsd = [0] * d
        bd_lsd = [0] * d
        ad_lsd[0] = int(rng.integers(1, 10))
        bd_lsd[0] = int(rng.integers(10 - ad_lsd[0], 10))
        for j in range(1, d - 1):
            if rng.random() < 0.55:
                ad_lsd[j] = int(rng.integers(0, 10))
                bd_lsd[j] = 9 - ad_lsd[j]
            else:
                ad_lsd[j] = int(rng.integers(1, 10))
                bd_lsd[j] = int(rng.integers(max(0, 9 - ad_lsd[j]), 10))
        ad_lsd[d - 1] = int(rng.integers(1, 9))
        bd_lsd[d - 1] = int(rng.integers(max(1, 9 - ad_lsd[d - 1]), 10))
        a = int("".join(str(x) for x in reversed(ad_lsd)))
        b = int("".join(str(x) for x in reversed(bd_lsd)))
        if count_max_carry_chain(a, b) == d and in_split(canonical_bucket("add", a, b), split):
            return a, b
    return int("5" * d), int("5" * d)


def _gen_asym_full_carry_4_7d(rng: np.random.Generator, d: int) -> Tuple[int, int]:
    for _ in range(64):
        chain_len = int(rng.integers(3, d + 1))
        pref_len = d - chain_len
        pref = str(int(rng.integers(10 ** (pref_len - 1), 10 ** pref_len))) if pref_len > 0 else ""
        low_a = int(rng.integers(1, 10))
        a = int(pref + ("9" * (chain_len - 1)) + str(low_a))
        b = int(rng.integers(10 - low_a, 10))
        if rng.random() < 0.35:
            a, b = b, a
        if len(str(a)) <= 7 and len(str(b)) <= 7 and in_split(canonical_bucket("add", a, b), "train"):
            return a, b
    return _gen_ordinary_add(rng, d, "train")


def sample_paired_proc_fc_texts(
    n_examples: int,
    seed: int,
    digit_choices: Sequence[int] = (4, 5, 6, 7),
) -> Tuple[List[str], List[str]]:
    """Generate IDENTICAL underlying 4-7d problems in both UNROUTED and EXPLICITLY ROUTED ([CALC] ) forms!"""
    rng = np.random.default_rng(seed)
    unrouted: List[str] = []
    routed: List[str] = []
    for _ in range(n_examples):
        u = float(rng.random())
        d = int(rng.choice(digit_choices))
        # Snapshot RNG state so both unrouted and routed pick the EXACT same procedural template!
        if u < 0.20:
            a, b = _gen_ordinary_add(rng, d, "train")
            st = rng.bit_generator.state
            unrouted.append(_format_add(rng, a, b, routed=False))
            rng.bit_generator.state = st
            routed.append(_format_add(rng, a, b, routed=True))
        elif u < 0.32:
            a, b = _gen_equal_len_full_carry_pair(rng, d, "train")
            st = rng.bit_generator.state
            unrouted.append(_format_add(rng, a, b, routed=False))
            rng.bit_generator.state = st
            routed.append(_format_add(rng, a, b, routed=True))
        elif u < 0.42:
            a, b = _gen_asym_full_carry_4_7d(rng, d)
            st = rng.bit_generator.state
            unrouted.append(_format_add(rng, a, b, routed=False))
            rng.bit_generator.state = st
            routed.append(_format_add(rng, a, b, routed=True))
        elif u < 0.60:
            a, b = _gen_ordinary_sub(rng, d, "train")
            st = rng.bit_generator.state
            unrouted.append(_format_sub(rng, a, b, routed=False))
            rng.bit_generator.state = st
            routed.append(_format_sub(rng, a, b, routed=True))
        elif u < 0.75:
            a, b, _, _ = _gen_carry_cliff_add(rng, d, "train")
            st = rng.bit_generator.state
            unrouted.append(_format_add(rng, a, b, routed=False))
            rng.bit_generator.state = st
            routed.append(_format_add(rng, a, b, routed=True))
        elif u < 0.85:
            a, b, _ = _gen_borrow_chain_sub(rng, d, "train")
            st = rng.bit_generator.state
            unrouted.append(_format_sub(rng, a, b, routed=False))
            rng.bit_generator.state = st
            routed.append(_format_sub(rng, a, b, routed=True))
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
                    pl, al = format_problem("word", a, b, mid - c, "lsd", (place, item, v_add, v_sub, c))
                    unrouted.append(f"{pl}{al}\n")
                    routed.append(f"{pl}{ROUTE_TAG}{al}\n")
                    break
    return unrouted, routed


def _paired_shard_worker(args_tuple):
    take, seed, tok_path_str, eos_id = args_tuple
    tok_local = load_tokenizer(tok_path_str)
    u_txts, r_txts = sample_paired_proc_fc_texts(take, seed=seed)
    u_flat, r_flat = [], []
    for e in tok_local.encode_batch(u_txts):
        u_flat.extend(e.ids)
        u_flat.append(eos_id)
    for e in tok_local.encode_batch(r_txts):
        r_flat.extend(e.ids)
        r_flat.append(eos_id)
    return np.asarray(u_flat, dtype=np.uint16), np.asarray(r_flat, dtype=np.uint16)


def prepare_paired_option1j_shards(data_dir: Path, math_train_examples: int = 4_800_000, smoke_mode: bool = False) -> Tuple[Path, Path]:
    u_path = data_dir / "math_train_proc_fc_lsd_eos.bin"
    r_path = data_dir / "math_train_routed_proc_fc_lsd_eos.bin"
    if u_path.exists() and r_path.exists():
        return u_path, r_path
    tok_path = data_dir / "tokenizer.json"
    tok = load_tokenizer(tok_path)
    eos_id = tok.token_to_id(EOS_TOKEN)
    assert eos_id is not None

    n_ex = min(math_train_examples, 200_000) if smoke_mode else math_train_examples
    t0 = time.time()
    print(f"[routed_proc_data] Generating paired UNROUTED + ROUTED ([CALC]) 4-7d shards ({n_ex:,} ex)...", flush=True)
    jobs = []
    done = 0
    cidx = 0
    while done < n_ex:
        take = min(50_000, n_ex - done)
        jobs.append((take, 202801 + cidx * 107, str(tok_path), eos_id))
        done += take
        cidx += 1
    n_workers = min(8, max(1, (os.cpu_count() or 4) // 2))
    u_chunks, r_chunks = [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, (ua, ra) in enumerate(ex.map(_paired_shard_worker, jobs), start=1):
            u_chunks.append(ua)
            r_chunks.append(ra)
            if i % 16 == 0 or i == len(jobs):
                print(f"  [PAIRED-PROC-FC] {i}/{len(jobs)} chunks ({time.time()-t0:.1f}s)", flush=True)
    np.concatenate(u_chunks).tofile(u_path)
    np.concatenate(r_chunks).tofile(r_path)
    print(f"[routed_proc_data] Wrote unrouted ({u_path.stat().st_size//2:,} tok) & routed ({r_path.stat().st_size//2:,} tok) in {time.time()-t0:.1f}s", flush=True)
    return u_path, r_path


def build_option1j_eval_panels(seed: int = 20261222) -> Dict[str, List[Dict]]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed + 19)
    panels: Dict[str, List[Dict]] = {}

    def _mk(a: int, b: int, prompt: str) -> Dict:
        s = a + b
        return {
            "a": str(a), "b": str(b), "answer": str(s),
            "answer_lsd": rev_digits(s), "prompt_lsd": prompt,
            "digits": max(len(str(a)), len(str(b))),
            "has_final_carry": int(len(str(s)) > max(len(str(a)), len(str(b)))),
            "max_carry_chain": int(count_max_carry_chain(a, b)),
        }

    for nd, n_items in [(12, 200), (16, 200)]:
        lo, hi = 10 ** (nd - 1), 10 ** nd - 1
        panels[f"ext_{nd}d"] = [
            _mk(a, b, f"Add: {rev_digits(a)} + {rev_digits(b)} = ")
            for a, b in ((rng.randint(lo, hi), rng.randint(lo, hi)) for _ in range(n_items))
        ]

    no_carry, eq_fc, asym_9s = [], [], []
    for nd in (8, 9, 10, 12):
        for _ in range(40):
            ad = [rng.randint(1, 4)] + [rng.randint(0, 4) for _ in range(nd - 1)]
            bd = [rng.randint(1, 9 - ad[0])] + [rng.randint(0, 9 - ad[k]) for k in range(1, nd)]
            a0, b0 = int("".join(map(str, ad))), int("".join(map(str, bd)))
            no_carry.append(_mk(a0, b0, f"Add: {rev_digits(a0)} + {rev_digits(b0)} = "))
            ae, be = _gen_equal_len_full_carry_pair(np_rng, nd, "test")
            eq_fc.append(_mk(ae, be, f"Add: {rev_digits(ae)} + {rev_digits(be)} = "))
            low_a = rng.randint(1, 9)
            aa = int("9" * (nd - 1) + str(low_a))
            ba = rng.randint(10 - low_a, 9)
            if rng.random() < 0.35:
                aa, ba = ba, aa
            asym_9s.append(_mk(aa, ba, f"Add: {rev_digits(aa)} + {rev_digits(ba)} = "))

    panels["ctrl_no_carry"] = no_carry
    panels["ctrl_equal_len_full_carry"] = eq_fc
    panels["ctrl_asym_9s_full_carry"] = asym_9s

    uf_plus, uf_full = [], []
    for i in range(200):
        nd = 8 if i < 100 else 9
        lo, hi = 10 ** (nd - 1), 10 ** nd - 1
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        ar, br = rev_digits(a), rev_digits(b)
        opn = UNSEEN_OPENERS[i % len(UNSEEN_OPENERS)]
        vrb = UNSEEN_ADD_VERBS[(i // 3) % len(UNSEEN_ADD_VERBS)]
        dlm = UNSEEN_DELIMS[(i // 5) % len(UNSEEN_DELIMS)]
        uop = UNSEEN_ADD_OPS[(i // 7) % len(UNSEEN_ADD_OPS)]
        uf_plus.append(_mk(a, b, f"{opn}{vrb}{ar} + {br}{dlm}"))
        uf_full.append(_mk(a, b, f"{opn}{vrb}{ar} {uop} {br}{dlm}"))

    panels["ufmt_unseen_wrapper_plus"] = uf_plus
    panels["ufmt_fully_unseen_lex"] = uf_full
    return panels
