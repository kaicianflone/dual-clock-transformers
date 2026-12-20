"""Deterministic, canonical-bucket-disjoint arithmetic & carry-cliff dataset generator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import hashlib
import numpy as np


# Canonical bucket partitioning (strictly disjoint across train / val / test)
TRAIN_BUCKETS = (0, 90)      # [0, 90)
VAL_PROBE_BUCKETS = (90, 95) # [90, 95)
TEST_BUCKETS = (95, 100)     # [95, 100)


WORD_TEMPLATES = [
    ("warehouse", "crates", "received", "shipped"),
    ("library", "books", "acquired", "loaned"),
    ("factory", "bolts", "produced", "packed"),
    ("orchard", "apples", "harvested", "sold"),
    ("bakery", "loaves", "baked", "delivered"),
    ("port", "containers", "unloaded", "dispatched"),
    ("depot", "parcels", "sorted", "sent"),
    ("museum", "tickets", "issued", "redeemed"),
    ("station", "gallons", "pumped", "transferred"),
    ("clinic", "vials", "stocked", "used"),
    ("studio", "frames", "rendered", "exported"),
    ("archive", "records", "indexed", "moved"),
    ("nursery", "seedlings", "potted", "planted"),
    ("foundry", "ingots", "cast", "shipped"),
    ("mill", "sacks", "milled", "loaded"),
    ("reserve", "tokens", "minted", "burned"),
]


def canonical_bucket(kind: str, a: int, b: int, c: int = 0) -> int:
    """Deterministic bucket in [0, 100). Reversed addition operands map to the same bucket."""
    if kind == "add":
        x, y = (a, b) if a <= b else (b, a)
        key = f"add:{x}:{y}"
    elif kind == "sub":
        key = f"sub:{a}:{b}"
    elif kind == "word":
        x, y = (a, b) if a <= b else (b, a)
        key = f"word:{x}:{y}:{c}"
    else:
        raise ValueError(f"Unknown kind: {kind}")
    digest = hashlib.blake2b(key.encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % 100


def in_split(bucket: int, split: str) -> bool:
    if split == "train":
        return TRAIN_BUCKETS[0] <= bucket < TRAIN_BUCKETS[1]
    if split == "val":
        return VAL_PROBE_BUCKETS[0] <= bucket < VAL_PROBE_BUCKETS[1]
    if split == "test":
        return TEST_BUCKETS[0] <= bucket < TEST_BUCKETS[1]
    raise ValueError(f"Unknown split: {split}")


def count_max_carry_chain(a: int, b: int) -> int:
    """Return longest consecutive run of carries when adding a + b in base 10."""
    carry = 0
    cur = 0
    best = 0
    while a > 0 or b > 0 or carry > 0:
        s = (a % 10) + (b % 10) + carry
        if s >= 10:
            carry = 1
            cur += 1
            if cur > best:
                best = cur
        else:
            carry = 0
            cur = 0
        a //= 10
        b //= 10
    return best


def count_max_borrow_chain(a: int, b: int) -> int:
    """Return longest consecutive run of borrows when subtracting a - b (a >= b)."""
    borrow = 0
    cur = 0
    best = 0
    while a > 0 or b > 0:
        diff = (a % 10) - (b % 10) - borrow
        if diff < 0:
            borrow = 1
            cur += 1
            if cur > best:
                best = cur
        else:
            borrow = 0
            cur = 0
        a //= 10
        b //= 10
    return best


def classify_carry_error(
    true_ans: int,
    pred_str: str,
    boundary: Optional[int] = None,
) -> Dict[str, object]:
    """Classify arithmetic prediction and detect exact ±1,000 / ±10^p carry-cliff errors."""
    clean = pred_str.strip()
    is_int = len(clean) > 0 and all("0" <= ch <= "9" for ch in clean)
    true_str = str(true_ans)
    exact = (clean == true_str)
    lead_correct = bool(len(clean) > 0 and clean[0] == true_str[0] and len(clean) == len(true_str))

    signed_err: Optional[int] = None
    exact_plus_1000 = False
    exact_minus_1000 = False
    exact_plus_pow10 = False
    exact_minus_pow10 = False
    exact_pow10_exp: Optional[int] = None

    if is_int:
        pred_val = int(clean)
        signed_err = pred_val - true_ans
        if signed_err == 1000:
            exact_plus_1000 = True
        elif signed_err == -1000:
            exact_minus_1000 = True

        abs_err = abs(signed_err)
        if abs_err >= 1000:
            # Check if abs_err is an exact power of 10 (10^3, 10^4, ...)
            s_abs = str(abs_err)
            if s_abs[0] == "1" and all(ch == "0" for ch in s_abs[1:]):
                exact_pow10_exp = len(s_abs) - 1
                if signed_err > 0:
                    exact_plus_pow10 = True
                else:
                    exact_minus_pow10 = True

    return {
        "exact": exact,
        "valid_int": is_int,
        "lead_correct": lead_correct,
        "signed_err": signed_err,
        "exact_plus_1000": exact_plus_1000,
        "exact_minus_1000": exact_minus_1000,
        "exact_plus_pow10": exact_plus_pow10,
        "exact_minus_pow10": exact_minus_pow10,
        "exact_pow10_exp": exact_pow10_exp,
        "boundary": boundary,
    }


def _gen_ordinary_add(rng: np.random.Generator, digits: int, split: str) -> Tuple[int, int]:
    lo = 10 ** (digits - 1)
    hi = 10 ** digits
    while True:
        a = int(rng.integers(lo, hi))
        b = int(rng.integers(lo, hi))
        if in_split(canonical_bucket("add", a, b), split):
            return a, b


def _gen_ordinary_sub(rng: np.random.Generator, digits: int, split: str) -> Tuple[int, int]:
    lo = 10 ** (digits - 1)
    hi = 10 ** digits
    while True:
        x = int(rng.integers(lo, hi))
        y = int(rng.integers(lo, hi))
        a, b = (x, y) if x >= y else (y, x)
        if a == b:
            continue
        if in_split(canonical_bucket("sub", a, b), split):
            return a, b


def _gen_carry_cliff_add(
    rng: np.random.Generator,
    digits: int,
    split: str,
    side: Optional[str] = None,
    fixed_boundary: Optional[int] = None,
) -> Tuple[int, int, int, int]:
    """Generate (a, b, boundary, offset) where a + b = boundary + offset with >= 3 carry chain.

    side='below' forces offset in {-3, -2, -1}; side='above' forces offset in {0, 1, 2, 3}.
    """
    lo = 10 ** (digits - 1)
    hi = 10 ** digits
    min_chain = min(3, digits)

    for _ in range(5000):
        if fixed_boundary is not None:
            boundary = fixed_boundary
            # Ensure a, b are in [lo, hi) and sum to target
        else:
            # Choose boundary at 10^digits (leading overflow, e.g. 10,000 for 4d)
            # or a multiple k * 10^p with p >= 3 (e.g., k * 1000)
            if rng.random() < 0.55:
                boundary = 10 ** digits
            else:
                p = int(rng.integers(3, digits))  # 3 .. digits-1
                k_min = max(2, (2 * lo) // (10 ** p) + 1)
                k_max = (2 * hi - 10) // (10 ** p)
                if k_min >= k_max:
                    boundary = 10 ** digits
                else:
                    k = int(rng.integers(k_min, k_max))
                    boundary = k * (10 ** p)

        if side == "below":
            offset = int(rng.choice([-3, -2, -1]))
        elif side == "above":
            offset = int(rng.choice([0, 1, 2, 3]))
        else:
            offset = int(rng.choice([-3, -2, -1, 0, 1, 2, 3]))

        target = boundary + offset
        a_lo = max(lo, target - (hi - 1))
        a_hi = min(hi - 1, target - lo)
        if a_lo >= a_hi:
            continue
        a = int(rng.integers(a_lo, a_hi + 1))
        b = target - a
        # Require at least min_chain consecutive carries when target >= boundary,
        # or near-carry chain of 9s (sum mod 1000 in 997..999 with carry into lower digits)
        if offset >= 0:
            if count_max_carry_chain(a, b) < min_chain:
                continue
        else:
            # Just below boundary: adding +3 to b should trigger a >= min_chain carry cascade!
            if count_max_carry_chain(a, b + (-offset)) < min_chain:
                continue

        if in_split(canonical_bucket("add", a, b), split):
            return a, b, boundary, offset

    raise RuntimeError(f"Failed to sample carry_cliff_add(digits={digits}, split={split})")


def _gen_borrow_chain_sub(
    rng: np.random.Generator,
    digits: int,
    split: str,
) -> Tuple[int, int, int]:
    """Generate (a, b, boundary) with a > b and >= 3 consecutive outgoing borrows."""
    lo = 10 ** (digits - 1)
    hi = 10 ** digits
    min_chain = min(3, digits - 1)

    for _ in range(5000):
        # Construct minuend a just above a multiple of 10^p (p >= 3) so subtracting across 000s forces long borrow chain
        p = int(rng.integers(3, digits)) if digits >= 4 else 3
        pow10 = 10 ** p
        k_min = max(2, lo // pow10 + 1)
        k_max = (hi - 10) // pow10
        if k_min >= k_max:
            boundary = lo
        else:
            boundary = int(rng.integers(k_min, k_max)) * pow10
        small_rem = int(rng.integers(0, min(50, pow10 // 4)))
        a = boundary + small_rem
        if not (lo <= a < hi):
            continue
        # Ensure b has larger tail mod pow10 so borrow cascades across all p zeros
        b_hi_part = int(rng.integers(lo // pow10, max(lo // pow10 + 1, boundary // pow10)))
        b_tail = int(rng.integers(small_rem + 1, pow10))
        b = b_hi_part * pow10 + b_tail
        if not (lo <= b < a):
            continue
        if count_max_borrow_chain(a, b) < min_chain:
            continue
        if in_split(canonical_bucket("sub", a, b), split):
            return a, b, boundary

    raise RuntimeError(f"Failed to sample borrow_chain_sub(digits={digits}, split={split})")


def _gen_word_problem(rng: np.random.Generator, split: str) -> Tuple[str, str, int]:
    """Generate a 2-step templated English word arithmetic problem (prompt, full_text, answer)."""
    digits = int(rng.choice([4, 5, 6]))
    place, item, verb_add, verb_sub = WORD_TEMPLATES[int(rng.integers(0, len(WORD_TEMPLATES)))]
    for _ in range(2000):
        # First step: carry-cliff or ordinary addition
        if rng.random() < 0.6:
            a, b, _, _ = _gen_carry_cliff_add(rng, digits, split)
        else:
            a, b = _gen_ordinary_add(rng, digits, split)
        mid = a + b
        c = int(rng.integers(10 ** (digits - 1), min(mid - 1, 10 ** digits)))
        if not in_split(canonical_bucket("word", a, b, c), split):
            continue
        final_ans = mid - c
        prompt = (
            f"Word: A {place} held {a} {item}. It {verb_add} {b} {item} and "
            f"{verb_sub} {c} {item}. Compute: {a} + {b} = {mid}; {mid} - {c} = "
        )
        # Wait: for evaluation we want the model to compute BOTH steps without leaking `mid`!
        eval_prompt = (
            f"Word: A {place} held {a} {item}. It {verb_add} {b} {item} and "
            f"{verb_sub} {c} {item}. Final {item} = "
        )
        full_text = f"{eval_prompt}{final_ans}\n"
        return eval_prompt, full_text, final_ans
    raise RuntimeError("Failed to generate word problem")


def sample_math_train_texts(
    n_examples: int,
    seed: int = 202601,
    digit_choices: Sequence[int] = (4, 5, 6, 7),
) -> List[str]:
    """Generate deterministic training math examples strictly from train buckets [0, 90).

    Mix: 35% ordinary add, 25% ordinary sub, 25% carry/borrow stress, 15% word arithmetic.
    """
    rng = np.random.default_rng(seed)
    texts: List[str] = []
    for _ in range(n_examples):
        u = float(rng.random())
        d = int(rng.choice(digit_choices))
        if u < 0.35:
            a, b = _gen_ordinary_add(rng, d, "train")
            texts.append(f"Add: {a} + {b} = {a + b}\n")
        elif u < 0.60:
            a, b = _gen_ordinary_sub(rng, d, "train")
            texts.append(f"Sub: {a} - {b} = {a - b}\n")
        elif u < 0.75:
            a, b, _, _ = _gen_carry_cliff_add(rng, d, "train")
            texts.append(f"Add: {a} + {b} = {a + b}\n")
        elif u < 0.85:
            a, b, _ = _gen_borrow_chain_sub(rng, d, "train")
            texts.append(f"Sub: {a} - {b} = {a - b}\n")
        else:
            _, full, _ = _gen_word_problem(rng, "train")
            texts.append(full)
    return texts


def build_locked_eval_panels(seed: int = 202699) -> Dict[str, List[Dict[str, object]]]:
    """Construct all locked held-out test panels (buckets 95-99) and probe panels (90-94 & 95-99)."""
    rng = np.random.default_rng(seed)
    panels: Dict[str, List[Dict[str, object]]] = {}

    # 1a. Carry-cliff addition stress panel: 2,000 prompts (500 per digit length 4, 5, 6, 7; balanced below/above)
    cc_add: List[Dict[str, object]] = []
    for digits in (4, 5, 6, 7):
        for side in ("below", "above"):
            for _ in range(250):
                a, b, boundary, offset = _gen_carry_cliff_add(rng, digits, "test", side=side)
                cc_add.append(
                    {
                        "task": "carry_cliff_add",
                        "digits": digits,
                        "prompt": f"Add: {a} + {b} = ",
                        "answer": str(a + b),
                        "a": a,
                        "b": b,
                        "boundary": boundary,
                        "offset": offset,
                        "side": side,
                    }
                )
    panels["carry_cliff_add"] = cc_add

    # 1b. Borrow-chain subtraction stress panel: 1,000 prompts (250 per digit length 4, 5, 6, 7)
    bc_sub: List[Dict[str, object]] = []
    for digits in (4, 5, 6, 7):
        for _ in range(250):
            a, b, boundary = _gen_borrow_chain_sub(rng, digits, "test")
            bc_sub.append(
                {
                    "task": "borrow_chain_sub",
                    "digits": digits,
                    "prompt": f"Sub: {a} - {b} = ",
                    "answer": str(a - b),
                    "a": a,
                    "b": b,
                    "boundary": boundary,
                    "offset": None,
                    "side": "borrow",
                }
            )
    panels["borrow_chain_sub"] = bc_sub

    # 1c. Ordinary 4-7 digit arithmetic: 500 add + 500 sub = 1,000 prompts
    ord_arith: List[Dict[str, object]] = []
    for digits in (4, 5, 6, 7):
        for _ in range(125):
            a, b = _gen_ordinary_add(rng, digits, "test")
            ord_arith.append(
                {
                    "task": "ordinary_add",
                    "digits": digits,
                    "prompt": f"Add: {a} + {b} = ",
                    "answer": str(a + b),
                    "a": a,
                    "b": b,
                    "boundary": None,
                }
            )
            a2, b2 = _gen_ordinary_sub(rng, digits, "test")
            ord_arith.append(
                {
                    "task": "ordinary_sub",
                    "digits": digits,
                    "prompt": f"Sub: {a2} - {b2} = ",
                    "answer": str(a2 - b2),
                    "a": a2,
                    "b": b2,
                    "boundary": None,
                }
            )
    panels["ordinary_arith"] = ord_arith

    # 1d. Multi-step word arithmetic: 500 prompts
    word_eval: List[Dict[str, object]] = []
    for _ in range(500):
        ep, _, ans = _gen_word_problem(rng, "test")
        word_eval.append(
            {
                "task": "word_arith",
                "digits": len(str(ans)),
                "prompt": ep,
                "answer": str(ans),
                "boundary": None,
            }
        )
    panels["word_arith"] = word_eval

    # 2. Length generalization OOD: +1 (8-digit, n=500) and +2 (9-digit, n=500)
    for tag, digits in (("ood_plus1_8d", 8), ("ood_plus2_9d", 9)):
        items: List[Dict[str, object]] = []
        for side in ("below", "above"):
            for _ in range(150):
                a, b, boundary, offset = _gen_carry_cliff_add(rng, digits, "test", side=side)
                items.append(
                    {
                        "task": f"{tag}_add",
                        "digits": digits,
                        "prompt": f"Add: {a} + {b} = ",
                        "answer": str(a + b),
                        "a": a,
                        "b": b,
                        "boundary": boundary,
                        "offset": offset,
                        "side": side,
                    }
                )
        for _ in range(200):
            a, b, boundary = _gen_borrow_chain_sub(rng, digits, "test")
            items.append(
                {
                    "task": f"{tag}_sub",
                    "digits": digits,
                    "prompt": f"Sub: {a} - {b} = ",
                    "answer": str(a - b),
                    "a": a,
                    "b": b,
                    "boundary": boundary,
                    "offset": None,
                    "side": "borrow",
                }
            )
        panels[tag] = items

    # 4. Pre-Final-FFN Linear Probe panels (carry-overflow probes around 10,000 & 100,000)
    # Binary label: 0 = sum just below 10^d (leading digit '9', d digits),
    #               1 = sum on/just above 10^d (leading digit '1', d+1 digits, carry overflow!)
    for split_name, n_per_cell in (("probe_train", 1000), ("probe_test", 500)):
        split = "val" if split_name == "probe_train" else "test"
        probe_items: List[Dict[str, object]] = []
        for digits, fixed_b in ((4, 10000), (5, 100000)):
            for side, label in (("below", 0), ("above", 1)):
                for _ in range(n_per_cell):
                    a, b, boundary, offset = _gen_carry_cliff_add(
                        rng, digits, split, side=side, fixed_boundary=fixed_b
                    )
                    ans_str = str(a + b)
                    probe_items.append(
                        {
                            "task": "probe_boundary",
                            "digits": digits,
                            "prompt": f"Add: {a} + {b} = ",
                            "answer": ans_str,
                            "a": a,
                            "b": b,
                            "boundary": boundary,
                            "offset": offset,
                            "overflow_label": label,
                            "leading_digit": ans_str[0],
                        }
                    )
        panels[split_name] = probe_items

    return panels
