"""Option 1K-Lite Mechanistic Suite:
  1. Full Layer Sweep (`L1..L8`) x Ranks (`r in {1, 2, 4, 8}`) with `FullRes Copy`, `Same-Carry Ctrl`, `Rand Orth Ctrl`
     — resolves why `s4209` shows pure 1D carry (`FullCopy=0%`) at L4 while `s4201` shows `r=4..8` (`FullCopy=100%`) at L4!
  2. Multi-Length Frozen-6d DAS Transfer (`6d -> 8d, 9d, 10d, 12d, 16d`), stratified by `j <= 5` (in-horizon) vs `j >= 6` (OOD horizon),
     comparing Dual-Clock `D4H` vs matched `Full-RoPE + LSD`!
  3. Multi-Column Causal Carry Cascade (`m in {0, 1, 2, 3, 4}`, bidirectional `0->1` and `1->0`) across `6d, 9d, 12d, 16d`:
     6 airtight conditions per `(nd, m)`:
       (a) `das_ar_cascade`                — single-step frozen-6d DAS patch at `pos_j` ONLY, then free AR rollout!
       (b) `forced_digit_no_patch`         — ZERO internal patch; force emitted token `d_j = d_target[j]`, then free AR rollout!
       (c) `das_patch_forced_clean_digit`  — frozen-6d DAS patch at `pos_j`, but force emitted token `d_j = d_clean[j]` (pure KV internal test!)
       (d) `full_residual_ar`              — full residual replacement at `pos_j`, then free AR rollout!
       (e) `same_carry_das_ctrl`           — frozen-6d DAS patch using different-operand SAME-carry donor (must stay clean!)
       (f) `rand_orth_ctrl`                — random orthonormal rank-r control on opposite-carry donor (must stay clean!)
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_V1 = Path(__file__).resolve().parents[1]
for _sub in ("ood_length_gen", "arith_scaling_30m"):
    _p = str(_V1 / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ood_data import rev_digits, unrev_digits
from pareto1k_config import (
    CASCADE_LENGTHS_BY_ND,
    CASCADE_RANKS,
    DAS_RANKS_SWEEP,
    TRANSFER_LENGTHS,
)


def _carry_in_bits(a: int, b: int) -> Tuple[List[int], List[int]]:
    sa, sb, ss = rev_digits(a), rev_digits(b), rev_digits(a + b)
    ci, sd = [], []
    c = 0
    for j in range(len(ss)):
        da = int(sa[j]) if j < len(sa) else 0
        db = int(sb[j]) if j < len(sb) else 0
        ci.append(c)
        sd.append(int(ss[j]))
        c = 1 if (da + db + c) >= 10 else 0
    return ci, sd


def _sample_operand_pair_at_j(
    rng: random.Random,
    nd: int,
    j: int,
    want_c: int,
    forbid_a: int = -1,
    forbid_b: int = -1,
    forbid_s: Sequence[int] = (),
) -> Optional[Tuple[int, int, int, int, int]]:
    for _ in range(160):
        ad = [rng.randint(1, 9) if k == nd - 1 else rng.randint(0, 9) for k in range(nd)]
        bd = [rng.randint(1, 9) if k == nd - 1 else rng.randint(0, 9) for k in range(nd)]
        if want_c == 0:
            ad[j - 1], bd[j - 1] = rng.randint(0, 4), rng.randint(0, 4)
        else:
            ad[j - 1] = rng.randint(5, 9)
            bd[j - 1] = rng.randint(10 - ad[j - 1], 9)
        if ad[j] == forbid_a or bd[j] == forbid_b:
            continue
        a = int("".join(str(x) for x in reversed(ad)))
        b = int("".join(str(x) for x in reversed(bd)))
        ci, sd = _carry_in_bits(a, b)
        if ci[j] != want_c:
            continue
        if sd[j] in forbid_s:
            continue
        return a, b, ad[j], bd[j], sd[j]
    return None


def build_xop_pairs_horizon(
    nd: int,
    n_pairs: int,
    seed: int,
    same_carry: bool = False,
) -> List[Dict]:
    """Build balanced cross-operand carry pairs (`same_carry=False`: opposite carry 0->1/1->0;
    `same_carry=True`: same carry 0->0/1->1 negative control), explicitly stratified across
    `j <= 5` (inside 7d training horizon) and `j >= 6` (beyond 7d horizon, for `nd >= 8`).
    """
    rng = random.Random(seed)
    pairs: List[Dict] = []

    j_in = [j for j in range(2, min(6, nd - 1))]
    j_out = [j for j in range(6, nd - 1)]
    if not j_in:
        j_in = [max(1, nd - 2)]

    tries = 0
    while len(pairs) < n_pairs and tries < n_pairs * 25:
        tries += 1
        idx = len(pairs)
        if j_out and (idx % 2 == 1):
            j = j_out[(idx // 2) % len(j_out)]
            horizon = "j_ge_6"
        else:
            j = j_in[(idx // 2 if j_out else idx) % len(j_in)]
            horizon = "j_le_5"

        rec_c = (idx // 2) % 2 if j_out else (idx % 2)
        don_c = rec_c if same_carry else (1 - rec_c)

        r_res = _sample_operand_pair_at_j(rng, nd, j, rec_c)
        if r_res is None:
            continue
        ar, br, aj_r, bj_r, d_clean = r_res
        # For same_carry=True, d_target is the SPURIOUS opposite-carry digit so flip_pct measures spurious carry flips (~0%)!
        d_target = (aj_r + bj_r + (1 - rec_c)) % 10
        forbid_s = (d_clean, d_target)

        d_res = _sample_operand_pair_at_j(rng, nd, j, don_c, forbid_a=aj_r, forbid_b=bj_r, forbid_s=forbid_s)
        if d_res is None:
            continue
        ad_v, bd_v, aj_d, bj_d, s_don = d_res
        assert aj_d != aj_r and bj_d != bj_r
        assert s_don != d_clean and s_don != d_target and d_target != d_clean

        pairs.append({
            "nd": nd,
            "j": j,
            "horizon": horizon,
            "same_carry": same_carry,
            "rec_c": rec_c,
            "don_c": don_c,
            "prompt_rec": f"Add: {rev_digits(ar)} + {rev_digits(br)} = ",
            "ans_rec": rev_digits(ar + br),
            "prompt_don": f"Add: {rev_digits(ad_v)} + {rev_digits(bd_v)} = ",
            "ans_don": rev_digits(ad_v + bd_v),
            "d_clean": d_clean,
            "d_target": d_target,
            "s_don": s_don,
        })
    return pairs


def build_multicascade_pairs(
    nd: int,
    m_ripple: int,
    n_pairs: int,
    seed: int,
) -> List[Dict]:
    """Build exact bidirectional Multi-Column Causal Carry Cascade pairs with paired
    opposite-carry AND same-carry donors!

    - `m_ripple == 0` (Non-Carry Specificity Control):
        `1 <= a_rec[j] + b_rec[j] <= 7`, so `c_out(j) == 0` under BOTH `c_in=0` and `c_in=1`.
        Injecting/removing carry flips `d_j` by +/-1 while `d_{j+1}..end` MUST stay 100% unchanged!
        Check window = `j .. j+2` (3 digits: 1 flipped + 2 guaranteed untouched).
    - `m_ripple >= 1` (`m`-column `9`-sum ripple cascade):
        `a_rec[t] + b_rec[t] == 9` for all `t in j .. j+m-1` (randomized across all pairs summing to 9!),
        and `a_rec[j+m] + b_rec[j+m] <= 8` (termination column absorbs carry cleanly).
        Flipping `c_in(j)` flips ALL `m+1` columns `j .. j+m` to `a_rec + b_rec +/- 10**j`
        and leaves every column `t > j+m` identical to clean!
        Check window = `j .. j+m` (`m+1` flipped columns).
    """
    rng = random.Random(seed)
    assert m_ripple >= 0
    check_span = 3 if m_ripple == 0 else (m_ripple + 1)
    j_min = 1 if nd <= 6 else 2
    j_max = nd - check_span - 1  # leaves at least 1 untouched top column when possible
    if j_max < j_min:
        j_max = nd - check_span
    assert j_max >= j_min, f"Cannot fit m_ripple={m_ripple} in nd={nd}"
    j_choices = list(range(j_min, j_max + 1))

    pairs: List[Dict] = []
    tries = 0
    while len(pairs) < n_pairs and tries < n_pairs * 40:
        tries += 1
        idx = len(pairs)
        j = j_choices[idx % len(j_choices)]
        rec_c = idx % 2  # balanced 50% 0->1 and 50% 1->0!
        don_c = 1 - rec_c

        # Construct recipient (a_rec, b_rec)
        ad = [rng.randint(1, 9) if k == nd - 1 else rng.randint(0, 9) for k in range(nd)]
        bd = [rng.randint(1, 9) if k == nd - 1 else rng.randint(0, 9) for k in range(nd)]
        # Force c_in(j) == rec_c via column j-1
        if rec_c == 0:
            ad[j - 1], bd[j - 1] = rng.randint(0, 4), rng.randint(0, 4)
        else:
            ad[j - 1] = rng.randint(5, 9)
            bd[j - 1] = rng.randint(10 - ad[j - 1], 9)

        if m_ripple == 0:
            # Non-carry specificity: 1 <= ad[j] + bd[j] <= 7 -> c_out(j) = 0 in BOTH worlds!
            s_j = rng.randint(1, 7)
            ad[j] = rng.randint(0, s_j)
            bd[j] = s_j - ad[j]
            # Also ensure no carry-out ambiguity at top digit
            if j == nd - 1 and (ad[j] == 0 or bd[j] == 0):
                continue
        else:
            # m consecutive 9-sum columns at j .. j+m-1
            for t in range(j, j + m_ripple):
                ad[t] = rng.randint(0, 9)
                bd[t] = 9 - ad[t]
            # Termination column at j+m with sum <= 8 so carry stops cleanly at j+m
            term = j + m_ripple
            if term == nd - 1:
                s_term = rng.randint(2, 8)
                ad[term] = rng.randint(1, s_term - 1)
                bd[term] = s_term - ad[term]
            else:
                s_term = rng.randint(0, 8)
                ad[term] = rng.randint(0, s_term)
                bd[term] = s_term - ad[term]

        ar = int("".join(str(x) for x in reversed(ad)))
        br = int("".join(str(x) for x in reversed(bd)))
        if len(str(ar)) != nd or len(str(br)) != nd:
            continue
        ci_r, sd_r = _carry_in_bits(ar, br)
        if ci_r[j] != rec_c:
            continue

        s_clean = ar + br
        s_cf = s_clean + (10 ** j if rec_c == 0 else -(10 ** j))
        ans_clean = rev_digits(s_clean)
        ans_cf = rev_digits(s_cf)
        if len(ans_clean) != len(ans_cf):
            continue
        if j + check_span > len(ans_clean):
            continue

        # Exact mathematical sanity assertions
        if m_ripple == 0:
            if not (ans_cf[j] != ans_clean[j] and ans_cf[j + 1 :] == ans_clean[j + 1 :]):
                continue
        else:
            all_flipped = all(ans_cf[t] != ans_clean[t] for t in range(j, j + m_ripple + 1))
            tail_same = ans_cf[j + m_ripple + 1 :] == ans_clean[j + m_ripple + 1 :]
            if not (all_flipped and tail_same):
                continue

        d_clean = int(ans_clean[j])
        d_target = int(ans_cf[j])

        # Opposite-carry donor (anti-copy!)
        opp_res = _sample_operand_pair_at_j(
            rng, nd, j, don_c, forbid_a=ad[j], forbid_b=bd[j], forbid_s=(d_clean, d_target),
        )
        if opp_res is None:
            continue
        a_opp, b_opp, _, _, s_opp = opp_res

        # Same-carry negative-control donor (different operands, same carry-in!)
        same_res = _sample_operand_pair_at_j(
            rng, nd, j, rec_c, forbid_a=ad[j], forbid_b=bd[j], forbid_s=(d_clean, d_target),
        )
        if same_res is None:
            continue
        a_same, b_same, _, _, s_same = same_res

        pairs.append({
            "nd": nd,
            "m_ripple": m_ripple,
            "check_span": check_span,
            "j": j,
            "rec_c": rec_c,
            "don_c": don_c,
            "a_rec": str(ar),
            "b_rec": str(br),
            "s_clean": str(s_clean),
            "s_cf": str(s_cf),
            "prompt_rec": f"Add: {rev_digits(ar)} + {rev_digits(br)} = ",
            "ans_rec": ans_clean,
            "ans_cf": ans_cf,
            "clean_window": ans_clean[j : j + check_span],
            "cf_window": ans_cf[j : j + check_span],
            "d_clean": d_clean,
            "d_target": d_target,
            "prompt_opp": f"Add: {rev_digits(a_opp)} + {rev_digits(b_opp)} = ",
            "ans_opp": rev_digits(a_opp + b_opp),
            "s_opp": s_opp,
            "prompt_same": f"Add: {rev_digits(a_same)} + {rev_digits(b_same)} = ",
            "ans_same": rev_digits(a_same + b_same),
            "s_same": s_same,
        })
    return pairs


def _prepare_xop_batches_all_layers(
    model,
    tok,
    digit_ids: List[int],
    pairs: List[Dict],
    device: torch.device,
    keep_unfiltered: bool = False,
) -> Dict[str, object]:
    """Run ONE forward pass over pairs and cache hidden states for ALL layers `0..n_layers-1`."""
    model.eval()
    rec_seqs, don_seqs, d_clean_t, d_tgt_t, s_don_t, horizons = [], [], [], [], [], []
    for it in pairs:
        j = it["j"]
        pr = tok.encode(it["prompt_rec"]).ids + tok.encode(it["ans_rec"][:j]).ids
        pd = tok.encode(it["prompt_don"]).ids + tok.encode(it["ans_don"][:j]).ids
        if len(pr) != len(pd):
            continue
        rec_seqs.append(pr)
        don_seqs.append(pd)
        d_clean_t.append(digit_ids[it["d_clean"]])
        d_tgt_t.append(digit_ids[it["d_target"]])
        s_don_t.append(digit_ids[it["s_don"]])
        horizons.append(it["horizon"])

    by_len: Dict[int, List[int]] = {}
    for i, sq in enumerate(rec_seqs):
        by_len.setdefault(len(sq), []).append(i)

    valid_batches = []
    all_batches = []
    n_total = 0
    n_rec_ok = 0
    n_valid = 0
    n_valid_h = {"j_le_5": 0, "j_ge_6": 0}
    n_total_h = {"j_le_5": 0, "j_ge_6": 0}
    n_rec_ok_h = {"j_le_5": 0, "j_ge_6": 0}

    with torch.no_grad():
        for L, idxs in by_len.items():
            xr = torch.tensor([rec_seqs[i] for i in idxs], dtype=torch.long, device=device)
            xd = torch.tensor([don_seqs[i] for i in idxs], dtype=torch.long, device=device)
            tc = torch.tensor([d_clean_t[i] for i in idxs], dtype=torch.long, device=device)
            tt = torch.tensor([d_tgt_t[i] for i in idxs], dtype=torch.long, device=device)
            ts = torch.tensor([s_don_t[i] for i in idxs], dtype=torch.long, device=device)
            hs = [horizons[i] for i in idxs]
            pos = L - 1

            ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
            with ctx:
                lgr, _, hr_list = model(xr, digit_k_shift=0, use_doc_mask=True, return_hiddens=True)
                lgd, _, hd_list = model(xd, digit_k_shift=0, use_doc_mask=True, return_hiddens=True)

            rec_ok = lgr[:, pos, :].argmax(dim=-1) == tc
            don_ok = lgd[:, pos, :].argmax(dim=-1) == ts
            keep = rec_ok & don_ok

            n_total += len(idxs)
            n_rec_ok += int(rec_ok.sum().item())
            for r_i, htag in enumerate(hs):
                n_total_h[htag] += 1
                if bool(rec_ok[r_i].item()):
                    n_rec_ok_h[htag] += 1
                if bool(keep[r_i].item()):
                    n_valid_h[htag] += 1

            hr_all = [h[:, pos, :].float() for h in hr_list]
            hd_all = [h[:, pos, :].float() for h in hd_list]

            if keep_unfiltered:
                all_batches.append({
                    "xr": xr, "pos": pos, "tc": tc, "tt": tt, "ts": ts,
                    "horizons": hs, "hr_all": hr_all, "hd_all": hd_all,
                })

            if keep.any():
                k_idx = keep.nonzero(as_tuple=False).squeeze(-1).tolist()
                valid_batches.append({
                    "xr": xr[keep], "pos": pos, "tc": tc[keep], "tt": tt[keep], "ts": ts[keep],
                    "horizons": [hs[k] for k in k_idx],
                    "hr_all": [h[keep] for h in hr_all],
                    "hd_all": [h[keep] for h in hd_all],
                })
                n_valid += int(keep.sum().item())

    return {
        "valid_batches": valid_batches,
        "all_batches": all_batches,
        "n_total": n_total,
        "n_rec_ok": n_rec_ok,
        "n_valid": n_valid,
        "clean_rec_acc_pct": round(100.0 * n_rec_ok / max(1, n_total), 2),
        "n_total_by_horizon": n_total_h,
        "n_rec_ok_by_horizon": n_rec_ok_h,
        "n_valid_by_horizon": n_valid_h,
        "clean_rec_acc_by_horizon": {
            h: round(100.0 * n_rec_ok_h[h] / max(1, n_total_h[h]), 2) for h in ("j_le_5", "j_ge_6")
        },
    }


def _train_das_subspace(
    model,
    valid_batches: List[Dict],
    layer_idx: int,
    rank: int,
    device: torch.device,
    steps: int = 65,
    lr: float = 0.08,
    seed: int = 0,
) -> torch.Tensor:
    """Train orthonormal DAS basis Q (D, rank) with exact QR retraction on frozen model weights."""
    D = model.spec.d_model
    g = torch.Generator(device=device)
    g.manual_seed(seed + rank * 997 + layer_idx * 31)
    A = nn.Parameter(torch.randn(D, rank, device=device, generator=g) * 0.1)
    opt = torch.optim.Adam([A], lr=lr)

    prev_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    try:
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            Q, _ = torch.linalg.qr(A)
            tot_loss = torch.zeros((), device=device)
            n_b = 0
            for b in valid_batches:
                xr, pos, tt = b["xr"], b["pos"], b["tt"]
                hr, hd = b["hr_all"][layer_idx], b["hd_all"][layer_idx]
                delta = hd - hr
                hp = hr + (delta @ Q) @ Q.T

                def _pfn(x, h_new=hp, p=pos):
                    out = x.clone()
                    out[:, p, :] = h_new.to(x.dtype)
                    return out

                ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.enable_grad()
                with ctx:
                    lg, _ = model(xr, digit_k_shift=0, use_doc_mask=True, patch_layer_idx=layer_idx, patch_fn=_pfn)
                tot_loss = tot_loss + F.cross_entropy(lg[:, pos, :].float(), tt)
                n_b += 1
            if n_b == 0:
                break
            (tot_loss / n_b).backward()
            opt.step()
    finally:
        for p, rq in zip(model.parameters(), prev_req):
            p.requires_grad_(rq)

    with torch.no_grad():
        Q_final, _ = torch.linalg.qr(A)
    return Q_final.detach()


def _eval_xop_subspace_horizon(
    model,
    batches: List[Dict],
    layer_idx: int,
    Q: Optional[torch.Tensor],
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate single-step cross-operand carry transplant overall AND stratified by `j_le_5` vs `j_ge_6`."""
    model.eval()
    stats = {
        k: {"n": 0, "flip": 0, "copy": 0, "clean": 0}
        for k in ("all", "j_le_5", "j_ge_6")
    }
    with torch.no_grad():
        for b in batches:
            xr, pos, tc, tt, ts = b["xr"], b["pos"], b["tc"], b["tt"], b["ts"]
            hr, hd = b["hr_all"][layer_idx], b["hd_all"][layer_idx]
            if Q is None:
                hp = hd
            else:
                delta = hd - hr
                hp = hr + (delta @ Q) @ Q.T

            def _pfn(x, h_new=hp, p=pos):
                x2 = x.clone()
                x2[:, p, :] = h_new.to(x.dtype)
                return x2

            ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
            with ctx:
                lg, _ = model(xr, digit_k_shift=0, use_doc_mask=True, patch_layer_idx=layer_idx, patch_fn=_pfn)
            pr = lg[:, pos, :].argmax(dim=-1)
            f_m = (pr == tt).cpu().tolist()
            c_m = (pr == ts).cpu().tolist()
            k_m = (pr == tc).cpu().tolist()
            for r_i, htag in enumerate(b["horizons"]):
                for bucket in ("all", htag):
                    st = stats[bucket]
                    st["n"] += 1
                    st["flip"] += int(f_m[r_i])
                    st["copy"] += int(c_m[r_i])
                    st["clean"] += int(k_m[r_i])

    out = {}
    for bucket, st in stats.items():
        n = max(1, st["n"])
        out[bucket] = {
            "n": st["n"],
            "flip_pct": round(100.0 * st["flip"] / n, 2) if st["n"] > 0 else 0.0,
            "copy_pct": round(100.0 * st["copy"] / n, 2) if st["n"] > 0 else 0.0,
            "clean_pct": round(100.0 * st["clean"] / n, 2) if st["n"] > 0 else 0.0,
        }
    return out


def _eval_multicascade_condition(
    model,
    tok,
    batches: List[Dict],
    layer_idx: int,
    Q: Optional[torch.Tensor],
    mode: str,
    device: torch.device,
) -> Dict[str, object]:
    """Run one multi-column cascade condition across valid batches.
    Modes:
      - `das_ar`:                 patch at `pos` using `Q` on `opp` donor, free AR rollout
      - `forced_digit_no_patch`:  NO patch; force emitted token `d_j = d_target[j]`, free AR rollout
      - `das_forced_clean_digit`: patch at `pos` using `Q` on `opp` donor, force emitted token `d_j = d_clean[j]`, free AR rollout
      - `full_residual_ar`:       full residual patch (`Q=None`) on `opp` donor, free AR rollout
      - `same_carry_das`:         patch at `pos` using `Q` on `same` donor, free AR rollout
      - `rand_orth_ctrl`:         patch at `pos` using random `Q` on `opp` donor, free AR rollout
    """
    model.eval()
    totals = {
        k: {
            "n": 0, "col0_flip": 0, "full_cascade": 0, "downstream_ok": 0,
            "downstream_given_col0": 0, "full_suffix": 0, "unchanged_clean": 0,
            "col0_copy_donor": 0,
        }
        for k in ("all", "dir_0_to_1", "dir_1_to_0")
    }
    examples: List[Dict[str, object]] = []

    with torch.no_grad():
        for b in batches:
            xr = b["xr"]
            pos = b["pos"]
            span = b["check_span"]
            max_new = b["max_new"]
            hr = b["hr_all"][layer_idx]
            hd = b["hs_all"][layer_idx] if mode == "same_carry_das" else b["ho_all"][layer_idx]

            patch_fn = None
            patch_li = None
            force_tok = None

            if mode in ("das_ar", "das_forced_clean_digit", "same_carry_das", "rand_orth_ctrl"):
                assert Q is not None
                delta = hd - hr
                hp = hr + (delta @ Q) @ Q.T
                patch_li = layer_idx

                def _pfn(x, h_new=hp, p=pos):
                    x2 = x.clone()
                    x2[:, p, :] = h_new.to(x.dtype)
                    return x2

                patch_fn = _pfn
                if mode == "das_forced_clean_digit":
                    force_tok = b["tc"]
            elif mode == "full_residual_ar":
                patch_li = layer_idx

                def _pfn_full(x, h_new=hd, p=pos):
                    x2 = x.clone()
                    x2[:, p, :] = h_new.to(x.dtype)
                    return x2

                patch_fn = _pfn_full
            elif mode == "forced_digit_no_patch":
                force_tok = b["tt"]
            else:
                raise ValueError(f"Unknown cascade mode: {mode}")

            ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
            with ctx:
                gen_t, first_lg = model.generate_cached_with_patch(
                    xr,
                    max_new_tokens=max_new,
                    digit_k_shift=0,
                    patch_layer_idx=patch_li,
                    patch_fn=patch_fn,
                    force_first_token=force_tok,
                )

            gen_np = gen_t.cpu().tolist()
            raw_first = first_lg.argmax(dim=-1).cpu().tolist()
            eos_id = model.eos_id

            for r_i, item in enumerate(b["items"]):
                toks = []
                for tid in gen_np[r_i]:
                    if tid == eos_id:
                        break
                    toks.append(tid)
                txt = tok.decode(toks, skip_special_tokens=True).split("\n")[0].strip()
                pred_suffix = txt.split()[0] if txt.split() else ""
                pred_win = pred_suffix[:span]

                clean_win = item["clean_window"]
                cf_win = item["cf_window"]
                cf_suffix = item["ans_cf"][item["j"] :]

                col0_ok = int(len(pred_win) >= 1 and pred_win[0] == cf_win[0])
                full_casc = int(pred_win == cf_win)
                down_ok = int(len(pred_win) >= span and pred_win[1:span] == cf_win[1:span])
                full_suf = int(pred_suffix == cf_suffix)
                unch = int(pred_win == clean_win)
                raw_copy = int(raw_first[r_i] == b["to_s"][r_i])

                dkey = "dir_0_to_1" if item["rec_c"] == 0 else "dir_1_to_0"
                for bucket in ("all", dkey):
                    st = totals[bucket]
                    st["n"] += 1
                    st["col0_flip"] += col0_ok
                    st["full_cascade"] += full_casc
                    st["downstream_ok"] += down_ok
                    if col0_ok:
                        st["downstream_given_col0"] += down_ok
                    st["full_suffix"] += full_suf
                    st["unchanged_clean"] += unch
                    st["col0_copy_donor"] += raw_copy

                if len(examples) < 4:
                    examples.append({
                        "a_rec": item["a_rec"], "b_rec": item["b_rec"],
                        "j": item["j"], "m_ripple": item["m_ripple"], "dir": dkey,
                        "clean_win": clean_win, "cf_win": cf_win, "pred_win": pred_win,
                        "full_cascade_ok": bool(full_casc),
                    })

    out = {}
    for bucket, st in totals.items():
        n = max(1, st["n"])
        c0 = max(1, st["col0_flip"])
        out[bucket] = {
            "n": st["n"],
            "col0_flip_pct": round(100.0 * st["col0_flip"] / n, 2) if st["n"] > 0 else 0.0,
            "full_cascade_exact_pct": round(100.0 * st["full_cascade"] / n, 2) if st["n"] > 0 else 0.0,
            "downstream_only_pct": round(100.0 * st["downstream_ok"] / n, 2) if st["n"] > 0 else 0.0,
            "downstream_given_col0_pct": round(100.0 * st["downstream_given_col0"] / c0, 2) if st["col0_flip"] > 0 else 0.0,
            "full_suffix_exact_pct": round(100.0 * st["full_suffix"] / n, 2) if st["n"] > 0 else 0.0,
            "unchanged_clean_pct": round(100.0 * st["unchanged_clean"] / n, 2) if st["n"] > 0 else 0.0,
            "col0_copy_donor_pct": round(100.0 * st["col0_copy_donor"] / n, 2) if st["n"] > 0 else 0.0,
        }
    out["samples"] = examples
    return out


def _prepare_multicascade_batches(
    model,
    tok,
    digit_ids: List[int],
    pairs: List[Dict],
    device: torch.device,
) -> Tuple[List[Dict], int, int]:
    """Filter cascade pairs strictly to those where unpatched AR gets Recipient's ENTIRE clean window
    `j .. j+check_span-1` exact AND opposite & same donors get their `j`-th output digit exact!"""
    model.eval()
    rows = []
    for it in pairs:
        j = it["j"]
        pr = tok.encode(it["prompt_rec"]).ids + tok.encode(it["ans_rec"][:j]).ids
        po = tok.encode(it["prompt_opp"]).ids + tok.encode(it["ans_opp"][:j]).ids
        ps = tok.encode(it["prompt_same"]).ids + tok.encode(it["ans_same"][:j]).ids
        if len(pr) == len(po) == len(ps):
            rows.append((it, pr, po, ps))

    by_len: Dict[int, List[int]] = {}
    for idx, (_it, pr, _po, _ps) in enumerate(rows):
        by_len.setdefault(len(pr), []).append(idx)

    valid_batches = []
    n_total = len(rows)
    n_valid = 0
    eos_id = model.eos_id

    with torch.no_grad():
        for L, idxs in by_len.items():
            sub_items = [rows[i][0] for i in idxs]
            xr = torch.tensor([rows[i][1] for i in idxs], dtype=torch.long, device=device)
            xo = torch.tensor([rows[i][2] for i in idxs], dtype=torch.long, device=device)
            xs = torch.tensor([rows[i][3] for i in idxs], dtype=torch.long, device=device)
            tc = torch.tensor([digit_ids[it["d_clean"]] for it in sub_items], dtype=torch.long, device=device)
            tt = torch.tensor([digit_ids[it["d_target"]] for it in sub_items], dtype=torch.long, device=device)
            to_s = torch.tensor([digit_ids[it["s_opp"]] for it in sub_items], dtype=torch.long, device=device)
            ts_s = torch.tensor([digit_ids[it["s_same"]] for it in sub_items], dtype=torch.long, device=device)
            span = sub_items[0]["check_span"]
            max_new = max(len(it["ans_rec"]) - it["j"] for it in sub_items) + 3
            pos = L - 1

            ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
            with ctx:
                _, _, hr_list = model(xr, digit_k_shift=0, use_doc_mask=True, return_hiddens=True)
                lgo, _, ho_list = model(xo, digit_k_shift=0, use_doc_mask=True, return_hiddens=True)
                lgs, _, hs_list = model(xs, digit_k_shift=0, use_doc_mask=True, return_hiddens=True)
                clean_gen, _ = model.generate_cached(xr, max_new_tokens=max_new, digit_k_shift=0)

            clean_np = clean_gen.cpu().tolist()
            opp_ok = (lgo[:, pos, :].argmax(dim=-1) == to_s).cpu().tolist()
            same_ok = (lgs[:, pos, :].argmax(dim=-1) == ts_s).cpu().tolist()

            keep_list = []
            for r_i, it in enumerate(sub_items):
                toks = []
                for tid in clean_np[r_i]:
                    if tid == eos_id:
                        break
                    toks.append(tid)
                txt = tok.decode(toks, skip_special_tokens=True).split("\n")[0].strip()
                pred_suf = txt.split()[0] if txt.split() else ""
                rec_win_ok = pred_suf[:span] == it["clean_window"]
                keep_list.append(bool(rec_win_ok and opp_ok[r_i] and same_ok[r_i]))

            keep = torch.tensor(keep_list, dtype=torch.bool, device=device)
            if keep.any():
                k_idxs = [i for i, f in enumerate(keep_list) if f]
                valid_batches.append({
                    "xr": xr[keep], "pos": pos, "check_span": span, "max_new": max_new,
                    "tc": tc[keep], "tt": tt[keep],
                    "to_s": [int(to_s[i].item()) for i in k_idxs],
                    "items": [sub_items[i] for i in k_idxs],
                    "hr_all": [h[keep, pos, :].float() for h in hr_list],
                    "ho_all": [h[keep, pos, :].float() for h in ho_list],
                    "hs_all": [h[keep, pos, :].float() for h in hs_list],
                })
                n_valid += len(k_idxs)

    return valid_batches, n_valid, n_total


def run_option1k_mechanistic_suite(
    model,
    tok,
    digit_ids: List[int],
    device: torch.device,
    seed: int = 20261224,
    smoke_mode: bool = False,
) -> Tuple[Dict[str, object], Dict[str, torch.Tensor]]:
    """Run all 3 Option 1K-Lite mechanistic experiments on a trained model:
      1. Full L1..L8 Layer Sweep (r in {1,2,4,8}, 6d ID -> 6d val & 9d OOD, FullCopy, Same-Carry & Rand Ctrl)
      2. Frozen-6d Multi-Length Transfer (6d, 8d, 9d, 10d, 12d, 16d; stratified j<=5 vs j>=6; valid + unfiltered)
      3. Multi-Column Causal Carry Cascade (m in {0,1,2,3,4} across 6d, 9d, 12d, 16d; 6 conditions incl. 3-way dissociation!)
    Returns `(results_dict, saved_q_bases)` where `saved_q_bases` holds the frozen 6d orthonormal Q tensors.
    """
    n_layers = model.spec.n_layers
    D = model.spec.d_model
    das_steps = 12 if smoke_mode else 65
    n_tr6 = 24 if smoke_mode else 160
    n_va = 20 if smoke_mode else 120
    n_casc = 16 if smoke_mode else 100
    ranks_sweep = (1, 4) if smoke_mode else DAS_RANKS_SWEEP
    ranks_casc = (1, 4) if smoke_mode else CASCADE_RANKS
    transfer_lens = (6, 9) if smoke_mode else TRANSFER_LENGTHS
    casc_map = {6: (0, 1), 9: (0, 1, 2)} if smoke_mode else CASCADE_LENGTHS_BY_ND

    # Prepare 6d train, 6d val, 9d val (opposite + same-carry)
    tr6_pairs = build_xop_pairs_horizon(6, n_tr6, seed + 1, same_carry=False)
    va6_pairs = build_xop_pairs_horizon(6, n_va, seed + 2, same_carry=False)
    va9_pairs = build_xop_pairs_horizon(9, n_va, seed + 3, same_carry=False)
    va9_same = build_xop_pairs_horizon(9, n_va, seed + 4, same_carry=True)

    tr6_pack = _prepare_xop_batches_all_layers(model, tok, digit_ids, tr6_pairs, device, keep_unfiltered=False)
    va6_pack = _prepare_xop_batches_all_layers(model, tok, digit_ids, va6_pairs, device, keep_unfiltered=True)
    va9_pack = _prepare_xop_batches_all_layers(model, tok, digit_ids, va9_pairs, device, keep_unfiltered=True)
    va9_same_pack = _prepare_xop_batches_all_layers(model, tok, digit_ids, va9_same, device, keep_unfiltered=False)

    g_rnd = torch.Generator(device=device)
    g_rnd.manual_seed(seed + 777)
    rand_qs: Dict[int, torch.Tensor] = {}
    for r in set(ranks_sweep) | set(ranks_casc):
        qr, _ = torch.linalg.qr(torch.randn(D, r, device=device, generator=g_rnd))
        rand_qs[r] = qr.detach()

    # =========================================================================
    # EXPERIMENT B: Full Layer Sweep L1..L8 x Ranks r in {1, 2, 4, 8}
    # =========================================================================
    layer_sweep: Dict[str, Dict[str, object]] = {}
    q_by_layer_rank: Dict[Tuple[int, int], torch.Tensor] = {}

    for li in range(n_layers):
        lkey = f"L{li + 1}"
        full_6d = _eval_xop_subspace_horizon(model, va6_pack["valid_batches"], li, None, device)
        full_9d_val = _eval_xop_subspace_horizon(model, va9_pack["valid_batches"], li, None, device)
        full_9d_unf = _eval_xop_subspace_horizon(model, va9_pack["all_batches"], li, None, device)

        by_rank = {}
        for r in ranks_sweep:
            Q = _train_das_subspace(model, tr6_pack["valid_batches"], li, r, device, steps=das_steps, lr=0.08, seed=seed)
            q_by_layer_rank[(li, r)] = Q
            ev_6d = _eval_xop_subspace_horizon(model, va6_pack["valid_batches"], li, Q, device)
            ev_9d_val = _eval_xop_subspace_horizon(model, va9_pack["valid_batches"], li, Q, device)
            ev_9d_unf = _eval_xop_subspace_horizon(model, va9_pack["all_batches"], li, Q, device)
            ev_9d_same = _eval_xop_subspace_horizon(model, va9_same_pack["valid_batches"], li, Q, device)
            ev_9d_rnd = _eval_xop_subspace_horizon(model, va9_pack["valid_batches"], li, rand_qs[r], device)
            by_rank[str(r)] = {
                "das_6d_valid": ev_6d,
                "das_9d_valid": ev_9d_val,
                "das_9d_unfiltered": ev_9d_unf,
                "same_carry_9d_valid": ev_9d_same,
                "rand_ctrl_9d_valid": ev_9d_rnd,
            }

        layer_sweep[lkey] = {
            "layer_idx_0based": li,
            "full_res_6d_valid": full_6d,
            "full_res_9d_valid": full_9d_val,
            "full_res_9d_unfiltered": full_9d_unf,
            "by_rank": by_rank,
        }

    # Select canonical L4 (idx 3 if n_layers>=4 else n_layers//2) AND best carry layer on 6d val (strictly ID selection!)
    canon_li = min(3, n_layers - 1)
    best_r_ref = max(ranks_sweep)

    def _layer_id_score(li: int) -> float:
        entry = layer_sweep[f"L{li + 1}"]["by_rank"][str(best_r_ref)]["das_6d_valid"]["all"]
        return float(entry["flip_pct"]) - 0.5 * float(entry["copy_pct"])

    best_li = max(range(n_layers), key=_layer_id_score)

    # =========================================================================
    # EXPERIMENT C: Frozen-6d Multi-Length Transfer (6d -> 8d, 9d, 10d, 12d, 16d)
    # =========================================================================
    eval_layers = sorted({canon_li, best_li})
    length_transfer: Dict[str, Dict[str, object]] = {}
    for nd in transfer_lens:
        p_opp = build_xop_pairs_horizon(nd, n_va, seed + 100 + nd * 13, same_carry=False)
        p_same = build_xop_pairs_horizon(nd, n_va, seed + 200 + nd * 13, same_carry=True)
        pk_opp = _prepare_xop_batches_all_layers(model, tok, digit_ids, p_opp, device, keep_unfiltered=True)
        pk_same = _prepare_xop_batches_all_layers(model, tok, digit_ids, p_same, device, keep_unfiltered=False)

        by_layer_out = {}
        for li in eval_layers:
            lkey = f"L{li + 1}"
            full_v = _eval_xop_subspace_horizon(model, pk_opp["valid_batches"], li, None, device)
            full_u = _eval_xop_subspace_horizon(model, pk_opp["all_batches"], li, None, device)
            r_out = {}
            for r in ranks_casc:
                Q = q_by_layer_rank[(li, r)]
                r_out[str(r)] = {
                    "das_valid": _eval_xop_subspace_horizon(model, pk_opp["valid_batches"], li, Q, device),
                    "das_unfiltered": _eval_xop_subspace_horizon(model, pk_opp["all_batches"], li, Q, device),
                    "same_carry_valid": _eval_xop_subspace_horizon(model, pk_same["valid_batches"], li, Q, device),
                    "rand_ctrl_valid": _eval_xop_subspace_horizon(model, pk_opp["valid_batches"], li, rand_qs[r], device),
                }
            by_layer_out[lkey] = {"full_res_valid": full_v, "full_res_unfiltered": full_u, "by_rank": r_out}

        length_transfer[f"{nd}d"] = {
            "nd": nd,
            "n_total_opp": pk_opp["n_total"],
            "n_valid_opp": pk_opp["n_valid"],
            "clean_rec_acc_pct": pk_opp["clean_rec_acc_pct"],
            "clean_rec_acc_by_horizon": pk_opp["clean_rec_acc_by_horizon"],
            "n_valid_by_horizon": pk_opp["n_valid_by_horizon"],
            "by_layer": by_layer_out,
        }

    # =========================================================================
    # EXPERIMENT A: Multi-Column Causal Carry Cascade (m in {0, 1, 2, 3, 4})
    #   Run at canonical L4 (and also at best_li if best_li != canon_li on 9d!)
    # =========================================================================
    # Pick best rank strictly on 6d ID validation at canon_li (zero OOD leakage!)
    best_r_canon = max(
        ranks_casc,
        key=lambda r: float(layer_sweep[f"L{canon_li + 1}"]["by_rank"][str(r)]["das_6d_valid"]["all"]["flip_pct"]),
    )

    multicascade: Dict[str, Dict[str, object]] = {}
    for nd, m_list in casc_map.items():
        nd_out = {}
        for m in m_list:
            cpairs = build_multicascade_pairs(nd, m, n_casc, seed + 500 + nd * 31 + m * 7)
            c_batches, n_val, n_tot = _prepare_multicascade_batches(model, tok, digit_ids, cpairs, device)

            # Evaluate primary rank (best_r_canon) across ALL 6 conditions!
            Q_best = q_by_layer_rank[(canon_li, best_r_canon)]
            Q_rnd_best = rand_qs[best_r_canon]
            conds = {
                "das_ar": _eval_multicascade_condition(model, tok, c_batches, canon_li, Q_best, "das_ar", device),
                "forced_digit_no_patch": _eval_multicascade_condition(model, tok, c_batches, canon_li, None, "forced_digit_no_patch", device),
                "das_forced_clean_digit": _eval_multicascade_condition(model, tok, c_batches, canon_li, Q_best, "das_forced_clean_digit", device),
                "full_residual_ar": _eval_multicascade_condition(model, tok, c_batches, canon_li, None, "full_residual_ar", device),
                "same_carry_das": _eval_multicascade_condition(model, tok, c_batches, canon_li, Q_best, "same_carry_das", device),
                "rand_orth_ctrl": _eval_multicascade_condition(model, tok, c_batches, canon_li, Q_rnd_best, "rand_orth_ctrl", device),
            }
            # Also report rank-by-rank `das_ar` for all `ranks_casc` (r=1, 4, 8) cleanly!
            das_by_rank = {}
            for r in ranks_casc:
                if r == best_r_canon:
                    das_by_rank[str(r)] = conds["das_ar"]["all"]
                else:
                    das_by_rank[str(r)] = _eval_multicascade_condition(
                        model, tok, c_batches, canon_li, q_by_layer_rank[(canon_li, r)], "das_ar", device
                    )["all"]

            # If best_li != canon_li and nd == 9, also record best_li `das_ar` for layer-depth comparison!
            best_layer_bonus = None
            if best_li != canon_li and nd == 9:
                best_layer_bonus = _eval_multicascade_condition(
                    model, tok, c_batches, best_li, q_by_layer_rank[(best_li, best_r_ref)], "das_ar", device
                )["all"]

            nd_out[f"m{m}"] = {
                "nd": nd,
                "m_ripple": m,
                "n_total": n_tot,
                "n_valid": n_val,
                "layer_1based": canon_li + 1,
                "primary_rank": best_r_canon,
                "conditions": conds,
                "das_ar_by_rank": das_by_rank,
                "best_id_layer_das_ar": best_layer_bonus,
            }
        multicascade[f"{nd}d"] = nd_out

    saved_q_bases = {f"L{li+1}_r{r}": Q.detach().cpu() for (li, r), Q in q_by_layer_rank.items()}

    results = {
        "canon_layer_1based": canon_li + 1,
        "best_id_layer_1based": best_li + 1,
        "best_id_rank_at_canon": best_r_canon,
        "n_train_6d_valid": tr6_pack["n_valid"],
        "n_val_6d_valid": va6_pack["n_valid"],
        "n_val_9d_valid": va9_pack["n_valid"],
        "layer_sweep": layer_sweep,
        "length_transfer": length_transfer,
        "multicascade": multicascade,
    }
    return results, saved_q_bases
