"""Round 2 Zero-Cloud-Spend Local Forensic Controls on Synced 30M D4H Checkpoints (s4201*, s4208*, s4209*):
  1. Propagated-Carry Audit (a_{j-1} + b_{j-1} = 9, 1-step & 2-step chains) testing ALREADY-FROZEN 6d Q_das
     to break the generate/kill (a_{j-1} >= 5) sampling confound.
  2. Direct Comparator Test of Eq. (2) (c_{j+1} = 1[a_j + b_j > d_j]) by forcing EVERY digit d_j in {0..9}
     across sum classes s_j = a_j + b_j in {5, 8, 9, 10, 14}.
  3. True Binary Carry-Label Shuffled DAS Control (50/50 random choice of d_clean vs d_target) vs 10-way digit shuffle.
  4. Calibrated Out-of-Sample-mu English PPL Ablation on en_val.bin (512 strided eval seqs, disjoint 64-seq calibration)
     comparing Q_das (r=8) against 10 random 8D draws, Top-8 English PCA, and Bottom-8 English PCA + Out-of-Sample-mu Math Ablation.
  5. Geometric Alignment / Subspace-Illusion Diagnostic (Makelov et al., 2024): principal angles / cosine similarity
     between Q_das (r=1, r=8) and natural difference-in-means carry direction + Ridge probe + variance fraction + 1D mean-diff patch.
  6. Exact Data Disjointness Audit for Proc-FC (canonical_bucket check + 6d DAS/cascade overlap rate) + exact raw 1K JSON
     denominators (DAS+ClnKV, m=0 specificity, Full-Res per-seed, same-carry col0_flip vs unchanged).
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
V1_DIR = THIS_DIR.parent
for sub in ("pareto_1k_cascade", "pareto_1j_das_seed4201", "pareto_digit_rope", "beam_sw_ssmax", "ood_nope_abacus", "ood_length_gen", "arith_scaling_30m"):
    p = str(V1_DIR / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from math_data import canonical_bucket, in_split
from ood_data import rev_digits
from tokenizer_util import load_tokenizer
from pareto1k_config import OPTION1K_BY_ID, SCALE_30M, SEQ_LEN
from pareto1k_model import Pareto1KLoomNanoModel
from cascade_and_das_suite import (
    _carry_in_bits,
    _eval_xop_subspace_horizon,
    _prepare_xop_batches_all_layers,
    _train_das_subspace,
    build_multicascade_pairs,
    build_xop_pairs_horizon,
)


# ---------------------------------------------------------------------------
# 1. Propagated-Carry Anti-Copy Pairs (a_{j-1} + b_{j-1} == 9)
# ---------------------------------------------------------------------------
def _sample_propagated_carry_operand(
    rng: random.Random,
    nd: int,
    j: int,
    want_c: int,
    prop_depth: int = 1,
    forbid_a: int = -1,
    forbid_b: int = -1,
    forbid_s: Sequence[int] = (),
) -> Optional[Tuple[int, int, int, int, int]]:
    """Sample (a, b) where columns j-1 .. j-prop_depth ALL satisfy a_t + b_t == 9 (strictly propagate!),
    and carry originates purely from column j - prop_depth - 1 (generate vs kill)."""
    src_col = j - prop_depth - 1
    assert src_col >= 0
    for _ in range(240):
        ad = [rng.randint(1, 9) if k == nd - 1 else rng.randint(0, 9) for k in range(nd)]
        bd = [rng.randint(1, 9) if k == nd - 1 else rng.randint(0, 9) for k in range(nd)]
        # Source column generates or kills carry
        if want_c == 0:
            ad[src_col], bd[src_col] = rng.randint(0, 4), rng.randint(0, 4)
        else:
            ad[src_col] = rng.randint(5, 9)
            bd[src_col] = rng.randint(10 - ad[src_col], 9)
        # Strictly propagate columns j-prop_depth .. j-1 (uniform over all 10 pairs summing to 9!)
        for t in range(src_col + 1, j):
            d = rng.randint(0, 9)
            ad[t] = d
            bd[t] = 9 - d
        if ad[j] == forbid_a or bd[j] == forbid_b:
            continue
        a = int("".join(str(x) for x in reversed(ad)))
        b = int("".join(str(x) for x in reversed(bd)))
        if len(str(a)) != nd or len(str(b)) != nd:
            continue
        ci, sd = _carry_in_bits(a, b)
        if ci[j] != want_c:
            continue
        if sd[j] in forbid_s:
            continue
        return a, b, ad[j], bd[j], sd[j]
    return None


def build_propagated_xop_pairs(
    nd: int,
    n_pairs: int,
    seed: int,
    prop_depth: int = 1,
    same_carry: bool = False,
) -> List[Dict]:
    rng = random.Random(seed)
    j_min = prop_depth + 1
    j_choices = list(range(j_min, nd - 1))
    pairs: List[Dict] = []
    tries = 0
    while len(pairs) < n_pairs and tries < n_pairs * 30:
        tries += 1
        idx = len(pairs)
        j = j_choices[idx % len(j_choices)]
        rec_c = idx % 2
        don_c = rec_c if same_carry else (1 - rec_c)
        r_res = _sample_propagated_carry_operand(rng, nd, j, rec_c, prop_depth=prop_depth)
        if r_res is None:
            continue
        ar, br, aj_r, bj_r, d_clean = r_res
        d_target = (aj_r + bj_r + (1 - rec_c)) % 10
        d_res = _sample_propagated_carry_operand(
            rng, nd, j, don_c, prop_depth=prop_depth,
            forbid_a=aj_r, forbid_b=bj_r, forbid_s=(d_clean, d_target),
        )
        if d_res is None:
            continue
        ad_v, bd_v, _, _, s_don = d_res
        pairs.append({
            "nd": nd, "j": j, "horizon": "j_ge_6" if j >= 6 else "j_le_5",
            "same_carry": same_carry, "rec_c": rec_c, "don_c": don_c,
            "prompt_rec": f"Add: {rev_digits(ar)} + {rev_digits(br)} = ", "ans_rec": rev_digits(ar + br),
            "prompt_don": f"Add: {rev_digits(ad_v)} + {rev_digits(bd_v)} = ", "ans_don": rev_digits(ad_v + bd_v),
            "d_clean": d_clean, "d_target": d_target, "s_don": s_don,
        })
    return pairs


# ---------------------------------------------------------------------------
# 2. Direct Eq. (2) Comparator Test: Force d_j in {0..9} across s_j in {5,8,9,10,14}
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_eq2_comparator_grid(
    model,
    tok,
    digit_ids: List[int],
    device: torch.device,
    nd: int = 9,
    n_per_sum: int = 30,
    seed: int = 20261229,
) -> Dict[str, object]:
    """For s_j = a_j + b_j in {5, 8, 9, 10, 14}, force EVERY digit d_j in {0..9} at step j
    and inspect the predicted next digit d_{j+1} (where a_{j+1}+b_{j+1} <= 7 so c_{j+1} in {0,1}
    is uniquely identifiable). Directly tests c_{j+1} = 1[a_j + b_j > d_j] vs d_j==0 heuristic!"""
    rng = random.Random(seed)
    id_to_d = {tid: d for d, tid in enumerate(digit_ids)}
    out: Dict[str, object] = {}

    for s_j in (5, 8, 9, 10, 14):
        # Sample n_per_sum base problems where clean model gets d_{j+1} right
        items = []
        tries = 0
        j_choices = [3, 4, 5]
        while len(items) < n_per_sum and tries < n_per_sum * 40:
            tries += 1
            j = j_choices[len(items) % len(j_choices)]
            ad = [rng.randint(1, 9) if k == nd - 1 else rng.randint(0, 9) for k in range(nd)]
            bd = [rng.randint(1, 9) if k == nd - 1 else rng.randint(0, 9) for k in range(nd)]
            lo_a = max(0, s_j - 9)
            hi_a = min(9, s_j)
            ad[j] = rng.randint(lo_a, hi_a)
            bd[j] = s_j - ad[j]
            # Column j+1 has sum <= 7 so c=0 -> s_{j+1} and c=1 -> s_{j+1}+1 are both clean digits without wrap ambiguity
            s_next = rng.randint(1, 7)
            ad[j + 1] = rng.randint(0, s_next)
            bd[j + 1] = s_next - ad[j + 1]
            a = int("".join(str(x) for x in reversed(ad)))
            b = int("".join(str(x) for x in reversed(bd)))
            if len(str(a)) != nd or len(str(b)) != nd:
                continue
            ans = rev_digits(a + b)
            prompt = f"Add: {rev_digits(a)} + {rev_digits(b)} = "
            prefix_ids = tok.encode(prompt).ids + tok.encode(ans[:j]).ids
            items.append({
                "prefix_ids": prefix_ids,
                "s_next": s_next,
                "true_dj": int(ans[j]),
                "true_dnext": int(ans[j + 1]),
            })

        # Verify clean predictions first, then force every d_j in 0..9 in one batched forward pass per sequence length
        by_d: Dict[str, Dict[str, float]] = {}
        eq2_match_tot = 0
        eq2_n_tot = 0
        # Filter to clean-valid base items
        valid_items = []
        for it in items:
            seq = it["prefix_ids"] + [digit_ids[it["true_dj"]]]
            x = torch.tensor([seq], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                lg, _ = model(x, digit_k_shift=0, use_doc_mask=True)
            pred_id = int(lg[0, -1, :].argmax().item())
            if pred_id == digit_ids[it["true_dnext"]]:
                valid_items.append(it)

        for dj in range(10):
            c1 = c0 = other = 0
            # Batch by length
            by_len: Dict[int, List[Dict]] = {}
            for it in valid_items:
                by_len.setdefault(len(it["prefix_ids"]), []).append(it)
            for L, grp in by_len.items():
                x = torch.tensor([it["prefix_ids"] + [digit_ids[dj]] for it in grp], dtype=torch.long, device=device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    lg, _ = model(x, digit_k_shift=0, use_doc_mask=True)
                preds = lg[:, -1, :].argmax(dim=-1).cpu().tolist()
                for it, pid in zip(grp, preds):
                    pd = id_to_d.get(pid, -1)
                    if pd == it["s_next"] + 1:
                        c1 += 1
                    elif pd == it["s_next"]:
                        c0 += 1
                    else:
                        other += 1
            n_v = max(1, len(valid_items))
            expected_c = 1 if s_j > dj else 0
            eq2_match_tot += (c1 if expected_c == 1 else c0)
            eq2_n_tot += len(valid_items)
            by_d[str(dj)] = {
                "expected_eq2_c": expected_c,
                "pred_c1_pct": round(100.0 * c1 / n_v, 1),
                "pred_c0_pct": round(100.0 * c0 / n_v, 1),
                "other_pct": round(100.0 * other / n_v, 1),
            }
        out[f"s_{s_j}"] = {
            "n_valid": len(valid_items),
            "n_total": len(items),
            "eq2_exact_agreement_all10_pct": round(100.0 * eq2_match_tot / max(1, eq2_n_tot), 2),
            "by_forced_dj": by_d,
        }
    return out


# ---------------------------------------------------------------------------
# 3. True Binary Carry-Label Shuffled DAS Control
# ---------------------------------------------------------------------------
def eval_true_binary_shuffled_das(
    model,
    tok,
    digit_ids: List[int],
    layer_idx: int,
    rank: int,
    device: torch.device,
    seed: int = 20261225,
) -> Dict[str, object]:
    """Train r=8 DAS on identical 160 6d pairs where target is randomly chosen 50/50 from
    {d_clean, d_target} independently of donor carry (TRUE binary carry-label shuffle,
    never optimizing toward arbitrary 10-way digits!), then evaluate on held-out 9d OOD."""
    tr6 = build_xop_pairs_horizon(6, 160, seed + 1, same_carry=False)
    va9 = build_xop_pairs_horizon(9, 120, seed + 2, same_carry=False)
    tr6_pack = _prepare_xop_batches_all_layers(model, tok, digit_ids, tr6, device, keep_unfiltered=False)
    va9_pack = _prepare_xop_batches_all_layers(model, tok, digit_ids, va9, device, keep_unfiltered=False)

    rng = random.Random(seed + 7777)
    bin_shuf_batches = []
    for b in tr6_pack["valid_batches"]:
        b2 = dict(b)
        n = b["tt"].shape[0]
        # Exact 50/50 balanced random mask choosing tc vs tt independently of donor carry
        mask_list = [i % 2 for i in range(n)]
        rng.shuffle(mask_list)
        m = torch.tensor(mask_list, dtype=torch.bool, device=device)
        b2["tt"] = torch.where(m, b["tt"], b["tc"])
        bin_shuf_batches.append(b2)

    Q_bin_shuf = _train_das_subspace(model, bin_shuf_batches, layer_idx, rank, device, steps=65, lr=0.08, seed=seed)
    ev9 = _eval_xop_subspace_horizon(model, va9_pack["valid_batches"], layer_idx, Q_bin_shuf, device)
    a = ev9["all"]
    garb = round(max(0.0, 100.0 - a["flip_pct"] - a["copy_pct"] - a["clean_pct"]), 2)
    return {
        "layer_1based": layer_idx + 1,
        "rank": rank,
        "n_val_9d": va9_pack["n_valid"],
        "flip_pct": a["flip_pct"],
        "copy_pct": a["copy_pct"],
        "clean_pct": a["clean_pct"],
        "garbage_pct": garb,
    }


# ---------------------------------------------------------------------------
# 4. Calibrated Out-of-Sample-mu English PPL (10 Random 8D + Top/Bottom-8 PCA) & Math Ablation
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_calibrated_english_ppl_ablation(
    model,
    bin_path: Path,
    Q_das: torch.Tensor,
    layer_idx: int,
    device: torch.device,
    seed: int,
    n_calib: int = 64,
    n_eval: int = 512,
    n_rand_draws: int = 10,
) -> Dict[str, object]:
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    total_seqs = (len(arr) - 1) // SEQ_LEN
    # Strided disjoint calibration and eval sets covering the ENTIRE 2.5M-token validation shard!
    calib_idxs = np.linspace(0, total_seqs - 1, n_calib, dtype=int)
    calib_set = set(calib_idxs.tolist())
    rem = [i for i in range(total_seqs) if i not in calib_set]
    eval_idxs = [rem[int(k)] for k in np.linspace(0, len(rem) - 1, min(n_eval, len(rem)), dtype=int)]

    # 1. Estimate disjoint English mean mu and covariance/PCA at layer_idx on calib_idxs
    D = model.spec.d_model
    sum_h = torch.zeros(D, dtype=torch.float64, device=device)
    sum_hh = torch.zeros(D, D, dtype=torch.float64, device=device)
    n_tok = 0
    bs = 16
    for i in range(0, len(calib_idxs), bs):
        idxs = calib_idxs[i : i + bs]
        xb = torch.from_numpy(np.stack([arr[k * SEQ_LEN : (k + 1) * SEQ_LEN].astype(np.int64) for k in idxs])).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            _, _, hlist = model(xb, digit_k_shift=0, use_doc_mask=True, return_hiddens=True)
        h = hlist[layer_idx].double().reshape(-1, D)
        sum_h += h.sum(dim=0)
        sum_hh += h.T @ h
        n_tok += h.shape[0]
    mu_64 = sum_h / n_tok
    cov = (sum_hh / n_tok) - torch.outer(mu_64, mu_64)
    eigvals, eigvecs = torch.linalg.eigh(cov)  # ascending eigenvalues
    Q_bot8 = eigvecs[:, :8].float()
    Q_top8 = eigvecs[:, -8:].float()
    mu = mu_64.float().unsqueeze(0)

    # Preload eval batches in CPU RAM (~2 MB)
    eval_x = np.stack([arr[k * SEQ_LEN : (k + 1) * SEQ_LEN].astype(np.int64) for k in eval_idxs])
    eval_y = np.stack([arr[k * SEQ_LEN + 1 : (k + 1) * SEQ_LEN + 1].astype(np.int64) for k in eval_idxs])

    def _ppl(Q: Optional[torch.Tensor]) -> float:
        tot_nll = 0.0
        tot_t = 0
        for i in range(0, len(eval_idxs), bs):
            xb = torch.from_numpy(eval_x[i : i + bs]).to(device)
            yb = torch.from_numpy(eval_y[i : i + bs]).to(device)
            if Q is None:
                pfn, pli = None, None
            else:
                pli = layer_idx

                def _pfn(x, qm=Q, m=mu):
                    xf = x.float()
                    return (xf - ((xf - m) @ qm) @ qm.T).to(x.dtype)

                pfn = _pfn
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                _, loss = model(xb, yb, digit_k_shift=0, use_doc_mask=True, patch_layer_idx=pli, patch_fn=pfn)
            c = xb.shape[0]
            tot_nll += float(loss.item()) * (c * SEQ_LEN)
            tot_t += c * SEQ_LEN
        return math.exp(min(20.0, tot_nll / max(1, tot_t)))

    p_clean = _ppl(None)
    p_das = _ppl(Q_das)
    p_top8 = _ppl(Q_top8)
    p_bot8 = _ppl(Q_bot8)

    g = torch.Generator(device=device)
    g.manual_seed(seed + 5555)
    rand_ppls = []
    for _ in range(n_rand_draws):
        Qr, _ = torch.linalg.qr(torch.randn(D, 8, device=device, generator=g))
        rand_ppls.append(_ppl(Qr))

    def _dpct(p: float) -> float:
        return round(100.0 * (p - p_clean) / p_clean, 3)

    rand_deltas = [_dpct(p) for p in rand_ppls]
    # English variance fraction captured by Q_das vs Top-8 vs Bottom-8 vs Random expectation (8/512)
    tot_var = float(torch.trace(cov).item())
    das_var_frac = float(torch.trace(Q_das.double().T @ cov @ Q_das.double()).item()) / max(1e-12, tot_var)
    top8_var_frac = float(eigvals[-8:].sum().item()) / max(1e-12, tot_var)
    bot8_var_frac = float(eigvals[:8].sum().item()) / max(1e-12, tot_var)

    return {
        "n_calib_seqs": len(calib_idxs),
        "n_eval_seqs": len(eval_idxs),
        "n_eval_tokens": len(eval_idxs) * SEQ_LEN,
        "clean_fw_ppl": round(p_clean, 4),
        "das_r8_fw_ppl": round(p_das, 4),
        "das_r8_delta_pct": _dpct(p_das),
        "rand_r8_n_draws": n_rand_draws,
        "rand_r8_delta_mean_pct": round(float(np.mean(rand_deltas)), 3),
        "rand_r8_delta_sd_pct": round(float(np.std(rand_deltas, ddof=1)), 3),
        "rand_r8_delta_min_pct": round(float(np.min(rand_deltas)), 3),
        "rand_r8_delta_max_pct": round(float(np.max(rand_deltas)), 3),
        "top8_pca_fw_ppl": round(p_top8, 4),
        "top8_pca_delta_pct": _dpct(p_top8),
        "bot8_pca_fw_ppl": round(p_bot8, 4),
        "bot8_pca_delta_pct": _dpct(p_bot8),
        "english_var_frac_das_r8_pct": round(100.0 * das_var_frac, 3),
        "english_var_frac_top8_pct": round(100.0 * top8_var_frac, 3),
        "english_var_frac_bot8_pct": round(100.0 * bot8_var_frac, 3),
        "english_var_frac_rand_expected_pct": round(100.0 * 8.0 / D, 3),
    }


@torch.no_grad()
def eval_oos_mu_math_ablation(
    model,
    tok,
    digit_ids: List[int],
    Q_das: torch.Tensor,
    Q_rnd: torch.Tensor,
    layer_idx: int,
    nd: int,
    device: torch.device,
    calib_seed: int,
    eval_seed: int,
    n_pairs: int = 160,
) -> Dict[str, object]:
    """Disjoint out-of-sample-mu arithmetic necessity ablation."""
    cal_pairs = build_xop_pairs_horizon(nd, 120, seed=calib_seed, same_carry=False)
    ev_pairs = build_xop_pairs_horizon(nd, n_pairs, seed=eval_seed, same_carry=False)
    cal_pack = _prepare_xop_batches_all_layers(model, tok, digit_ids, cal_pairs, device, keep_unfiltered=False)
    ev_pack = _prepare_xop_batches_all_layers(model, tok, digit_ids, ev_pairs, device, keep_unfiltered=False)
    all_h_cal = torch.cat([b["hr_all"][layer_idx] for b in cal_pack["valid_batches"]], dim=0)
    mu_oos = all_h_cal.mean(dim=0, keepdim=True)
    id_to_d = {tid: d for d, tid in enumerate(digit_ids)}

    def _run(Q: torch.Tensor):
        c0_n = c0_ok = c0_fl = c1_n = c1_ok = c1_fl = 0
        for b in ev_pack["valid_batches"]:
            xr, pos, tc, tt = b["xr"], b["pos"], b["tc"], b["tt"]
            hr = b["hr_all"][layer_idx]
            hp = hr - ((hr - mu_oos) @ Q) @ Q.T

            def _pfn(x, h_new=hp, p=pos):
                x2 = x.clone()
                x2[:, p, :] = h_new.to(x.dtype)
                return x2

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                lg, _ = model(xr, digit_k_shift=0, use_doc_mask=True, patch_layer_idx=layer_idx, patch_fn=_pfn)
            pr = lg[:, pos, :].argmax(dim=-1)
            ok = (pr == tc).cpu().tolist()
            fl = (pr == tt).cpu().tolist()
            for dc_id, dt_id, o, f in zip(tc.cpu().tolist(), tt.cpu().tolist(), ok, fl):
                is_c1 = ((id_to_d[dc_id] - 1) % 10 == id_to_d[dt_id])
                if is_c1:
                    c1_n += 1; c1_ok += int(o); c1_fl += int(f)
                else:
                    c0_n += 1; c0_ok += int(o); c0_fl += int(f)
        tot = max(1, c0_n + c1_n)
        errs = tot - c0_ok - c1_ok
        flips = c0_fl + c1_fl
        return {
            "n_total": c0_n + c1_n,
            "error_pct": round(100.0 * errs / tot, 2),
            "c0_err_pct": round(100.0 * (c0_n - c0_ok) / max(1, c0_n), 2),
            "c1_err_pct": round(100.0 * (c1_n - c1_ok) / max(1, c1_n), 2),
            "flip_purity_of_errors_pct": round(100.0 * flips / max(1, errs), 2) if errs > 0 else 100.0,
            "n_errors": errs,
            "n_exact_opp_flips": flips,
        }

    return {
        "n_calib": cal_pack["n_valid"],
        "n_eval": ev_pack["n_valid"],
        "das": _run(Q_das),
        "rand": _run(Q_rnd),
    }


# ---------------------------------------------------------------------------
# 5. Geometric Alignment / Subspace-Illusion Diagnostic (Makelov et al., 2024)
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_geometric_alignment(
    model,
    tok,
    digit_ids: List[int],
    Q_das_r1: torch.Tensor,
    Q_das_r8: torch.Tensor,
    layer_idx: int,
    device: torch.device,
    seed: int = 909,
) -> Dict[str, object]:
    """Compare Q_das (r=1, r=8) against the natural Layer-4 difference-in-means carry direction
    and L2 Ridge carry probe, checking principal-angle alignment, variance capture, and 1D mean-diff patching."""
    pairs = build_xop_pairs_horizon(9, 200, seed=seed, same_carry=False)
    pack = _prepare_xop_batches_all_layers(model, tok, digit_ids, pairs, device, keep_unfiltered=False)
    id_to_d = {tid: d for d, tid in enumerate(digit_ids)}
    hs, cs = [], []
    for b in pack["valid_batches"]:
        h = b["hr_all"][layer_idx]
        for i, (dc_id, dt_id) in enumerate(zip(b["tc"].cpu().tolist(), b["tt"].cpu().tolist())):
            is_c1 = 1 if ((id_to_d[dc_id] - 1) % 10 == id_to_d[dt_id]) else 0
            hs.append(h[i])
            cs.append(is_c1)
    H = torch.stack(hs, dim=0)  # (N, D)
    y = torch.tensor(cs, dtype=torch.float32, device=device)
    h0 = H[y == 0]
    h1 = H[y == 1]
    v_diff = h1.mean(dim=0) - h0.mean(dim=0)
    v_diff_u = v_diff / v_diff.norm()

    # Closed-form Ridge probe w = (X^T X + lam I)^-1 X^T y_centered
    Xc = H - H.mean(dim=0, keepdim=True)
    yc = (y - 0.5) * 2.0
    D = H.shape[1]
    w_ridge = torch.linalg.solve(Xc.T @ Xc + 10.0 * torch.eye(D, device=device), Xc.T @ yc)
    w_ridge_u = w_ridge / w_ridge.norm()

    # Cosine of minimum principal angle between subspace Q and unit vector u is ||Q^T u||_2
    cos_r1_diff = float((Q_das_r1.T @ v_diff_u).norm().item())
    cos_r8_diff = float((Q_das_r8.T @ v_diff_u).norm().item())
    cos_r1_ridge = float((Q_das_r1.T @ w_ridge_u).norm().item())
    cos_r8_ridge = float((Q_das_r8.T @ w_ridge_u).norm().item())
    cos_diff_ridge = float(abs((v_diff_u @ w_ridge_u).item()))

    # Fraction of total math L4 activation variance inside Q_das_r1, Q_das_r8, and v_diff_u
    tot_var = float(Xc.pow(2).sum().item())
    var_r1 = float((Xc @ Q_das_r1).pow(2).sum().item()) / max(1e-12, tot_var)
    var_r8 = float((Xc @ Q_das_r8).pow(2).sum().item()) / max(1e-12, tot_var)
    var_diff = float((Xc @ v_diff_u.unsqueeze(1)).pow(2).sum().item()) / max(1e-12, tot_var)

    # Carry Cohen's d along Q_das_r1 vs v_diff_u
    p0_r1 = (h0 @ Q_das_r1).squeeze(-1)
    p1_r1 = (h1 @ Q_das_r1).squeeze(-1)
    d_r1 = float(abs(p1_r1.mean() - p0_r1.mean()) / math.sqrt(0.5 * (float(p0_r1.var()) + float(p1_r1.var())) + 1e-12))

    p0_df = h0 @ v_diff_u
    p1_df = h1 @ v_diff_u
    d_diff = float(abs(p1_df.mean() - p0_df.mean()) / math.sqrt(0.5 * (float(p0_df.var()) + float(p1_df.var())) + 1e-12))

    # Direct causal interchange intervention using natural 1D mean-diff direction v_diff_u and Ridge probe w_ridge_u on held-out 9d!
    va9 = build_xop_pairs_horizon(9, 120, seed=seed + 100, same_carry=False)
    va9_pack = _prepare_xop_batches_all_layers(model, tok, digit_ids, va9, device, keep_unfiltered=False)
    ev_diff = _eval_xop_subspace_horizon(model, va9_pack["valid_batches"], layer_idx, v_diff_u.unsqueeze(1), device)["all"]
    ev_ridge = _eval_xop_subspace_horizon(model, va9_pack["valid_batches"], layer_idx, w_ridge_u.unsqueeze(1), device)["all"]

    return {
        "n_valid_geom": int(H.shape[0]),
        "cos_Q_r1_vs_mean_diff": round(cos_r1_diff, 4),
        "cos_Q_r8_vs_mean_diff": round(cos_r8_diff, 4),
        "cos_Q_r1_vs_ridge": round(cos_r1_ridge, 4),
        "cos_Q_r8_vs_ridge": round(cos_r8_ridge, 4),
        "cos_mean_diff_vs_ridge": round(cos_diff_ridge, 4),
        "rand_expected_cos_r1": round(math.sqrt(1.0 / D), 4),
        "rand_expected_cos_r8": round(math.sqrt(8.0 / D), 4),
        "math_var_frac_Q_r1_pct": round(100.0 * var_r1, 3),
        "math_var_frac_Q_r8_pct": round(100.0 * var_r8, 3),
        "math_var_frac_mean_diff_pct": round(100.0 * var_diff, 3),
        "cohen_d_carry_on_Q_r1": round(d_r1, 3),
        "cohen_d_carry_on_mean_diff": round(d_diff, 3),
        "natural_1d_mean_diff_patch_9d": ev_diff,
        "natural_1d_ridge_patch_9d": ev_ridge,
    }


# ---------------------------------------------------------------------------
# 6. Exact Data Disjointness Audit & Raw 1K JSON Forensic Aggregates
# ---------------------------------------------------------------------------
def audit_proc_fc_disjointness_and_1k_aggregates() -> Dict[str, object]:
    # 6a. Check fallback 5555+5555 bucket for d in 4..7
    fallback_buckets = {}
    for d in (4, 5, 6, 7):
        v = int("5" * d)
        b = canonical_bucket("add", v, v)
        fallback_buckets[f"{d}d"] = {"bucket": b, "in_test": in_split(b, "test"), "in_train": in_split(b, "train")}

    # 6b. Check bucket distribution of 6d DAS train/val and 6d cascade pairs
    tr6 = build_xop_pairs_horizon(6, 160, 20261224 + 1, same_carry=False)
    va6 = build_xop_pairs_horizon(6, 120, 20261224 + 2, same_carry=False)
    cas6 = build_multicascade_pairs(6, 2, 100, 20261224 + 500)

    def _bucket_stats(pairs, key_p="prompt_rec"):
        in_tr = in_va = in_te = 0
        for p in pairs:
            # Parse "Add: revA + revB = "
            body = p[key_p].split("Add: ")[1].split(" = ")[0]
            ra, rb = body.split(" + ")
            a, b = int(ra[::-1]), int(rb[::-1])
            bk = canonical_bucket("add", a, b)
            in_tr += int(in_split(bk, "train"))
            in_va += int(in_split(bk, "val"))
            in_te += int(in_split(bk, "test"))
        return {"n": len(pairs), "in_train_bucket": in_tr, "in_val_bucket": in_va, "in_test_bucket": in_te}

    # Exact space of unordered 6d add pairs: N_6 = 900,000 * 900,001 / 2 = 4.05e11.
    # In 4.8M Proc-FC examples, ~25% are 6d (~1.2M), of which ~57% are addition (~684k);
    # expected exact overlap of 120 random 6d pairs with 684k draws is ~120 * 684k / (0.9 * 4.05e11) = 0.00023!
    expected_6d_overlap_120 = 120.0 * 684_000.0 / (0.9 * 405_000_450_000.0)

    # 6c. Exact raw 1K JSON aggregates for DAS+ClnKV, Full-Res per-seed, same-carry col0_flip vs unchanged, m=0 specificity
    camp_eval = THIS_DIR / "results" / "campaign" / "eval"
    d4h_cln_den = d4h_cln_num = 0
    fr_cln_den = fr_cln_num = 0
    m0_given_col0_num = m0_given_col0_den = 0
    full_res_9d_m2 = {}
    same_carry_9d_m1_m4 = {}

    for rid in ("30m_D4H_s4201", "30m_D4H_s4208", "30m_D4H_s4209", "30m_FullRoPE_s4201", "30m_FullRoPE_s4208", "30m_FullRoPE_s4209"):
        data = json.loads((camp_eval / f"{rid}_eval.json").read_text(encoding="utf-8"))
        mc = data["option1k_mechanistic"]["multicascade"]
        is_d4h = "D4H" in rid
        for nd_str, m_dict in mc.items():
            nd = int(nd_str.replace("d", ""))
            for m_str, entry in m_dict.items():
                m = int(m_str.replace("m", ""))
                k = f"{nd_str}_{m_str}"
                if m >= 1:
                    cln = entry["conditions"]["das_forced_clean_digit"]["all"]
                    n = int(cln["n"])
                    hit = int(round(cln["downstream_only_pct"] * n / 100.0))
                    if is_d4h:
                        d4h_cln_den += n
                        d4h_cln_num += hit
                    elif nd <= 9:
                        fr_cln_den += n
                        fr_cln_num += hit
                if is_d4h and k == "9d_m0":
                    c_ar = entry["conditions"]["das_ar"]["all"]
                    n = int(c_ar["n"])
                    c0 = int(round(c_ar["col0_flip_pct"] * n / 100.0))
                    ok = int(round(c_ar["downstream_given_col0_pct"] * c0 / 100.0))
                    m0_given_col0_den += c0
                    m0_given_col0_num += ok
                if is_d4h and k == "9d_m2":
                    full_res_9d_m2[rid] = entry["conditions"]["full_residual_ar"]["all"]["full_cascade_exact_pct"]
                if is_d4h and nd == 9 and m >= 1:
                    sc = entry["conditions"]["same_carry_das"]["all"]
                    same_carry_9d_m1_m4.setdefault(k, {})[rid] = {
                        "unchanged_clean_pct": sc["unchanged_clean_pct"],
                        "total_corrupt_pct": round(100.0 - sc["unchanged_clean_pct"], 2),
                        "spurious_col0_flip_pct": sc["col0_flip_pct"],
                        "spurious_full_cascade_pct": sc["full_cascade_exact_pct"],
                    }

    return {
        "proc_fc_fallback_5555_buckets": fallback_buckets,
        "das_6d_train_buckets": _bucket_stats(tr6),
        "das_6d_val_buckets": _bucket_stats(va6),
        "cascade_6d_m2_buckets": _bucket_stats(cas6),
        "expected_random_6d_exact_overlap_in_120": round(expected_6d_overlap_120, 6),
        "das_clnkv_aggregates": {
            "d4h_all_multistep_num": d4h_cln_num,
            "d4h_all_multistep_den": d4h_cln_den,
            "fullrope_6d_9d_multistep_num": fr_cln_num,
            "fullrope_6d_9d_multistep_den": fr_cln_den,
        },
        "m0_specificity_given_col0": {
            "num": m0_given_col0_num,
            "den": m0_given_col0_den,
        },
        "full_res_9d_m2_per_seed": full_res_9d_m2,
        "same_carry_9d_m1_m4_detail": same_carry_9d_m1_m4,
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v3_extended] Running on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    camp = THIS_DIR / "results" / "campaign"
    tok = load_tokenizer(camp / "data_full" / "tokenizer.json")
    en_val = camp / "data_full" / "en_val.bin"

    out: Dict[str, object] = {
        "device": str(device),
        "disjointness_and_1k_aggregates": audit_proc_fc_disjointness_and_1k_aggregates(),
        "per_seed": {},
    }

    for rid in ("30m_D4H_s4201", "30m_D4H_s4208", "30m_D4H_s4209"):
        ts = time.time()
        ckpt = torch.load(camp / "checkpoints" / f"{rid}_final.pt", map_location="cpu", weights_only=False)
        q_bases = torch.load(camp / "das_bases" / f"{rid}_das_bases.pt", map_location="cpu", weights_only=False)
        run_spec = OPTION1K_BY_ID[rid]
        digit_ids = [int(t) for t in ckpt["digit_token_ids"]]
        model = Pareto1KLoomNanoModel(SCALE_30M, run_spec, eos_id=ckpt["eos_id"], digit_token_ids=digit_ids).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        layer_idx = 3  # L4
        Q_r8 = q_bases["L4_r8"].to(device)
        Q_r1 = q_bases["L4_r1"].to(device)
        g = torch.Generator(device=device)
        g.manual_seed(20261230 + run_spec.init_seed)
        Q_rnd_r8, _ = torch.linalg.qr(torch.randn(SCALE_30M.d_model, 8, device=device, generator=g))
        Q_rnd_r1, _ = torch.linalg.qr(torch.randn(SCALE_30M.d_model, 1, device=device, generator=g))

        # 1. Propagated-carry (a_{j-1} + b_{j-1} = 9) zero-shot test of FROZEN 6d Q_das!
        prop_res = {}
        for nd, depth in ((9, 1), (9, 2), (12, 1), (12, 2)):
            p_opp = build_propagated_xop_pairs(nd, 120, seed=4000 + nd * 10 + depth, prop_depth=depth, same_carry=False)
            p_same = build_propagated_xop_pairs(nd, 120, seed=5000 + nd * 10 + depth, prop_depth=depth, same_carry=True)
            pk_opp = _prepare_xop_batches_all_layers(model, tok, digit_ids, p_opp, device, keep_unfiltered=False)
            pk_same = _prepare_xop_batches_all_layers(model, tok, digit_ids, p_same, device, keep_unfiltered=False)
            prop_res[f"{nd}d_prop{depth}"] = {
                "n_valid_opp": pk_opp["n_valid"],
                "n_valid_same": pk_same["n_valid"],
                "frozen_r8_opp": _eval_xop_subspace_horizon(model, pk_opp["valid_batches"], layer_idx, Q_r8, device)["all"],
                "frozen_r1_opp": _eval_xop_subspace_horizon(model, pk_opp["valid_batches"], layer_idx, Q_r1, device)["all"],
                "frozen_r8_same_ctrl": _eval_xop_subspace_horizon(model, pk_same["valid_batches"], layer_idx, Q_r8, device)["all"],
                "rand_r8_ctrl": _eval_xop_subspace_horizon(model, pk_opp["valid_batches"], layer_idx, Q_rnd_r8, device)["all"],
            }

        # 2. Direct Eq. (2) Comparator Grid
        eq2_grid = eval_eq2_comparator_grid(model, tok, digit_ids, device, nd=9, n_per_sum=30, seed=6000 + run_spec.init_seed)

        # 3. True Binary Carry-Label Shuffled DAS Control
        bin_shuf = eval_true_binary_shuffled_das(model, tok, digit_ids, layer_idx, 8, device, seed=20261225 + run_spec.init_seed)

        # 4. Calibrated Out-of-Sample-mu English PPL & Math Ablation
        en_ppl_cal = eval_calibrated_english_ppl_ablation(model, en_val, Q_r8, layer_idx, device, seed=run_spec.init_seed)
        math_oos = {
            f"{nd}d_r8": eval_oos_mu_math_ablation(model, tok, digit_ids, Q_r8, Q_rnd_r8, layer_idx, nd, device, calib_seed=9100 + nd, eval_seed=9200 + nd)
            for nd in (6, 9, 12)
        }
        math_oos["9d_r1"] = eval_oos_mu_math_ablation(model, tok, digit_ids, Q_r1, Q_rnd_r1, layer_idx, 9, device, calib_seed=9109, eval_seed=9209)

        # 5. Geometric Alignment / Subspace-Illusion Check
        geom = eval_geometric_alignment(model, tok, digit_ids, Q_r1, Q_r8, layer_idx, device, seed=9500 + run_spec.init_seed)

        out["per_seed"][rid] = {
            "propagated_carry_transfer": prop_res,
            "eq2_comparator_grid": eq2_grid,
            "true_binary_shuffled_das_r8": bin_shuf,
            "calibrated_english_ppl_ablation": en_ppl_cal,
            "oos_mu_math_ablation": math_oos,
            "geometric_alignment": geom,
        }
        print(
            f"  [{rid}] {time.time()-ts:.1f}s | prop9d_d1 r8={prop_res['9d_prop1']['frozen_r8_opp']['flip_pct']}% "
            f"(r1={prop_res['9d_prop1']['frozen_r1_opp']['flip_pct']}%, same_clean={prop_res['9d_prop1']['frozen_r8_same_ctrl']['clean_pct']}%) | "
            f"prop9d_d2 r8={prop_res['9d_prop2']['frozen_r8_opp']['flip_pct']}% | "
            f"eq2 s9={eq2_grid['s_9']['eq2_exact_agreement_all10_pct']}% s8={eq2_grid['s_8']['eq2_exact_agreement_all10_pct']}% s5={eq2_grid['s_5']['eq2_exact_agreement_all10_pct']}% | "
            f"binShuf flip={bin_shuf['flip_pct']}% garb={bin_shuf['garbage_pct']}% | "
            f"FW clean={en_ppl_cal['clean_fw_ppl']} das={en_ppl_cal['das_r8_delta_pct']:+.2f}% rand={en_ppl_cal['rand_r8_delta_mean_pct']:+.2f}+/-{en_ppl_cal['rand_r8_delta_sd_pct']:.2f}% top8={en_ppl_cal['top8_pca_delta_pct']:+.2f}% | "
            f"cos(Q8,diff)={geom['cos_Q_r8_vs_mean_diff']} meanDiffPatch={geom['natural_1d_mean_diff_patch_9d']['flip_pct']}%",
            flush=True,
        )

    out["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = THIS_DIR / "pareto1k_v3_extended_controls.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[v3_extended] Saved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
