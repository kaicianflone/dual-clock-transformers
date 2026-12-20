"""Option 1J Mechanistic Suite:
  - Priority 1: Exact TF/AR Reconciliation (`tf_with_stop == ar_exact` to 0.00pp!) + Termination Failure Taxonomy
                (wrong_digit vs extra_trailing_digit vs early_stop, stratified by no_final_carry vs has_final_carry!).
  - Priority 3 & 4: Cross-Operand Counterfactual Carry Transplantation (rules out answer copying via s_don != d_target!)
                    + Learned Low-Rank Orthogonal Subspace Sweep (DAS, r in {1, 2, 4, 8, 16}) trained on 6d ID
                    and evaluated zero-shot on held-out 6d ID & 9d OOD cross-operand pairs!
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_V1 = Path(__file__).resolve().parents[1]
for _sub in ("ood_length_gen", "arith_scaling_30m"):
    _p = str(_V1 / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ood_data import rev_digits, unrev_digits
from pareto1j_config import DAS_RANKS, ROUTE_TAG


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


@torch.no_grad()
def reconcile_tf_and_ar(
    model,
    tok,
    items: List[Dict],
    device: torch.device,
    routed: bool = False,
    batch_size: int = 128,
) -> Dict[str, object]:
    """Priority 1: Reconcile Teacher-Forced vs Free-Running AR to 0.00pp and classify EVERY failure!

    A token `tid` counts as a valid stop token iff `tid == eos_id` OR decoding `[tid]` begins with whitespace/newline
    (matching `_greedy_gen_cached` which splits on `\\n` and whitespace).
    Mathematically: if greedy AR and TF use identical inputs and stop rule, `tf_with_stop_exact_acc == ar_exact_acc`!
    """
    model.eval()
    eos_id = model.eos_id
    tag = ROUTE_TAG if routed else ""

    # Precompute boolean LUT of valid stop tokens (eos_id or any token whose decoded text starts with whitespace/newline)
    stop_lut = [False] * model.vocab_size
    stop_lut[eos_id] = True
    for tid in range(model.vocab_size):
        txt = tok.decode([tid], skip_special_tokens=False)
        if txt and (txt[0] in ("\n", "\r", " ", "\t")):
            stop_lut[tid] = True
    # Note: in single-digit BPE, digits 0-9 are strictly non-whitespace!
    nl_ids = tok.encode("\n").ids
    nl_tid = nl_ids[0] if nl_ids else eos_id

    prompts = [f"{it['prompt_lsd']}{tag}" for it in items]
    enc_p = [tok.encode(p).ids for p in prompts]
    enc_a = [tok.encode(it["answer_lsd"]).ids for it in items]

    # 1. Free-running greedy AR via generate_cached (matching Option 1I exactly)
    max_ans = max(len(a) for a in enc_a) + 4
    by_plen: Dict[int, List[int]] = {}
    for i, pids in enumerate(enc_p):
        by_plen.setdefault(len(pids), []).append(i)
    ar_preds_lsd = [""] * len(items)
    ar_first_stop_len = [0] * len(items)
    for _pl, idxs in by_plen.items():
        for s in range(0, len(idxs), batch_size):
            bi = idxs[s : s + batch_size]
            cur = torch.tensor([enc_p[i] for i in bi], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad():
                gen_t, _ = model.generate_cached(cur, max_new_tokens=max_ans, digit_k_shift=0)
            gen_np = gen_t.cpu().tolist()
            for r, orig in enumerate(bi):
                toks = []
                for tid in gen_np[r]:
                    if stop_lut[tid]:
                        break
                    toks.append(tid)
                txt = tok.decode(toks, skip_special_tokens=True).split("\n")[0].strip()
                ar_preds_lsd[orig] = txt.split()[0] if txt.split() else ""
                ar_first_stop_len[orig] = len(toks)

    # 2. Teacher-forced full sequence `p_ids + a_ids + [nl_tid]` (checking BOTH digits AND stop token!)
    seqs = [enc_p[i] + enc_a[i] + [nl_tid] for i in range(len(items))]
    by_slen: Dict[int, List[int]] = {}
    for i, sq in enumerate(seqs):
        by_slen.setdefault(len(sq), []).append(i)

    tf_dig_ok = 0
    tf_stop_ok = 0
    ar_ok = 0
    ar_vs_tf_mismatch = 0

    tax = {
        "exact_correct": 0,
        "wrong_digit": 0,
        "extra_trailing_digit": 0,
        "early_stop": 0,
        "other_non_digit": 0,
    }
    by_carry = {
        "no_final_carry": {"n": 0, "ar_exact": 0, "tf_digits_exact": 0, "tf_with_stop_exact": 0, "extra_trailing_digit": 0, "wrong_digit": 0, "early_stop": 0},
        "has_final_carry": {"n": 0, "ar_exact": 0, "tf_digits_exact": 0, "tf_with_stop_exact": 0, "extra_trailing_digit": 0, "wrong_digit": 0, "early_stop": 0},
    }
    fail_samples: List[Dict[str, object]] = []

    for _sl, idxs in by_slen.items():
        for s in range(0, len(idxs), batch_size):
            bi = idxs[s : s + batch_size]
            x = torch.tensor([seqs[i] for i in bi], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad():
                logits, _ = model(x, digit_k_shift=0, use_doc_mask=True)
            preds = logits.argmax(dim=-1).cpu().tolist()
            for r, orig in enumerate(bi):
                pl = len(enc_p[orig])
                tgt = enc_a[orig]
                L_ans = len(tgt)
                # Teacher-forced digit predictions at positions pl-1 .. pl+L_ans-2
                dig_match = all(preds[r][pl - 1 + j] == tgt[j] for j in range(L_ans))
                # Teacher-forced termination prediction at position pl + L_ans - 1 (right after final digit!)
                stop_pred_tid = preds[r][pl + L_ans - 1]
                stop_match = bool(stop_lut[stop_pred_tid])

                tf_d = int(dig_match)
                tf_s = int(dig_match and stop_match)
                ar_e = int(unrev_digits(ar_preds_lsd[orig]) == str(items[orig]["answer"]))

                tf_dig_ok += tf_d
                tf_stop_ok += tf_s
                ar_ok += ar_e
                if tf_s != ar_e:
                    ar_vs_tf_mismatch += 1

                ck = "has_final_carry" if int(items[orig].get("has_final_carry", len(str(items[orig]["answer"])) > int(items[orig].get("digits", 0)))) else "no_final_carry"
                bc = by_carry[ck]
                bc["n"] += 1
                bc["ar_exact"] += ar_e
                bc["tf_digits_exact"] += tf_d
                bc["tf_with_stop_exact"] += tf_s

                if ar_e:
                    tax["exact_correct"] += 1
                elif dig_match and (not stop_match):
                    tax["extra_trailing_digit"] += 1
                    bc["extra_trailing_digit"] += 1
                    if len(fail_samples) < 8:
                        fail_samples.append({
                            "type": "extra_trailing_digit", "carry_group": ck,
                            "true_lsd": items[orig]["answer_lsd"], "ar_pred_lsd": ar_preds_lsd[orig],
                            "tf_stop_tok": tok.decode([stop_pred_tid], skip_special_tokens=False),
                        })
                else:
                    # Check if first wrong TF token was a stop token (early truncation) vs wrong digit
                    first_bad = next((j for j in range(L_ans) if preds[r][pl - 1 + j] != tgt[j]), None)
                    if first_bad is not None and stop_lut[preds[r][pl - 1 + first_bad]]:
                        tax["early_stop"] += 1
                        bc["early_stop"] += 1
                    else:
                        tax["wrong_digit"] += 1
                        bc["wrong_digit"] += 1
                    if len(fail_samples) < 8:
                        fail_samples.append({
                            "type": "early_stop" if (first_bad is not None and stop_lut[preds[r][pl - 1 + first_bad]]) else "wrong_digit",
                            "carry_group": ck, "first_bad_pos": first_bad,
                            "true_lsd": items[orig]["answer_lsd"], "ar_pred_lsd": ar_preds_lsd[orig],
                        })

    n = max(1, len(items))
    for ck, bc in by_carry.items():
        nn = max(1, bc["n"])
        bc["ar_exact_pct"] = round(100.0 * bc["ar_exact"] / nn, 2)
        bc["tf_digits_exact_pct"] = round(100.0 * bc["tf_digits_exact"] / nn, 2)
        bc["tf_with_stop_exact_pct"] = round(100.0 * bc["tf_with_stop_exact"] / nn, 2)
        bc["extra_trailing_pct"] = round(100.0 * bc["extra_trailing_digit"] / nn, 2)

    ar_pct = round(100.0 * ar_ok / n, 4)
    tf_dig_pct = round(100.0 * tf_dig_ok / n, 4)
    tf_stop_pct = round(100.0 * tf_stop_ok / n, 4)
    return {
        "n": len(items),
        "ar_exact_acc": ar_pct,
        "tf_digits_only_exact_acc": tf_dig_pct,
        "tf_with_stop_exact_acc": tf_stop_pct,
        "tf_digits_minus_ar_pp": round(tf_dig_pct - ar_pct, 4),
        "tf_with_stop_vs_ar_abs_gap_pp": round(abs(tf_stop_pct - ar_pct), 4),
        "n_item_mismatches_tf_stop_vs_ar": ar_vs_tf_mismatch,
        "failure_taxonomy": tax,
        "by_final_carry": by_carry,
        "fail_samples": fail_samples,
    }


def build_cross_operand_carry_pairs(nd: int, n_pairs: int, seed: int, routed: bool = False) -> List[Dict]:
    """Priority 4: Cross-Operand Counterfactual Carry Transplantation pairs (strictly rules out answer copying!).

    For EVERY pair (Donor, Recipient) at interior LSD position j:
      - Donor and Recipient have COMPLETELY DIFFERENT operand digits at position j: a_don_j != a_rec_j AND b_don_j != b_rec_j!
      - Donor has opposite carry-in from Recipient: c_in_don(j) = 1 - c_in_rec(j) (50% 0->1, 50% 1->0!).
      - Recipient's clean digit d_clean = (a_rec_j + b_rec_j + c_in_rec) % 10.
      - Recipient's transplanted target digit d_target = (a_rec_j + b_rec_j + c_in_don) % 10.
      - Donor's own output digit s_don = (a_don_j + b_don_j + c_in_don) % 10 satisfies:
            s_don != d_clean  AND  s_don != d_target  (100% IMPOSSIBLE to succeed via answer copying!).
    """
    rng = random.Random(seed)
    tag = ROUTE_TAG if routed else ""
    pairs: List[Dict] = []

    def _sample_num_with_carry(j: int, want_c: int, forbid_a: int = -1, forbid_b: int = -1, forbid_s: Sequence[int] = ()):
        for _ in range(128):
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

    tries = 0
    while len(pairs) < n_pairs and tries < n_pairs * 20:
        tries += 1
        j = 2 + (len(pairs) % max(1, nd - 3))
        rec_c = len(pairs) % 2  # balanced 0->1 and 1->0 bidirectional transplantation!
        don_c = 1 - rec_c
        r_res = _sample_num_with_carry(j, rec_c)
        if r_res is None:
            continue
        ar, br, aj_r, bj_r, d_clean = r_res
        d_target = (aj_r + bj_r + don_c) % 10
        d_res = _sample_num_with_carry(j, don_c, forbid_a=aj_r, forbid_b=bj_r, forbid_s=(d_clean, d_target))
        if d_res is None:
            continue
        ad_v, bd_v, aj_d, bj_d, s_don = d_res
        assert aj_d != aj_r and bj_d != bj_r and s_don != d_clean and s_don != d_target
        pairs.append({
            "j": j,
            "rec_c": rec_c,
            "don_c": don_c,
            "prompt_rec": f"Add: {rev_digits(ar)} + {rev_digits(br)} = {tag}",
            "ans_rec": rev_digits(ar + br),
            "prompt_don": f"Add: {rev_digits(ad_v)} + {rev_digits(bd_v)} = {tag}",
            "ans_don": rev_digits(ad_v + bd_v),
            "d_clean": d_clean,
            "d_target": d_target,
            "s_don": s_don,
        })
    return pairs


def _prepare_xop_batches(model, tok, digit_ids: List[int], pairs: List[Dict], layer_idx: int, device: torch.device):
    """Collect valid cross-operand pairs (where unpatched model gets Recipient->d_clean AND Donor->s_don right)
    along with precomputed Donor/Recipient hidden states at `layer_idx`."""
    model.eval()
    rec_seqs, don_seqs, d_clean_t, d_tgt_t, s_don_t = [], [], [], [], []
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

    by_len: Dict[int, List[int]] = {}
    for i, sq in enumerate(rec_seqs):
        by_len.setdefault(len(sq), []).append(i)

    batches = []
    n_valid = 0
    with torch.no_grad():
        for L, idxs in by_len.items():
            xr = torch.tensor([rec_seqs[i] for i in idxs], dtype=torch.long, device=device)
            xd = torch.tensor([don_seqs[i] for i in idxs], dtype=torch.long, device=device)
            tc = torch.tensor([d_clean_t[i] for i in idxs], dtype=torch.long, device=device)
            tt = torch.tensor([d_tgt_t[i] for i in idxs], dtype=torch.long, device=device)
            ts = torch.tensor([s_don_t[i] for i in idxs], dtype=torch.long, device=device)
            pos = L - 1
            ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
            with ctx:
                lgr, _, hr_list = model(xr, digit_k_shift=0, use_doc_mask=True, return_hiddens=True)
                lgd, _, hd_list = model(xd, digit_k_shift=0, use_doc_mask=True, return_hiddens=True)
            keep = (lgr[:, pos, :].argmax(dim=-1) == tc) & (lgd[:, pos, :].argmax(dim=-1) == ts)
            if not keep.any():
                continue
            xr = xr[keep]
            tc, tt, ts = tc[keep], tt[keep], ts[keep]
            hr = hr_list[layer_idx][keep, pos, :].float()
            hd = hd_list[layer_idx][keep, pos, :].float()
            batches.append({"xr": xr, "pos": pos, "tc": tc, "tt": tt, "ts": ts, "hr": hr, "hd": hd})
            n_valid += int(xr.shape[0])
    return batches, n_valid


def _eval_subspace_on_batches(model, batches, layer_idx: int, Q: torch.Tensor | None, device: torch.device) -> Dict[str, float]:
    """Evaluate cross-operand carry transplantation for orthogonal subspace Q (D, r) — or Full Residual if Q is None."""
    model.eval()
    n_tot = 0
    n_flip_target = 0
    n_copy_donor = 0
    n_stay_clean = 0
    with torch.no_grad():
        for b in batches:
            xr, pos, tc, tt, ts, hr, hd = b["xr"], b["pos"], b["tc"], b["tt"], b["ts"], b["hr"], b["hd"]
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
            n_tot += int(pr.numel())
            n_flip_target += int((pr == tt).sum().item())
            n_copy_donor += int((pr == ts).sum().item())
            n_stay_clean += int((pr == tc).sum().item())
    nt = max(1, n_tot)
    return {
        "n_valid": n_tot,
        "carry_transplant_flip_pct": round(100.0 * n_flip_target / nt, 2),
        "donor_answer_copy_pct": round(100.0 * n_copy_donor / nt, 2),
        "unchanged_clean_pct": round(100.0 * n_stay_clean / nt, 2),
    }


def _train_das_orthogonal_subspace(
    model,
    train_batches,
    layer_idx: int,
    rank: int,
    device: torch.device,
    steps: int = 80,
    lr: float = 0.08,
    seed: int = 0,
) -> torch.Tensor:
    """Distributed Alignment Search (DAS): Optimize an orthonormal basis Q in R^{D x rank} (Q^T Q = I_r)
    with frozen model weights to maximize cross-operand carry transplantation log-prob of d_target!
    Uses differentiable QR retraction at every step so Q is strictly orthonormal throughout optimization.
    """
    D = model.spec.d_model
    g = torch.Generator(device=device)
    g.manual_seed(seed + rank * 997 + layer_idx * 31)
    A = nn.Parameter(torch.randn(D, rank, device=device, generator=g) * 0.1)
    opt = torch.optim.Adam([A], lr=lr)

    # Freeze model params (no grad allocation on weights!)
    prev_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    try:
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            Q, _ = torch.linalg.qr(A)  # exact orthonormal columns (D, rank)
            tot_loss = torch.zeros((), device=device)
            n_b = 0
            for b in train_batches:
                xr, pos, tt, hr, hd = b["xr"], b["pos"], b["tt"], b["hr"], b["hd"]
                delta = hd - hr
                hp = hr + (delta @ Q) @ Q.T
                def _pfn(x, h_new=hp, p=pos):
                    # Out-of-place slice replacement preserving gradient into Q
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


def run_das_cross_operand_carry_suite(
    model,
    tok,
    digit_ids: List[int],
    device: torch.device,
    routed: bool = False,
    ranks: Sequence[int] = DAS_RANKS,
    target_layer: int = 3,  # 0-based index 3 == Layer 4 (causal carry hub!)
    seed: int = 20261222,
) -> Dict[str, object]:
    """Priorities 3 & 4:
      1. Train DAS orthogonal carry subspaces of rank r in {1, 2, 4, 8, 16} STRICTLY on 6d ID cross-operand pairs at L4!
      2. Evaluate zero-shot on HELD-OUT 6d ID AND HELD-OUT 9d OOD cross-operand pairs!
      3. Compare against: (a) Full Residual Patch (expected to COPY donor answer s_don, NOT flip to d_target!),
         and (b) Random Orthogonal rank-r control subspaces!
    """
    tr_6d = build_cross_operand_carry_pairs(6, 160, seed + 1, routed=routed)
    va_6d = build_cross_operand_carry_pairs(6, 120, seed + 2, routed=routed)
    va_9d = build_cross_operand_carry_pairs(9, 120, seed + 3, routed=routed)

    b_tr6, n_tr6 = _prepare_xop_batches(model, tok, digit_ids, tr_6d, target_layer, device)
    b_va6, n_va6 = _prepare_xop_batches(model, tok, digit_ids, va_6d, target_layer, device)
    b_va9, n_va9 = _prepare_xop_batches(model, tok, digit_ids, va_9d, target_layer, device)

    full_6d = _eval_subspace_on_batches(model, b_va6, target_layer, Q=None, device=device)
    full_9d = _eval_subspace_on_batches(model, b_va9, target_layer, Q=None, device=device)

    D = model.spec.d_model
    g_rnd = torch.Generator(device=device)
    g_rnd.manual_seed(seed + 555)

    by_rank: Dict[str, Dict[str, object]] = {}
    for r in ranks:
        Q_das = _train_das_orthogonal_subspace(model, b_tr6, target_layer, rank=r, device=device, steps=70, lr=0.08, seed=seed)
        Q_rnd, _ = torch.linalg.qr(torch.randn(D, r, device=device, generator=g_rnd))
        by_rank[str(r)] = {
            "das_6d_id": _eval_subspace_on_batches(model, b_va6, target_layer, Q=Q_das, device=device),
            "das_9d_ood": _eval_subspace_on_batches(model, b_va9, target_layer, Q=Q_das, device=device),
            "rand_ctrl_9d_ood": _eval_subspace_on_batches(model, b_va9, target_layer, Q=Q_rnd, device=device),
        }

    # Also check layer localization of rank-4 DAS at L3 (idx 2) and L5 (idx 4)
    layer_loc = {}
    for l_idx in (2, 3, 4):
        if l_idx == target_layer:
            layer_loc[f"L{l_idx+1}"] = by_rank["4"]["das_9d_ood"]["carry_transplant_flip_pct"]
        else:
            bt, _ = _prepare_xop_batches(model, tok, digit_ids, tr_6d, l_idx, device)
            bv9, _ = _prepare_xop_batches(model, tok, digit_ids, va_9d, l_idx, device)
            Q4 = _train_das_orthogonal_subspace(model, bt, l_idx, rank=4, device=device, steps=60, lr=0.08, seed=seed)
            layer_loc[f"L{l_idx+1}"] = _eval_subspace_on_batches(model, bv9, l_idx, Q=Q4, device=device)["carry_transplant_flip_pct"]

    best_r = max(ranks, key=lambda r: by_rank[str(r)]["das_9d_ood"]["carry_transplant_flip_pct"])
    return {
        "layer_index_1based": target_layer + 1,
        "n_train_6d_pairs": n_tr6,
        "n_val_6d_pairs": n_va6,
        "n_val_9d_pairs": n_va9,
        "full_residual_6d_id": full_6d,
        "full_residual_9d_ood": full_9d,
        "by_rank": by_rank,
        "rank4_layer_localization_9d": layer_loc,
        "best_rank_9d": int(best_r),
        "best_das_9d_flip_pct": by_rank[str(best_r)]["das_9d_ood"]["carry_transplant_flip_pct"],
        "best_das_9d_donor_copy_pct": by_rank[str(best_r)]["das_9d_ood"]["donor_answer_copy_pct"],
        "best_das_9d_rand_ctrl_pct": by_rank[str(best_r)]["rand_ctrl_9d_ood"]["carry_transplant_flip_pct"],
    }
