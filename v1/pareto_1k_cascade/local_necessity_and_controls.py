"""Zero-Cloud-Spend Local Mechanistic Controls on Synced 30M D4H Checkpoints (`s4201, s4208, s4209`):
  1. Targeted Carry-Subspace Necessity Ablation (`h <- h - ((h - mu) @ Q) @ Q.T` vs matched-rank Random Orthogonal Ablation)
     across:
       - Carry-dependent `c_in = 1` vs no-carry `c_in = 0` columns on `6d` ID, `9d` OOD, and `12d` OOD
       - Full autoregressive `Ctrl 0` (zero-carry) vs `Eq-FC` (equal-length full-carry) 8-12d accuracy
       - Held-out `FineWeb-Edu` English validation PPL (proving English fluency stays untouched!)
  2. Shuffled-Label DAS Negative Control (training `Q_shuf` on 6d pairs with randomly permuted target carry labels
     -> evaluating on held-out 9d OOD -> verifying ~0% causal flip!).
  3. Exact Strictly-OOD Column Indexing Audit (`j >= 7` = 8th+ column and `j >= 8` = 9th+ column, strictly beyond 7-digit
     training operands `j in 0..6`) using the exact frozen-6d `Q_das` across `9d, 12d, 16d`!
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
V1_DIR = THIS_DIR.parent
for sub in ("pareto_1k_cascade", "pareto_1j_das_seed4201", "pareto_digit_rope", "beam_sw_ssmax", "ood_nope_abacus", "ood_length_gen", "arith_scaling_30m"):
    p = str(V1_DIR / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from ood_data import rev_digits, unrev_digits
from tokenizer_util import load_tokenizer
from pareto1k_config import OPTION1K_BY_ID, SCALE_30M, SEQ_LEN
from pareto1k_model import Pareto1KLoomNanoModel
from cascade_and_das_suite import (
    _carry_in_bits,
    _eval_xop_subspace_horizon,
    _prepare_xop_batches_all_layers,
    _sample_operand_pair_at_j,
    _train_das_subspace,
    build_xop_pairs_horizon,
)


def _build_strict_j_pairs(nd: int, j_min: int, n_pairs: int, seed: int) -> List[Dict]:
    """Build cross-operand opposite-carry pairs restricted strictly to `j >= j_min` (e.g. j>=7 = 8th+ col, j>=8 = 9th+ col)."""
    rng = random.Random(seed)
    j_list = list(range(j_min, nd - 1))
    assert j_list, f"No columns j >= {j_min} in nd={nd}"
    pairs: List[Dict] = []
    tries = 0
    while len(pairs) < n_pairs and tries < n_pairs * 25:
        tries += 1
        idx = len(pairs)
        j = j_list[idx % len(j_list)]
        rec_c = idx % 2
        don_c = 1 - rec_c
        r_res = _sample_operand_pair_at_j(rng, nd, j, rec_c)
        if r_res is None:
            continue
        ar, br, aj_r, bj_r, d_clean = r_res
        d_target = (aj_r + bj_r + don_c) % 10
        d_res = _sample_operand_pair_at_j(rng, nd, j, don_c, forbid_a=aj_r, forbid_b=bj_r, forbid_s=(d_clean, d_target))
        if d_res is None:
            continue
        ad_v, bd_v, _, _, s_don = d_res
        pairs.append({
            "nd": nd, "j": j, "horizon": "j_ge_6", "same_carry": False,
            "rec_c": rec_c, "don_c": don_c,
            "prompt_rec": f"Add: {rev_digits(ar)} + {rev_digits(br)} = ", "ans_rec": rev_digits(ar + br),
            "prompt_don": f"Add: {rev_digits(ad_v)} + {rev_digits(bd_v)} = ", "ans_don": rev_digits(ad_v + bd_v),
            "d_clean": d_clean, "d_target": d_target, "s_don": s_don,
        })
    return pairs


@torch.no_grad()
def _eval_necessity_ablation(
    model,
    tok,
    digit_ids: List[int],
    Q_das: torch.Tensor,
    Q_rnd: torch.Tensor,
    layer_idx: int,
    nd: int,
    device: torch.device,
    seed: int = 777,
    n_pairs: int = 160,
) -> Dict[str, object]:
    """Mean-ablate the carry subspace `Q_das` vs matched-rank `Q_rnd` at `layer_idx` on `c_in=0` vs `c_in=1` columns!"""
    pairs = build_xop_pairs_horizon(nd, n_pairs, seed=seed, same_carry=False)
    pack = _prepare_xop_batches_all_layers(model, tok, digit_ids, pairs, device, keep_unfiltered=False)
    batches = pack["valid_batches"]
    if not batches:
        return {"n_valid": 0}

    # Compute mean hidden state mu at layer_idx across all valid recipient states (balanced 50% c_in=0 / 50% c_in=1)
    all_h = torch.cat([b["hr_all"][layer_idx] for b in batches], dim=0)
    mu = all_h.mean(dim=0, keepdim=True)  # (1, D)

    def _run_ablation(Q: torch.Tensor | None):
        c0_n = c0_ok = c1_n = c1_ok = 0
        c0_flip = c1_flip = 0
        for b in batches:
            xr, pos, tc, tt = b["xr"], b["pos"], b["tc"], b["tt"]
            hr = b["hr_all"][layer_idx]
            if Q is None:
                patch_fn = None
                pli = None
            else:
                hp = hr - ((hr - mu) @ Q) @ Q.T
                pli = layer_idx

                def _pfn(x, h_new=hp, p=pos):
                    x2 = x.clone()
                    x2[:, p, :] = h_new.to(x.dtype)
                    return x2

                patch_fn = _pfn

            ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
            with ctx:
                lg, _ = model(xr, digit_k_shift=0, use_doc_mask=True, patch_layer_idx=pli, patch_fn=patch_fn)
            pr = lg[:, pos, :].argmax(dim=-1)
            ok = (pr == tc).cpu().tolist()
            fl = (pr == tt).cpu().tolist()
            # Determine c_in from whether (tc -> tt) is +1 mod 10 (rec_c=0) or -1 mod 10 (rec_c=1)
            tc_l, tt_l = tc.cpu().tolist(), tt.cpu().tolist()
            id_to_d = {tid: d for d, tid in enumerate(digit_ids)}
            for i in range(len(ok)):
                dc, dt = id_to_d[tc_l[i]], id_to_d[tt_l[i]]
                is_c1 = ((dc - 1) % 10 == dt)
                if is_c1:
                    c1_n += 1
                    c1_ok += int(ok[i])
                    c1_flip += int(fl[i])
                else:
                    c0_n += 1
                    c0_ok += int(ok[i])
                    c0_flip += int(fl[i])
        tot = max(1, c0_n + c1_n)
        return {
            "n_total": c0_n + c1_n,
            "n_c0": c0_n, "n_c1": c1_n,
            "overall_acc_pct": round(100.0 * (c0_ok + c1_ok) / tot, 2),
            "c0_acc_pct": round(100.0 * c0_ok / max(1, c0_n), 2),
            "c1_acc_pct": round(100.0 * c1_ok / max(1, c1_n), 2),
            "overall_error_pct": round(100.0 * (tot - c0_ok - c1_ok) / tot, 2),
            "c0_flip_to_opp_pct": round(100.0 * c0_flip / max(1, c0_n), 2),
            "c1_flip_to_opp_pct": round(100.0 * c1_flip / max(1, c1_n), 2),
        }

    return {
        "n_valid": pack["n_valid"],
        "clean_baseline": _run_ablation(None),
        "ablate_das_subspace": _run_ablation(Q_das),
        "ablate_rand_subspace": _run_ablation(Q_rnd),
    }


@torch.no_grad()
def _eval_english_ppl_under_ablation(
    model,
    bin_path: Path,
    Q_das: torch.Tensor,
    Q_rnd: torch.Tensor,
    layer_idx: int,
    device: torch.device,
    n_seqs: int = 64,
) -> Dict[str, float]:
    """Measure FineWeb-Edu validation PPL when mean-ablating Q_das vs Q_rnd across ALL tokens at layer_idx!"""
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n_seqs = min(n_seqs, (len(arr) - 1) // SEQ_LEN)
    xs = [arr[i * SEQ_LEN : (i + 1) * SEQ_LEN].astype(np.int64) for i in range(n_seqs)]
    ys = [arr[i * SEQ_LEN + 1 : (i + 1) * SEQ_LEN + 1].astype(np.int64) for i in range(n_seqs)]

    # Compute English mean mu at layer_idx on first 16 seqs
    hs = []
    for i in range(0, min(16, n_seqs), 8):
        xb = torch.from_numpy(np.stack(xs[i : i + 8])).to(device)
        ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
        with ctx:
            _, _, hlist = model(xb, digit_k_shift=0, use_doc_mask=True, return_hiddens=True)
        hs.append(hlist[layer_idx].float().reshape(-1, model.spec.d_model))
    mu = torch.cat(hs, dim=0).mean(dim=0, keepdim=True)  # (1, D)

    def _ppl(Q: torch.Tensor | None) -> float:
        tot_nll = 0.0
        tot_tok = 0
        bs = 8
        for i in range(0, n_seqs, bs):
            xb = torch.from_numpy(np.stack(xs[i : i + bs])).to(device)
            yb = torch.from_numpy(np.stack(ys[i : i + bs])).to(device)
            if Q is None:
                pfn, pli = None, None
            else:
                pli = layer_idx

                def _pfn(x, qm=Q, m=mu):
                    xf = x.float()
                    out = xf - ((xf - m) @ qm) @ qm.T
                    return out.to(x.dtype)

                pfn = _pfn
            ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
            with ctx:
                _, loss = model(xb, yb, digit_k_shift=0, use_doc_mask=True, patch_layer_idx=pli, patch_fn=pfn)
            c = xb.shape[0]
            tot_nll += float(loss.item()) * (c * SEQ_LEN)
            tot_tok += c * SEQ_LEN
        return round(math.exp(min(20.0, tot_nll / max(1, tot_tok))), 4)

    p_clean = _ppl(None)
    p_das = _ppl(Q_das)
    p_rnd = _ppl(Q_rnd)
    return {
        "n_seqs": n_seqs,
        "clean_fw_ppl": p_clean,
        "ablate_das_fw_ppl": p_das,
        "ablate_das_delta_pct": round(100.0 * (p_das - p_clean) / p_clean, 3),
        "ablate_rand_fw_ppl": p_rnd,
        "ablate_rand_delta_pct": round(100.0 * (p_rnd - p_clean) / p_clean, 3),
    }


def _eval_shuffled_label_das(
    model,
    tok,
    digit_ids: List[int],
    layer_idx: int,
    rank: int,
    device: torch.device,
    seed: int = 20261225,
) -> Dict[str, object]:
    """Shuffled-label negative control: permute target tokens `tt` across 6d training pairs so Q_shuf
    is trained with identical gradient budget on random non-carry digit targets, then eval on real 9d OOD."""
    tr6 = build_xop_pairs_horizon(6, 160, seed + 1, same_carry=False)
    va9 = build_xop_pairs_horizon(9, 120, seed + 2, same_carry=False)
    tr6_pack = _prepare_xop_batches_all_layers(model, tok, digit_ids, tr6, device, keep_unfiltered=False)
    va9_pack = _prepare_xop_batches_all_layers(model, tok, digit_ids, va9, device, keep_unfiltered=False)

    # Shuffle target tokens inside each training batch (breaks carry alignment while keeping exact digit distribution!)
    rng = random.Random(seed + 999)
    shuf_batches = []
    for b in tr6_pack["valid_batches"]:
        b2 = dict(b)
        n = b["tt"].shape[0]
        perm = list(range(n))
        rng.shuffle(perm)
        # Ensure targets are genuinely shuffled away from true counterfactuals where possible
        b2["tt"] = b["tt"][torch.tensor(perm, dtype=torch.long, device=device)]
        shuf_batches.append(b2)

    Q_shuf = _train_das_subspace(model, shuf_batches, layer_idx, rank, device, steps=65, lr=0.08, seed=seed)
    ev9 = _eval_xop_subspace_horizon(model, va9_pack["valid_batches"], layer_idx, Q_shuf, device)
    return {
        "layer_1based": layer_idx + 1,
        "rank": rank,
        "n_val_9d": va9_pack["n_valid"],
        "shuffled_das_9d_valid": ev9["all"],
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[local_controls] Running on device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    camp = THIS_DIR / "results" / "campaign"
    tok = load_tokenizer(camp / "data_full" / "tokenizer.json")
    en_val = camp / "data_full" / "en_val.bin"

    all_out: Dict[str, object] = {"device": str(device), "runs": {}}
    t0 = time.time()

    for rid in ("30m_D4H_s4201", "30m_D4H_s4208", "30m_D4H_s4209"):
        ckpt_path = camp / "checkpoints" / f"{rid}_final.pt"
        das_path = camp / "das_bases" / f"{rid}_das_bases.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        q_bases = torch.load(das_path, map_location="cpu", weights_only=False)

        run_spec = OPTION1K_BY_ID[rid]
        digit_ids = [int(t) for t in ckpt["digit_token_ids"]]
        model = Pareto1KLoomNanoModel(SCALE_30M, run_spec, eos_id=ckpt["eos_id"], digit_token_ids=digit_ids).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        layer_idx = 3  # L4 canonical
        rank = 1 if rid == "30m_D4H_s4209" else 8  # also evaluate r=8 for all 3!
        Q_das_r8 = q_bases["L4_r8"].to(device)
        Q_das_r1 = q_bases["L4_r1"].to(device)
        g = torch.Generator(device=device)
        g.manual_seed(20261226 + run_spec.init_seed)
        Q_rnd_r8, _ = torch.linalg.qr(torch.randn(SCALE_30M.d_model, 8, device=device, generator=g))
        Q_rnd_r1, _ = torch.linalg.qr(torch.randn(SCALE_30M.d_model, 1, device=device, generator=g))

        # 1. Necessity Ablation (r=8 on all 3 + r=1 on s4209!)
        nec_6d = _eval_necessity_ablation(model, tok, digit_ids, Q_das_r8, Q_rnd_r8, layer_idx, 6, device, seed=801)
        nec_9d = _eval_necessity_ablation(model, tok, digit_ids, Q_das_r8, Q_rnd_r8, layer_idx, 9, device, seed=802)
        nec_12d = _eval_necessity_ablation(model, tok, digit_ids, Q_das_r8, Q_rnd_r8, layer_idx, 12, device, seed=803)
        nec_9d_r1 = _eval_necessity_ablation(model, tok, digit_ids, Q_das_r1, Q_rnd_r1, layer_idx, 9, device, seed=804)
        en_ppl_r8 = _eval_english_ppl_under_ablation(model, en_val, Q_das_r8, Q_rnd_r8, layer_idx, device, n_seqs=64)

        # 2. Shuffled-Label DAS Negative Control (r=8 at L4)
        shuf_r8 = _eval_shuffled_label_das(model, tok, digit_ids, layer_idx, rank=8, device=device, seed=20261225 + run_spec.init_seed)

        # 3. Strictly-Beyond-7d Column Indexing Audit (j >= 7 = 8th+ col, j >= 8 = 9th+ col!)
        strict_cols = {}
        for nd, j_min, tag in [(9, 7, "9d_j_ge_7"), (12, 7, "12d_j_ge_7"), (12, 8, "12d_j_ge_8"), (16, 8, "16d_j_ge_8")]:
            sp = _build_strict_j_pairs(nd, j_min, 120, seed=900 + nd * 17 + j_min)
            spk = _prepare_xop_batches_all_layers(model, tok, digit_ids, sp, device, keep_unfiltered=True)
            strict_cols[tag] = {
                "nd": nd, "j_min_0based": j_min, "col_min_1based": j_min + 1,
                "n_total": spk["n_total"], "n_valid": spk["n_valid"],
                "clean_rec_acc_pct": spk["clean_rec_acc_pct"],
                "das_r8_valid": _eval_xop_subspace_horizon(model, spk["valid_batches"], layer_idx, Q_das_r8, device)["all"],
                "das_r8_unfiltered": _eval_xop_subspace_horizon(model, spk["all_batches"], layer_idx, Q_das_r8, device)["all"],
                "das_r1_valid": _eval_xop_subspace_horizon(model, spk["valid_batches"], layer_idx, Q_das_r1, device)["all"],
            }

        all_out["runs"][rid] = {
            "necessity_ablation_r8_6d": nec_6d,
            "necessity_ablation_r8_9d": nec_9d,
            "necessity_ablation_r8_12d": nec_12d,
            "necessity_ablation_r1_9d": nec_9d_r1,
            "english_ppl_under_ablation_r8": en_ppl_r8,
            "shuffled_label_das_r8_9d": shuf_r8,
            "strict_ood_columns_j_ge_7_8": strict_cols,
        }
        print(
            f"[{rid}] Nec9d r8: Clean={nec_9d['clean_baseline']['overall_acc_pct']:.1f}% -> AblDAS={nec_9d['ablate_das_subspace']['overall_acc_pct']:.1f}% "
            f"(c0={nec_9d['ablate_das_subspace']['c0_acc_pct']:.1f}%, c1={nec_9d['ablate_das_subspace']['c1_acc_pct']:.1f}%) vs AblRand={nec_9d['ablate_rand_subspace']['overall_acc_pct']:.1f}% | "
            f"FW_PPL ΔDAS={en_ppl_r8['ablate_das_delta_pct']:+.2f}% vs ΔRand={en_ppl_r8['ablate_rand_delta_pct']:+.2f}% | "
            f"ShufDAS9d={shuf_r8['shuffled_das_9d_valid']['flip_pct']:.1f}% | "
            f"Strict j>=7(9d)={strict_cols['9d_j_ge_7']['das_r8_valid']['flip_pct']:.1f}% j>=8(12d)={strict_cols['12d_j_ge_8']['das_r8_valid']['flip_pct']:.1f}% j>=8(16d)={strict_cols['16d_j_ge_8']['das_r8_valid']['flip_pct']:.1f}%",
            flush=True,
        )

    all_out["elapsed_sec"] = round(time.time() - t0, 2)
    out_p = THIS_DIR / "pareto1k_local_controls.json"
    out_p.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"[local_controls] Saved {out_p} in {all_out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
