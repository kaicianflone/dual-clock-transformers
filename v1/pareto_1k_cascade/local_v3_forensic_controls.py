"""$0 Local RTX 3060 Ti Forensic Controls for Dual-Clock Transformers:
  1. FP64 Exact-Zero Forensics:
     - Explains why FP32-downcast RMSNorm (`x.float()`) quantizes ~1e-15 FP64 residuals to literal 0.0.
     - Measures true unbroken FP64 (no float32 cast inside RMSNorm) on Pure-IsoRoPE (`k=0` vs `k=137`)
       AND exact Z_24 periodicity (`k=0` vs `k=24` vs `k=137`) on hybrid D4H (`s4209*`).
  2. KV-Cache Divergence & Persistence Verification:
     - Verifies that under `DAS Patch (KV Intact) + Forced Clean Digit`, L1-L4 KV caches at step j have 0.0 diff
       while L5-L8 KV caches genuinely differ substantially from clean KV caches and persist verbatim across step j+1.
  3. Multi-Layer KV-Intact Dissociation (`L3+L4`, `L4+L5`, `L3+L4+L5`):
     - Tests whether simultaneous multi-layer DAS patching with clean digit forced still yields 0.0% cascade.
  4. Independent Layerwise Logit-Lens & Carry-Probe Corroboration across L1..L8:
     - Corroborates the 1-layer readout timing shift (`s4208*` L3 vs `s4201*` L4 vs `s4209*` L5) non-interventionally.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
V1_DIR = THIS_DIR.parent
for sub in (
    "pareto_1k_cascade",
    "pareto_1j_das_seed4201",
    "pareto_digit_rope",
    "beam_sw_ssmax",
    "ood_nope_abacus",
    "ood_length_gen",
    "arith_scaling_30m",
):
    p = str(V1_DIR / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from tokenizer_util import EOS_TOKEN, get_digit_token_ids, load_tokenizer
from pareto1k_config import OPTION1K_BY_ID, SCALE_30M, Option1KRunSpec
from pareto1k_model import Pareto1KLoomNanoModel, causal_digit_run_zero_based
from beam_model import build_doc_masks, compute_doc_ids_and_pos
from pareto_model import build_digit_masked_rope_pos
from cascade_and_das_suite import (
    _prepare_multicascade_batches,
    _prepare_xop_batches_all_layers,
    build_multicascade_pairs,
    build_xop_pairs_horizon,
)


def precompute_rope_tables_fp64(head_dim: int, max_pos: int, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float64) * 2.0 / head_dim))
    pos = torch.arange(max_pos, dtype=torch.float64)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


class PureFP64RMSNorm(nn.Module):
    """Exact float64 RMSNorm (no intermediate `.float()` float32 downcast)."""
    def __init__(self, orig_norm: nn.Module):
        super().__init__()
        self.eps = float(orig_norm.eps)
        self.weight = nn.Parameter(orig_norm.weight.detach().double().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y * self.weight.to(x.dtype)


def _forward_fp64_with_tables(model: Pareto1KLoomNanoModel, x: torch.Tensor, k_shift: int, t_cos, t_sin, d_cos, d_sin):
    B, T = x.shape
    doc_ids, doc_pos = compute_doc_ids_and_pos(x, model.eos_id)
    global_mask, _ = build_doc_masks(doc_ids, 0)
    text_rope_pos, is_digit = build_digit_masked_rope_pos(x, model.eos_id, model.digit_lut)
    kv = torch.full((B, T), int(k_shift), dtype=torch.long, device=x.device)
    digit_rope_pos = (causal_digit_run_zero_based(is_digit) + kv).clamp(0, model.max_digit_pos - 1)
    same_mod = (is_digit.unsqueeze(2) == is_digit.unsqueeze(1)).unsqueeze(1)
    iso_mask = global_mask & same_mod

    h = model.tok_emb(x)
    if model.fourier_abacus is not None:
        # Compute Fourier basis in float64 for clean Z_24 periodicity check
        idx = torch.remainder(digit_rope_pos, model.fourier_abacus.period_m)
        f = model.fourier_abacus.basis.double()[idx]
        vec = F.linear(f, model.fourier_abacus.proj.weight.double())
        h = h + vec * is_digit.unsqueeze(-1).double()

    for layer in model.layers:
        h, _ = layer(
            h, t_cos, t_sin, d_cos, d_sin,
            doc_pos, text_rope_pos, digit_rope_pos, is_digit,
            global_mask, iso_mask, kv_cache=None,
        )
    return model.lm_head(model.norm_f(h))


def run_fp64_forensics(ckpt_path: Path, tok, digit_ids: List[int], eos_id: int) -> Dict[str, object]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    mixed_txt = "The year 1998 had a sum. Add: 12345678901 + 10987654321 = 23333333222"
    x = torch.tensor([tok.encode(mixed_txt).ids], dtype=torch.long)

    dh = SCALE_30M.d_model // SCALE_30M.n_heads
    t_cos, t_sin = precompute_rope_tables_fp64(dh, 1024, 10000.0)
    d_cos, d_sin = precompute_rope_tables_fp64(dh, 1024, 250.0)

    def _build_m(use_fourier: bool, pure_fp64_norm: bool) -> Pareto1KLoomNanoModel:
        rs = Option1KRunSpec(
            run_id="fp64_probe", arch_mode="d4h", group="probe",
            init_seed=4209, data_seed=4209, k_seed=4209, save_checkpoint_for_sync=False,
            use_fourier_ring_abacus=use_fourier,
        )
        m = Pareto1KLoomNanoModel(SCALE_30M, rs, eos_id=eos_id, digit_token_ids=digit_ids)
        if use_fourier:
            m.load_state_dict(sd, strict=True)
        else:
            sd_no_f = {k: v for k, v in sd.items() if not k.startswith("fourier_abacus.")}
            m.load_state_dict(sd_no_f, strict=True)
        m = m.double().eval()
        if pure_fp64_norm:
            for lyr in m.layers:
                lyr.norm1 = PureFP64RMSNorm(lyr.norm1)
                lyr.norm2 = PureFP64RMSNorm(lyr.norm2)
            m.norm_f = PureFP64RMSNorm(m.norm_f)
        return m

    out = {}
    with torch.no_grad():
        # Case 1: Pure-IsoRoPE with original RMSNorm (contains `x.float()`) — replicates Option 1H's literal 0.0!
        m_orig_norm = _build_m(use_fourier=False, pure_fp64_norm=False)
        lg0 = _forward_fp64_with_tables(m_orig_norm, x, 0, t_cos, t_sin, d_cos, d_sin)
        lg137 = _forward_fp64_with_tables(m_orig_norm, x, 137, t_cos, t_sin, d_cos, d_sin)
        out["pure_isorope_with_fp32_cast_rmsnorm_k0_vs_k137_max_abs"] = float((lg0 - lg137).abs().max().item())

        # Case 2: Pure-IsoRoPE with TRUE unbroken FP64 RMSNorm (no `.float()` cast!)
        m_true64 = _build_m(use_fourier=False, pure_fp64_norm=True)
        lg0_t = _forward_fp64_with_tables(m_true64, x, 0, t_cos, t_sin, d_cos, d_sin)
        lg137_t = _forward_fp64_with_tables(m_true64, x, 137, t_cos, t_sin, d_cos, d_sin)
        lg24_t = _forward_fp64_with_tables(m_true64, x, 24, t_cos, t_sin, d_cos, d_sin)
        scale_t = float(lg0_t.abs().max().item())
        out["pure_isorope_true_fp64_k0_vs_k137_max_abs"] = float((lg0_t - lg137_t).abs().max().item())
        out["pure_isorope_true_fp64_k0_vs_k137_rel"] = float((lg0_t - lg137_t).abs().max().item()) / max(1.0, scale_t)
        out["pure_isorope_true_fp64_k0_vs_k24_max_abs"] = float((lg0_t - lg24_t).abs().max().item())

        # Case 3: Hybrid D4H (with Z_24 Fourier ring) in TRUE unbroken FP64: k=0 vs k=24 (exact period!) vs k=137
        m_d4h64 = _build_m(use_fourier=True, pure_fp64_norm=True)
        lg0_d = _forward_fp64_with_tables(m_d4h64, x, 0, t_cos, t_sin, d_cos, d_sin)
        lg24_d = _forward_fp64_with_tables(m_d4h64, x, 24, t_cos, t_sin, d_cos, d_sin)
        lg137_d = _forward_fp64_with_tables(m_d4h64, x, 137, t_cos, t_sin, d_cos, d_sin)
        out["hybrid_d4h_true_fp64_k0_vs_k24_max_abs"] = float((lg0_d - lg24_d).abs().max().item())
        out["hybrid_d4h_true_fp64_k0_vs_k137_max_abs"] = float((lg0_d - lg137_d).abs().max().item())
    return out


@torch.no_grad()
def run_kv_divergence_and_multilayer_controls(
    model: Pareto1KLoomNanoModel,
    tok,
    digit_ids: List[int],
    das_bases: Dict[str, torch.Tensor],
    primary_rank: int,
    device: torch.device,
    seed: int = 20261224,
) -> Dict[str, object]:
    """1) Measure exact KV-cache L2/max-abs divergence at pos j across L1..L8 during `DAS + Forced Clean Digit`,
       and confirm patched KV slices at pos j remain byte-identical after decoding step j+1!
       2) Run simultaneous multi-layer DAS patching (`L3+L4`, `L4+L5`, `L3+L4+L5`) in Free AR & Forced Clean Digit!
    """
    cpairs = build_multicascade_pairs(9, 2, 100, seed + 500 + 9 * 31 + 2 * 7)
    c_batches, n_val, n_tot = _prepare_multicascade_batches(model, tok, digit_ids, cpairs, device)

    Q_l4 = das_bases[f"L4_r{primary_rank}"].to(device)
    eos_id = model.eos_id

    # --- Part A: KV-cache divergence & persistence check ---
    k_l2_sum = [0.0] * 8
    v_l2_sum = [0.0] * 8
    k_rel_sum = [0.0] * 8
    v_rel_sum = [0.0] * 8
    k_max_abs = [0.0] * 8
    v_max_abs = [0.0] * 8
    persist_max_drift = [0.0] * 8
    total_rows = 0

    for b in c_batches:
        xr = b["xr"]
        B, T0 = xr.shape
        pos = b["pos"]
        hr = b["hr_all"][3]
        hd = b["ho_all"][3]
        hp = hr + ((hd - hr) @ Q_l4) @ Q_l4.T
        tc = b["tc"]

        def _prefill_and_one_step(patch_l4: bool):
            doc_ids, doc_pos = compute_doc_ids_and_pos(xr, eos_id)
            global_mask, _ = build_doc_masks(doc_ids, 0)
            text_rope_pos, is_digit = build_digit_masked_rope_pos(xr, eos_id, model.digit_lut)
            k_vec = model._resolve_digit_shift(B, 1, device, None, 0)
            digit_run_0 = causal_digit_run_zero_based(is_digit)
            digit_rope_pos = (digit_run_0 + k_vec).clamp(0, model.max_digit_pos - 1)
            iso_mask = global_mask & (is_digit.unsqueeze(2) == is_digit.unsqueeze(1)).unsqueeze(1)

            x = model.tok_emb(xr)
            if model.fourier_abacus is not None:
                x = x + model.fourier_abacus(digit_rope_pos, is_digit)
            t_cos, t_sin = model.text_cos.to(x.dtype), model.text_sin.to(x.dtype)
            d_cos, d_sin = model.digit_cos.to(x.dtype), model.digit_sin.to(x.dtype)

            caches_prefill = []
            for li, layer in enumerate(model.layers):
                x, c_new = layer(
                    x, t_cos, t_sin, d_cos, d_sin,
                    doc_pos, text_rope_pos, digit_rope_pos, is_digit,
                    global_mask, iso_mask, kv_cache=None,
                )
                if patch_l4 and li == 3:
                    x = x.clone()
                    x[:, pos, :] = hp.to(x.dtype)
                caches_prefill.append((c_new[0].clone(), c_new[1].clone()))

            # Decode 1 step feeding forced clean digit `tc`
            step_ids = tc.unsqueeze(1)
            step_is_dig = model.digit_lut[step_ids.clamp(0, model.digit_lut.numel() - 1)]
            cur_doc_pos = doc_pos[:, -1:] + 1
            cur_text_rp = text_rope_pos[:, -1:] + (~step_is_dig).to(torch.long)
            cur_dig_run = torch.where(is_digit[:, -1:], digit_run_0[:, -1:] + 1, torch.zeros_like(digit_run_0[:, -1:]))
            step_d_zero = torch.where(step_is_dig, cur_dig_run, torch.zeros_like(cur_dig_run))
            step_d_pos = (step_d_zero + k_vec).clamp(0, model.max_digit_pos - 1)
            cur_is_dig_hist = torch.cat([is_digit, step_is_dig], dim=1)
            step_iso_mask = (cur_is_dig_hist == step_is_dig).unsqueeze(1).unsqueeze(2)

            sx = model.tok_emb(step_ids)
            if model.fourier_abacus is not None:
                sx = sx + model.fourier_abacus(step_d_pos, step_is_dig)
            caches_after = []
            for li, layer in enumerate(model.layers):
                sx, c_new = layer(
                    sx, t_cos, t_sin, d_cos, d_sin,
                    cur_doc_pos, cur_text_rp, step_d_pos, step_is_dig,
                    None, step_iso_mask, kv_cache=caches_prefill[li],
                )
                caches_after.append(c_new)
            return caches_prefill, caches_after

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            c_cln_pre, _ = _prefill_and_one_step(patch_l4=False)
            c_pat_pre, c_pat_post = _prefill_and_one_step(patch_l4=True)

        total_rows += B
        for li in range(8):
            kc = c_cln_pre[li][0][:, :, pos, :].float()
            kp = c_pat_pre[li][0][:, :, pos, :].float()
            vc = c_cln_pre[li][1][:, :, pos, :].float()
            vp = c_pat_pre[li][1][:, :, pos, :].float()
            dk = (kp - kc).reshape(B, -1)
            dv = (vp - vc).reshape(B, -1)
            k_l2_sum[li] += float(dk.norm(dim=-1).sum().item())
            v_l2_sum[li] += float(dv.norm(dim=-1).sum().item())
            k_rel_sum[li] += float((dk.norm(dim=-1) / kc.reshape(B, -1).norm(dim=-1).clamp_min(1e-8)).sum().item())
            v_rel_sum[li] += float((dv.norm(dim=-1) / vc.reshape(B, -1).norm(dim=-1).clamp_min(1e-8)).sum().item())
            k_max_abs[li] = max(k_max_abs[li], float(dk.abs().max().item()))
            v_max_abs[li] = max(v_max_abs[li], float(dv.abs().max().item()))
            # Check exact persistence of patched KV slice at pos after step j+1
            kp_post = c_pat_post[li][0][:, :, pos, :].float()
            vp_post = c_pat_post[li][1][:, :, pos, :].float()
            persist_max_drift[li] = max(
                persist_max_drift[li],
                float((kp_post - kp).abs().max().item()),
                float((vp_post - vp).abs().max().item()),
            )

    kv_stats = {
        f"L{li+1}": {
            "k_mean_l2": round(k_l2_sum[li] / max(1, total_rows), 4),
            "v_mean_l2": round(v_l2_sum[li] / max(1, total_rows), 4),
            "k_mean_rel_l2": round(k_rel_sum[li] / max(1, total_rows), 4),
            "v_mean_rel_l2": round(v_rel_sum[li] / max(1, total_rows), 4),
            "k_max_abs": round(k_max_abs[li], 4),
            "v_max_abs": round(v_max_abs[li], 4),
            "post_step_persist_max_drift": persist_max_drift[li],
        }
        for li in range(8)
    }

    # --- Part B: Multi-layer simultaneous DAS patching (`L3+L4`, `L4+L5`, `L3+L4+L5`) ---
    # Uses frozen 6d r=8 bases at each selected layer, testing both Free AR and Forced Clean Digit!
    def _eval_multilayer(layer_indices_0based: Tuple[int, ...], force_clean: bool) -> Dict[str, float]:
        n_tot_c = 0
        n_col0 = 0
        n_full = 0
        n_down = 0
        Qs = {li: das_bases[f"L{li+1}_r8"].to(device) for li in layer_indices_0based}
        for b in c_batches:
            xr = b["xr"]
            B, T0 = xr.shape
            pos = b["pos"]
            span = b["check_span"]
            max_new = b["max_new"]
            tc = b["tc"]
            hps = {}
            for li in layer_indices_0based:
                hr, hd = b["hr_all"][li], b["ho_all"][li]
                Q = Qs[li]
                hps[li] = hr + ((hd - hr) @ Q) @ Q.T

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                doc_ids, doc_pos = compute_doc_ids_and_pos(xr, eos_id)
                global_mask, _ = build_doc_masks(doc_ids, 0)
                text_rope_pos, is_digit = build_digit_masked_rope_pos(xr, eos_id, model.digit_lut)
                k_vec = model._resolve_digit_shift(B, 1, device, None, 0)
                digit_run_0 = causal_digit_run_zero_based(is_digit)
                digit_rope_pos = (digit_run_0 + k_vec).clamp(0, model.max_digit_pos - 1)
                iso_mask = global_mask & (is_digit.unsqueeze(2) == is_digit.unsqueeze(1)).unsqueeze(1)

                x = model.tok_emb(xr)
                if model.fourier_abacus is not None:
                    x = x + model.fourier_abacus(digit_rope_pos, is_digit)
                t_cos, t_sin = model.text_cos.to(x.dtype), model.text_sin.to(x.dtype)
                d_cos, d_sin = model.digit_cos.to(x.dtype), model.digit_sin.to(x.dtype)

                caches = []
                for li, layer in enumerate(model.layers):
                    x, c_new = layer(
                        x, t_cos, t_sin, d_cos, d_sin,
                        doc_pos, text_rope_pos, digit_rope_pos, is_digit,
                        global_mask, iso_mask, kv_cache=None,
                    )
                    if li in hps:
                        x = x.clone()
                        x[:, pos, :] = hps[li].to(x.dtype)
                    caches.append(c_new)

                lg = model.lm_head(model.norm_f(x[:, -1:, :]))[:, 0, :]
                nxt = tc.clone() if force_clean else lg.argmax(dim=-1)
                cur_doc_pos = doc_pos[:, -1:]
                cur_text_rp = text_rope_pos[:, -1:]
                cur_is_dig_hist = is_digit
                cur_dig_run = torch.where(is_digit[:, -1:], digit_run_0[:, -1:] + 1, torch.zeros_like(digit_run_0[:, -1:]))
                finished = (nxt == eos_id)
                gen_steps = [nxt]

                for _ in range(max_new - 1):
                    if finished.all():
                        break
                    step_ids = nxt.unsqueeze(1)
                    step_is_dig = model.digit_lut[step_ids.clamp(0, model.digit_lut.numel() - 1)]
                    cur_doc_pos = cur_doc_pos + 1
                    cur_text_rp = cur_text_rp + (~step_is_dig).to(torch.long)
                    step_d_zero = torch.where(step_is_dig, cur_dig_run, torch.zeros_like(cur_dig_run))
                    cur_dig_run = torch.where(step_is_dig, cur_dig_run + 1, torch.zeros_like(cur_dig_run))
                    step_d_pos = (step_d_zero + k_vec).clamp(0, model.max_digit_pos - 1)
                    cur_is_dig_hist = torch.cat([cur_is_dig_hist, step_is_dig], dim=1)
                    step_iso_mask = (cur_is_dig_hist == step_is_dig).unsqueeze(1).unsqueeze(2)
                    sx = model.tok_emb(step_ids)
                    if model.fourier_abacus is not None:
                        sx = sx + model.fourier_abacus(step_d_pos, step_is_dig)
                    new_caches = []
                    for li, layer in enumerate(model.layers):
                        sx, c_new = layer(
                            sx, t_cos, t_sin, d_cos, d_sin,
                            cur_doc_pos, cur_text_rp, step_d_pos, step_is_dig,
                            None, step_iso_mask, kv_cache=caches[li],
                        )
                        new_caches.append(c_new)
                    caches = new_caches
                    lg = model.lm_head(model.norm_f(sx))[:, 0, :]
                    nxt = torch.where(finished, torch.full_like(nxt, eos_id), lg.argmax(dim=-1))
                    finished = finished | (nxt == eos_id)
                    gen_steps.append(nxt)
                gen_np = torch.stack(gen_steps, dim=1).cpu().tolist()

            for r_i, item in enumerate(b["items"]):
                toks = []
                for tid in gen_np[r_i]:
                    if tid == eos_id:
                        break
                    toks.append(tid)
                txt = tok.decode(toks, skip_special_tokens=True).split("\n")[0].strip()
                pred_suf = txt.split()[0] if txt.split() else ""
                pred_win = pred_suf[:span]
                cf_win = item["cf_window"]
                n_tot_c += 1
                n_col0 += int(len(pred_win) >= 1 and pred_win[0] == cf_win[0])
                n_full += int(pred_win == cf_win)
                n_down += int(len(pred_win) >= span and pred_win[1:span] == cf_win[1:span])

        return {
            "n_valid": n_tot_c,
            "col0_flip_pct": round(100.0 * n_col0 / max(1, n_tot_c), 2),
            "full_cascade_pct": round(100.0 * n_full / max(1, n_tot_c), 2),
            "downstream_cascade_pct": round(100.0 * n_down / max(1, n_tot_c), 2),
        }

    multilayer = {}
    for name, idxs in (("L3_L4", (2, 3)), ("L4_L5", (3, 4)), ("L3_L4_L5", (2, 3, 4))):
        multilayer[name] = {
            "free_ar": _eval_multilayer(idxs, force_clean=False),
            "forced_clean_digit": _eval_multilayer(idxs, force_clean=True),
        }

    return {"n_valid": n_val, "n_total": n_tot, "kv_divergence_by_layer": kv_stats, "multilayer_9d_m2": multilayer}


@torch.no_grad()
def run_logit_lens_and_carry_probe(
    model: Pareto1KLoomNanoModel,
    tok,
    digit_ids: List[int],
    device: torch.device,
    seed: int = 20261224,
) -> Dict[str, object]:
    """Non-interventional L1..L8 logit-lens readout accuracy + clean digit prob on 9d OOD (n=120)."""
    va9 = build_xop_pairs_horizon(9, 120, seed + 3, same_carry=False)
    pack = _prepare_xop_batches_all_layers(model, tok, digit_ids, va9, device, keep_unfiltered=False)
    n_val = pack["n_valid"]

    out = {}
    d_t = torch.tensor(digit_ids, dtype=torch.long, device=device)
    for li in range(8):
        correct_all = 0
        correct_dig = 0
        prob_sum = 0.0
        tot = 0
        for b in pack["valid_batches"]:
            h = b["hr_all"][li].to(device)
            tc = b["tc"].to(device)
            lg = model.lm_head(model.norm_f(h))
            probs = F.softmax(lg.float(), dim=-1)
            pred_all = lg.argmax(dim=-1)
            # Restrict argmax over 10 digit tokens as well
            lg_d = lg[:, d_t]
            pred_dig = d_t[lg_d.argmax(dim=-1)]
            correct_all += int((pred_all == tc).sum().item())
            correct_dig += int((pred_dig == tc).sum().item())
            prob_sum += float(probs[torch.arange(tc.size(0), device=device), tc].sum().item())
            tot += tc.size(0)
        out[f"L{li+1}"] = {
            "logit_lens_top1_vocab_pct": round(100.0 * correct_all / max(1, tot), 2),
            "logit_lens_top1_digit_pct": round(100.0 * correct_dig / max(1, tot), 2),
            "logit_lens_mean_clean_prob": round(prob_sum / max(1, tot), 4),
        }
    return {"n_valid": n_val, "by_layer": out}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = THIS_DIR / "results" / "campaign" / "data_full"
    ckpt_dir = THIS_DIR / "results" / "campaign" / "checkpoints"
    das_dir = THIS_DIR / "results" / "campaign" / "das_bases"

    tok = load_tokenizer(data_dir / "tokenizer.json")
    eos_id = tok.token_to_id(EOS_TOKEN)
    assert eos_id is not None
    dmap = get_digit_token_ids(tok)
    digit_ids = [int(dmap[str(d)]) for d in range(10)]

    print("[v3-forensic] Running FP64 exact-zero & Z_24 periodicity forensics on CPU...", flush=True)
    fp64_res = run_fp64_forensics(ckpt_dir / "30m_D4H_s4209_final.pt", tok, digit_ids, eos_id)
    print("  FP64 forensics:", json.dumps(fp64_res, indent=2), flush=True)

    rank_map = {"30m_D4H_s4201": 4, "30m_D4H_s4208": 8, "30m_D4H_s4209": 1}
    per_seed = {}
    for rid in ("30m_D4H_s4201", "30m_D4H_s4208", "30m_D4H_s4209"):
        print(f"[v3-forensic] Loading {rid} on {device}...", flush=True)
        rs = OPTION1K_BY_ID[rid]
        model = Pareto1KLoomNanoModel(SCALE_30M, rs, eos_id=eos_id, digit_token_ids=digit_ids).to(device)
        ckpt = torch.load(ckpt_dir / f"{rid}_final.pt", map_location=device, weights_only=False)
        sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)
        model.eval()
        das_bases = torch.load(das_dir / f"{rid}_das_bases.pt", map_location="cpu", weights_only=False)

        kv_ml = run_kv_divergence_and_multilayer_controls(
            model, tok, digit_ids, das_bases, rank_map[rid], device
        )
        ll = run_logit_lens_and_carry_probe(model, tok, digit_ids, device)
        per_seed[rid] = {"kv_and_multilayer": kv_ml, "logit_lens_9d": ll}
        print(f"  {rid} L5 KV K_rel={kv_ml['kv_divergence_by_layer']['L5']['k_mean_rel_l2']} "
              f"V_rel={kv_ml['kv_divergence_by_layer']['L5']['v_mean_rel_l2']} "
              f"persist_drift={kv_ml['kv_divergence_by_layer']['L5']['post_step_persist_max_drift']}", flush=True)
        print(f"  {rid} Multilayer forced_clean_digit downstream: "
              f"L3+L4={kv_ml['multilayer_9d_m2']['L3_L4']['forced_clean_digit']['downstream_cascade_pct']}%, "
              f"L4+L5={kv_ml['multilayer_9d_m2']['L4_L5']['forced_clean_digit']['downstream_cascade_pct']}%, "
              f"L3+L4+L5={kv_ml['multilayer_9d_m2']['L3_L4_L5']['forced_clean_digit']['downstream_cascade_pct']}%", flush=True)
        ll_seq = [ll["by_layer"][f"L{i}"]["logit_lens_top1_digit_pct"] for i in range(1, 9)]
        print(f"  {rid} Logit-lens 9d digit top1 (L1..L8): {ll_seq}", flush=True)

    out_path = THIS_DIR / "pareto1k_v3_forensic_controls.json"
    out_obj = {
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "fp64_forensics": fp64_res,
        "per_seed": per_seed,
    }
    out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[v3-forensic] Wrote {out_path} in {out_obj['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
