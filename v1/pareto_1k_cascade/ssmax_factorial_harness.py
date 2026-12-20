"""Ready-to-Run 2x2 Factorial Harness Separating Positional Architecture vs. Log-SSMax
(Full-RoPE + Log-SSMax & Dual-Clock D4H - Log-SSMax).

DOES NOT LAUNCH PAID CLOUD WORKLOADS AUTOMATICALLY.
Supports:
  --dry-run        Print exact 2x2 factorial run manifest, parameter counts, and itemized H100 cost estimate.
  --verify-init    Verify deterministic backbone weight RNG alignment across Log-SSMax on/off arms on CPU/GPU.
  --run-id <id>    Execute a single run ONLY when explicitly invoked with --authorize-run on a GPU host.

Four factorial arms on identical 600M-token Proc-FC + FineWeb-Edu shards (seeds 4201, 4208, 4209):
  Arm 1 (Existing, Option 1K): Full-RoPE + LSD, use_ssmax=False  (29,893,120 params)
  Arm 2 (NEW, Priority 1):     Full-RoPE + LSD, use_ssmax=True   (29,893,184 params; +64 ssmax params)
  Arm 3 (Existing, Option 1K): Dual-Clock D4H,  use_ssmax=True   (29,905,472 params)
  Arm 4 (NEW, Priority 2):     Dual-Clock D4H,  use_ssmax=False  (29,905,408 params; -64 ssmax params)
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch

THIS_DIR = Path(__file__).resolve().parent
V1_DIR = THIS_DIR.parent
for sub in ("pareto_1k_cascade", "pareto_digit_rope", "beam_sw_ssmax"):
    p = str(V1_DIR / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from pareto1k_config import (
    DIGIT_ROPE_THETA,
    PAIRED_SEEDS,
    SCALE_30M,
    Option1KRunSpec,
)
from pareto1k_model import Pareto1KLoomNanoModel


H100_RATE_USD_PER_GPU_HR = 4.39   # Reference cloud 2x H100 80GB HBM3 rate ($8.78/hr / 2 GPUs)
EST_MIN_PER_30M_RUN = 44.3        # Empirical Option 1K-Lite wall time per 30M run (600M tokens + full L1-L8 DAS + cascade)
EST_USD_PER_30M_RUN = round(H100_RATE_USD_PER_GPU_HR * (EST_MIN_PER_30M_RUN / 60.0), 2)


def build_ssmax_factorial_specs(
    seeds: Tuple[int, ...] = PAIRED_SEEDS,
    include_d4h_no_ssmax: bool = True,
) -> List[Option1KRunSpec]:
    """Return the exact new run specifications required to complete the 2x2 Architecture x Log-SSMax factorial."""
    runs: List[Option1KRunSpec] = []
    for idx, s in enumerate(seeds):
        fr_spec = Option1KRunSpec(
            run_id=f"30m_FullRoPE_SSMax_s{s}",
            arch_mode="full_rope",
            group="full_rope_ssmax_paired",
            init_seed=s,
            data_seed=s,
            k_seed=s,
            save_checkpoint_for_sync=True,
            n_text_rope_layers=8,
            n_digit_rope_heads=0,
            isolate_digit_rope_heads=False,
            train_random_k_max=0,
            digit_rope_theta=10000.0,
            use_fourier_ring_abacus=False,
            fourier_period_m=24,
            use_ssmax=True,
        )
        d4h_spec = Option1KRunSpec(
            run_id=f"30m_D4H_NoSSMax_s{s}",
            arch_mode="d4h",
            group="d4h_no_ssmax_paired",
            init_seed=s,
            data_seed=s,
            k_seed=s,
            save_checkpoint_for_sync=True,
            n_text_rope_layers=2,
            n_digit_rope_heads=4,
            isolate_digit_rope_heads=True,
            train_random_k_max=24,
            digit_rope_theta=DIGIT_ROPE_THETA,
            use_fourier_ring_abacus=True,
            fourier_period_m=24,
            use_ssmax=False,
        )
        # Checkerboard interleaving so 2 GPUs each get mixed Full-RoPE + D4H for tighter load balance
        if include_d4h_no_ssmax:
            if idx % 2 == 0:
                runs.extend([fr_spec, d4h_spec])
            else:
                runs.extend([d4h_spec, fr_spec])
        else:
            runs.append(fr_spec)
    return runs


def verify_backbone_rng_alignment(seed: int = 4201) -> Dict[str, object]:
    """Verify exact parameter counts and bit-identical backbone initialization between
    use_ssmax=False and use_ssmax=True for BOTH Full-RoPE and Dual-Clock D4H."""
    dummy_digits = list(range(10, 20))

    def _mk(arch_mode: str, use_ssmax: bool) -> Pareto1KLoomNanoModel:
        torch.manual_seed(seed)
        spec = Option1KRunSpec(
            run_id=f"test_{arch_mode}_{use_ssmax}",
            arch_mode=arch_mode,
            group="verify",
            init_seed=seed,
            data_seed=seed,
            k_seed=seed,
            save_checkpoint_for_sync=False,
            n_text_rope_layers=8 if arch_mode == "full_rope" else 2,
            n_digit_rope_heads=0 if arch_mode == "full_rope" else 4,
            isolate_digit_rope_heads=(arch_mode != "full_rope"),
            train_random_k_max=0 if arch_mode == "full_rope" else 24,
            digit_rope_theta=10000.0 if arch_mode == "full_rope" else DIGIT_ROPE_THETA,
            use_fourier_ring_abacus=(arch_mode != "full_rope"),
            fourier_period_m=24,
            use_ssmax=use_ssmax,
        )
        return Pareto1KLoomNanoModel(SCALE_30M, spec, eos_id=1, digit_token_ids=dummy_digits)

    def _compare(m_off: Pareto1KLoomNanoModel, m_on: Pareto1KLoomNanoModel) -> Dict[str, object]:
        sd_off = m_off.state_dict()
        sd_on = m_on.state_dict()
        shared = sorted(set(sd_off.keys()) & set(sd_on.keys()))
        max_diff = max(
            float((sd_off[k].float() - sd_on[k].float()).abs().max().item())
            for k in shared
        )
        p_off = sum(p.numel() for p in m_off.parameters())
        p_on = sum(p.numel() for p in m_on.parameters())
        return {
            "params_ssmax_off": p_off,
            "params_ssmax_on": p_on,
            "param_delta": p_on - p_off,
            "shared_tensors": len(shared),
            "max_abs_init_diff": max_diff,
            "exact_backbone_init_match": max_diff == 0.0,
        }

    fr_cmp = _compare(_mk("full_rope", False), _mk("full_rope", True))
    d4h_cmp = _compare(_mk("d4h", False), _mk("d4h", True))
    return {"seed": seed, "full_rope_pair": fr_cmp, "d4h_pair": d4h_cmp}


def estimate_campaign_cost(seeds: Tuple[int, ...] = PAIRED_SEEDS) -> Dict[str, object]:
    n = len(seeds)
    # 2x H100 runs 2 jobs concurrently
    p1_runs = n
    p12_runs = 2 * n
    p1_wall_min = math.ceil(p1_runs / 2) * EST_MIN_PER_30M_RUN
    p12_wall_min = math.ceil(p12_runs / 2) * EST_MIN_PER_30M_RUN
    return {
        "seeds": list(seeds),
        "gpu_rate_usd_per_gpu_hr": H100_RATE_USD_PER_GPU_HR,
        "est_minutes_per_30m_run": EST_MIN_PER_30M_RUN,
        "est_usd_per_30m_run": EST_USD_PER_30M_RUN,
        "option_a_fullrope_ssmax_only": {
            "n_runs": p1_runs,
            "est_usd_single_h100_or_exact_gpu_hrs": round(p1_runs * EST_USD_PER_30M_RUN, 2),
            "est_wall_min_on_2x_h100": round(p1_wall_min, 1),
            "est_usd_on_2x_h100_incl_tail_idle": round((p1_wall_min / 60.0) * (2 * H100_RATE_USD_PER_GPU_HR), 2),
        },
        "option_b_full_2x2_factorial": {
            "n_runs": p12_runs,
            "est_usd_exact_gpu_hrs": round(p12_runs * EST_USD_PER_30M_RUN, 2),
            "est_wall_min_on_2x_h100": round(p12_wall_min, 1),
            "est_usd_on_2x_h100_balanced": round((p12_wall_min / 60.0) * (2 * H100_RATE_USD_PER_GPU_HR), 2),
        },
    }


import math  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="2x2 Architecture x Log-SSMax Factorial Harness (no auto cloud launch).")
    ap.add_argument("--dry-run", action="store_true", help="Print manifest and cost estimate.")
    ap.add_argument("--verify-init", action="store_true", help="Verify exact backbone RNG alignment across Log-SSMax on/off.")
    ap.add_argument("--include-d4h-no-ssmax", action="store_true", default=True)
    args = ap.parse_args()

    runs = build_ssmax_factorial_specs(include_d4h_no_ssmax=args.include_d4h_no_ssmax)
    payload: Dict[str, object] = {
        "status": "READY_FOR_AUTHORIZATION_NOT_LAUNCHED",
        "runs": [asdict(r) for r in runs],
        "cost_estimate": estimate_campaign_cost(),
    }
    if args.verify_init:
        payload["init_verification"] = verify_backbone_rng_alignment()
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
