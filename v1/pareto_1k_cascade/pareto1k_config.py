"""Preregistered configuration & run manifest for Option 1K-Lite:
  1. Multi-Column Causal Carry Cascade (m in {0, 1, 2, 3, 4} columns, bidirectional 0->1 & 1->0)
     with 3-way propagation dissociation (DAS AR vs Forced-Output-Digit vs DAS+Forced-Clean-Digit)
     + Non-Carry Specificity (m=0) + Same-Carry Negative Control + Random Orthogonal Control.
  2. Matched 30M Full-RoPE + LSD Control (3 paired seeds: 4201, 4208, 4209) vs 30M Dual-Clock D4H
     on identical 600M-token `proc_fc` shards and identical frozen-6d DAS mechanistic suite.
  3. Full Layer Sweep (L1..L8) & Multi-Length Frozen-6d DAS Transfer (6d -> 8d, 9d, 10d, 12d, 16d),
     stratified by horizon (j <= 5 vs j >= 6).
  4. Local checkpoint sync of all 3 30M D4H models (`s4201, s4208, s4209`) for open-weight release.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

VOCAB_SIZE = 8192
SEQ_LEN = 512
BATCH_SIZE = 100
TOKENS_PER_STEP = SEQ_LEN * BATCH_SIZE  # 51,200
MATH_FRACTION = 0.15

DIGIT_ROPE_THETA = 250.0
EVAL_SHIFT_KS: Tuple[int, ...] = (0, 17, 53, 137)
DAS_RANKS_SWEEP: Tuple[int, ...] = (1, 2, 4, 8)
CASCADE_RANKS: Tuple[int, ...] = (1, 4, 8)
CASCADE_LENGTHS_BY_ND: Dict[int, Tuple[int, ...]] = {
    6: (0, 1, 2, 3),
    9: (0, 1, 2, 3, 4),
    12: (0, 1, 2, 3, 4),
    16: (0, 1, 2, 3),
}
TRANSFER_LENGTHS: Tuple[int, ...] = (6, 8, 9, 10, 12, 16)

PR8_30M_ROPE_MSD = {"fw_ppl": 23.2471, "wt2_ppl": 33.1329}
PAIRED_SEEDS: Tuple[int, ...] = (4201, 4208, 4209)


@dataclass(frozen=True)
class ScaleSpec:
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    d_ff: int
    peak_lr: float
    train_tokens: int

    @property
    def steps(self) -> int:
        return self.train_tokens // TOKENS_PER_STEP


SCALE_30M = ScaleSpec("30m", 8, 512, 8, 1408, 6e-4, 600_000_000)


@dataclass(frozen=True)
class Option1KRunSpec:
    run_id: str
    arch_mode: str       # "d4h" | "full_rope"
    group: str           # "d4h_paired" | "full_rope_paired"
    init_seed: int
    data_seed: int
    k_seed: int
    save_checkpoint_for_sync: bool
    n_text_rope_layers: int = 2
    n_digit_rope_heads: int = 4
    isolate_digit_rope_heads: bool = True
    train_random_k_max: int = 24
    digit_rope_theta: float = DIGIT_ROPE_THETA
    use_fourier_ring_abacus: bool = True
    fourier_period_m: int = 24
    use_ssmax: bool = True


def build_option1k_runs() -> List[Option1KRunSpec]:
    """Exact 6-run Option 1K-Lite manifest (3 runs per H100 GPU = 100% load balanced):
      - 3 paired 30M D4H runs (`4201`: distributed r=8, `4208`: best 12d/16d AR, `4209`: pure r=1 1D carry axis)
      - 3 matched 30M Full-RoPE + LSD controls (`4201`, `4208`, `4209`) on identical 600M-token `proc_fc` shard
    Interleaved order so each H100 runs equal D4H + Full-RoPE work.
    """
    runs: List[Option1KRunSpec] = []
    for s in PAIRED_SEEDS:
        runs.append(Option1KRunSpec(
            run_id=f"30m_D4H_s{s}",
            arch_mode="d4h",
            group="d4h_paired",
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
            use_ssmax=True,
        ))
        runs.append(Option1KRunSpec(
            run_id=f"30m_FullRoPE_s{s}",
            arch_mode="full_rope",
            group="full_rope_paired",
            init_seed=s,
            data_seed=s,
            k_seed=s,
            save_checkpoint_for_sync=False,
            n_text_rope_layers=8,
            n_digit_rope_heads=0,
            isolate_digit_rope_heads=False,
            train_random_k_max=0,
            digit_rope_theta=10000.0,
            use_fourier_ring_abacus=False,
            fourier_period_m=24,
            use_ssmax=False,
        ))
    return runs


OPTION1K_RUNS: List[Option1KRunSpec] = build_option1k_runs()
OPTION1K_BY_ID: Dict[str, Option1KRunSpec] = {r.run_id: r for r in OPTION1K_RUNS}


def evaluate_option1k_milestones(
    d4h_9d_cascade_m2: float,
    d4h_9d_cascade_m3: float,
    d4h_9d_spec_m0_given_col0: float,
    d4h_9d_same_carry_flip: float,
    d4h_9d_rand_ctrl_cascade: float,
    d4h_9d_das_j_ge_6: float,
    fullrope_9d_das_j_ge_6: float,
    d4h_12d_frozen_das: float,
    d4h_fw_ppl: float,
    fullrope_fw_ppl: float,
) -> Dict[str, object]:
    checks = {
        "d4h_9d_cascade_m2_ge_60pct": d4h_9d_cascade_m2 >= 60.0,
        "d4h_9d_cascade_m3_ge_50pct": d4h_9d_cascade_m3 >= 50.0,
        "d4h_9d_specificity_m0_ge_90pct": d4h_9d_spec_m0_given_col0 >= 90.0,
        "d4h_9d_same_carry_ctrl_le_5pct": d4h_9d_same_carry_flip <= 5.0,
        "d4h_9d_rand_ctrl_le_5pct": d4h_9d_rand_ctrl_cascade <= 5.0,
        "d4h_vs_fullrope_9d_jge6_gap_ge_50pp": (d4h_9d_das_j_ge_6 - fullrope_9d_das_j_ge_6) >= 50.0,
        "d4h_12d_frozen_das_ge_60pct": d4h_12d_frozen_das >= 60.0,
        "d4h_fw_ppl_no_tax_vs_fullrope": d4h_fw_ppl <= (fullrope_fw_ppl * 1.005),
    }
    n_pass = sum(int(v) for v in checks.values())
    core_pass = (
        checks["d4h_9d_cascade_m2_ge_60pct"]
        and checks["d4h_9d_specificity_m0_ge_90pct"]
        and checks["d4h_9d_same_carry_ctrl_le_5pct"]
        and checks["d4h_vs_fullrope_9d_jge6_gap_ge_50pp"]
    )
    if n_pass >= 7 and core_pass:
        verdict = "OPTION_1K_CAUSAL_CASCADE_AND_ARCH_CONTRAST_PROVEN"
    elif core_pass:
        verdict = "OPTION_1K_CORE_CAUSAL_CASCADE_PROVEN"
    else:
        verdict = "OPTION_1K_DIAGNOSTIC_REVISE"
    return {"verdict": verdict, "n_passed": n_pass, "n_total": len(checks), "checks": checks}
