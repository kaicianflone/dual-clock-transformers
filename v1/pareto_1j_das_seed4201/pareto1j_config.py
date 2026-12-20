"""Preregistered configuration & run manifest for Option 1J (TF/AR Exact Reconciliation, Seed 4201 Factorial Decomposition, DAS Learned Low-Rank Cross-Operand Carry Transplantation, 10-Seed D4H Replication & Explicit Task Routing)."""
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
DAS_RANKS: Tuple[int, ...] = (1, 2, 4, 8, 16)
ROUTE_TAG = "[CALC] "

PR8_30M_ROPE_MSD = {"fw_ppl": 23.2471, "wt2_ppl": 33.1329}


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
class Option1JRunSpec:
    run_id: str
    group: str          # "d4h_10seed", "seed4201_decomp", "d4h_routed"
    init_seed: int
    data_seed: int
    k_seed: int
    routed: bool
    n_text_rope_layers: int = 2
    n_digit_rope_heads: int = 4
    isolate_digit_rope_heads: bool = True
    train_random_k_max: int = 24
    digit_rope_theta: float = DIGIT_ROPE_THETA
    use_fourier_ring_abacus: bool = True
    fourier_period_m: int = 24


def build_option1j_runs() -> List[Option1JRunSpec]:
    """Exact 16-run Option 1J manifest (8 runs per H100 GPU = 100% load balanced):
      - 10 runs: 30m_D4H_proc_fc seeds 4201..4210 (Priority 5 10-seed replication; 4201 & 4202 double as Priority 2 corners!)
      -  3 runs: Seed 4201 3-factor decomposition (init-only, data-only, k-only vs 4202 baseline -> Priority 2!)
      -  3 runs: Explicit [CALC] arithmetic task routing seeds 4201..4203 (Priority 6!)
    """
    runs: List[Option1JRunSpec] = []
    for s in range(4201, 4211):
        runs.append(Option1JRunSpec(
            run_id=f"30m_D4H_s{s}",
            group="d4h_10seed",
            init_seed=s,
            data_seed=s,
            k_seed=s,
            routed=False,
        ))
    # Priority 2: Decoupled 3-factor Seed 4201 decomposition (against 4202 baseline)
    runs.append(Option1JRunSpec("30m_decomp_init4201", "seed4201_decomp", init_seed=4201, data_seed=4202, k_seed=4202, routed=False))
    runs.append(Option1JRunSpec("30m_decomp_data4201", "seed4201_decomp", init_seed=4202, data_seed=4201, k_seed=4202, routed=False))
    runs.append(Option1JRunSpec("30m_decomp_k4201",    "seed4201_decomp", init_seed=4202, data_seed=4202, k_seed=4201, routed=False))
    # Priority 6: Explicit [CALC] arithmetic task routing (3 paired seeds 4201..4203)
    for s in (4201, 4202, 4203):
        runs.append(Option1JRunSpec(
            run_id=f"30m_D4H_routed_s{s}",
            group="d4h_routed",
            init_seed=s,
            data_seed=s,
            k_seed=s,
            routed=True,
        ))
    return runs


OPTION1J_RUNS: List[Option1JRunSpec] = build_option1j_runs()
OPTION1J_BY_ID: Dict[str, Option1JRunSpec] = {r.run_id: r for r in OPTION1J_RUNS}


def evaluate_option1j_milestones(
    max_tf_eos_vs_ar_gap_pp: float,
    best_das_xop_flip_9d: float,
    best_das_xop_rand_ctrl_9d: float,
    d4h_10seed_mean_8d: float,
    d4h_10seed_mean_9d: float,
    d4h_10seed_mean_10d: float,
    routed_ufmt_plus: float,
    routed_ufmt_full: float,
    routed_fw_ppl: float,
) -> Dict[str, object]:
    checks = {
        "tf_with_eos_equals_ar_0pp": max_tf_eos_vs_ar_gap_pp <= 0.01,
        "das_cross_operand_carry_flip_ge_60pct": best_das_xop_flip_9d >= 60.0,
        "das_cross_operand_margin_ge_50pp": (best_das_xop_flip_9d - best_das_xop_rand_ctrl_9d) >= 50.0,
        "d4h_10seed_mean_8d_ge_92pct": d4h_10seed_mean_8d >= 92.0,
        "d4h_10seed_mean_9d_ge_75pct": d4h_10seed_mean_9d >= 75.0,
        "d4h_10seed_mean_10d_ge_60pct": d4h_10seed_mean_10d >= 60.0,
        "routed_unseen_fmt_plus_ge_80pct": routed_ufmt_plus >= 80.0,
        "routed_unseen_fmt_full_ge_50pct": routed_ufmt_full >= 50.0,
        "routed_fw_ppl_le_23p25": routed_fw_ppl <= 23.25,
    }
    n_pass = sum(int(v) for v in checks.values())
    if n_pass >= 7 and checks["tf_with_eos_equals_ar_0pp"] and checks["das_cross_operand_carry_flip_ge_60pct"]:
        verdict = "OPTION_1J_CAUSAL_AND_ROUTING_BREAKTHROUGH"
    elif checks["tf_with_eos_equals_ar_0pp"] and checks["das_cross_operand_carry_flip_ge_60pct"]:
        verdict = "CAUSAL_CARRY_TRANSPLANT_PROVEN_RELIABILITY_MEASURED"
    else:
        verdict = "OPTION_1J_DIAGNOSTIC_REVISE"
    return {"verdict": verdict, "n_passed": n_pass, "n_total": len(checks), "checks": checks}
