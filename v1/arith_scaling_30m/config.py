"""Locked configurations, parameter ladder, and preregistered decision gate."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple


VOCAB_SIZE = 8192
SEQ_LEN = 512
BATCH_SEQS = 100  # 100 * 512 = 51,200 tokens per optimizer step
TOKENS_PER_STEP = BATCH_SEQS * SEQ_LEN
ROPE_THETA = 10000.0

PREREGISTERED_SEEDS: Tuple[int, ...] = (4201, 4202)
CONDITIONS: Tuple[str, ...] = ("uniform", "early_arith")

# Exact iso-math-token curriculum constants (per batch of 100 sequences):
# uniform:     15 math / 85 english at every step -> mean 15.0%
# early_arith: 45 math on [0, 20%), linear ramp 45->5 on [20%, 30%) (mean 25),
#              5 math on [30%, 100%) -> 0.20*45 + 0.10*25 + 0.70*5 = 15.00% exact!
UNIFORM_MATH_PER_BATCH = 15
EARLY_HIGH_MATH_PER_BATCH = 45
EARLY_LOW_MATH_PER_BATCH = 5
EARLY_HIGH_FRAC = 0.20
EARLY_RAMP_FRAC = 0.10  # transitions from 20% to 30% of steps (centered at 25%)

# Preregistered GO / REVISE / STOP thresholds at 30M
GATE_GO_MIN_DELTA_PP = 5.0
GATE_REVISE_MIN_DELTA_PP = 1.5
GATE_MAX_PPL_DEGRADATION_PCT = 1.0
GATE_PROBE_SHIFT_PP = 3.0

# Budget safety limits (USD)
HARD_BUDGET_CAP_USD = 50.00
TARGET_BUDGET_CAP_USD = 45.00
STAGE0_MAX_BUDGET_USD = 3.00


@dataclass(frozen=True)
class ScaleConfig:
    name: str
    d_model: int
    n_heads: int
    d_ff: int
    n_layers: int
    peak_lr: float
    default_steps: int  # must be divisible by 20 for exact curriculum integral
    micro_batch_seqs: int  # must divide BATCH_SEQS=100

    @property
    def grad_accum(self) -> int:
        assert BATCH_SEQS % self.micro_batch_seqs == 0
        return BATCH_SEQS // self.micro_batch_seqs

    @property
    def total_tokens(self) -> int:
        return self.default_steps * TOKENS_PER_STEP

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["grad_accum"] = self.grad_accum
        d["total_tokens"] = self.total_tokens
        return d


SCALE_CONFIGS: Dict[str, ScaleConfig] = {
    # ~3.05M total params (1.48M non-embedding), ~150.5M tokens/run
    "3m": ScaleConfig(
        name="3m",
        d_model=192,
        n_heads=6,
        d_ff=384,
        n_layers=4,
        peak_lr=1.2e-3,
        default_steps=2940,
        micro_batch_seqs=100,
    ),
    # ~10.24M total params (7.62M non-embedding), ~249.9M tokens/run
    "10m": ScaleConfig(
        name="10m",
        d_model=320,
        n_heads=5,
        d_ff=896,
        n_layers=6,
        peak_lr=8.0e-4,
        default_steps=4880,
        micro_batch_seqs=100,
    ),
    # ~29.89M total params (25.70M non-embedding), 400M-600M tokens/run
    # Default 9,760 steps = 499.7M tokens; Stage 0 locks exact step count (7820 / 9760 / 11720)
    "30m": ScaleConfig(
        name="30m",
        d_model=512,
        n_heads=8,
        d_ff=1408,
        n_layers=8,
        peak_lr=6.0e-4,
        default_steps=9760,
        micro_batch_seqs=100,
    ),
}

SCALE_ORDER: List[str] = ["3m", "10m", "30m"]


def evaluate_preregistered_gate(
    delta_carry_pp: float,
    ci_low_pp: float,
    rel_ppl_fw_pct: float,
    rel_ppl_wt2_pct: float,
    probe_error_shift_pp: float = 0.0,
) -> Dict[str, object]:
    """Apply the locked GO / REVISE / STOP decision rule at 30M."""
    worst_ppl_deg_pct = max(rel_ppl_fw_pct, rel_ppl_wt2_pct)
    ppl_ok = worst_ppl_deg_pct <= GATE_MAX_PPL_DEGRADATION_PCT

    if (
        delta_carry_pp >= GATE_GO_MIN_DELTA_PP
        and ci_low_pp > 0.0
        and ppl_ok
    ):
        verdict = "GO_TO_50M"
        reason = (
            f"30M early_arith beat uniform by +{delta_carry_pp:.2f} pp "
            f"(95% CI low +{ci_low_pp:.2f} pp > 0) with worst PPL delta "
            f"{worst_ppl_deg_pct:+.2f}% <= +{GATE_MAX_PPL_DEGRADATION_PCT:.1f}%."
        )
    elif ppl_ok and (
        delta_carry_pp >= GATE_REVISE_MIN_DELTA_PP
        or probe_error_shift_pp >= GATE_PROBE_SHIFT_PP
    ):
        verdict = "REVISE_SCHEDULE"
        reason = (
            f"PPL preserved ({worst_ppl_deg_pct:+.2f}% <= +1.0%) with intermediate "
            f"carry-cliff gain ({delta_carry_pp:+.2f} pp, CI low {ci_low_pp:+.2f} pp) "
            f"or pre-FFN linear-probe shift ({probe_error_shift_pp:+.2f} pp)."
        )
    else:
        verdict = "STOP_AT_30M"
        if not ppl_ok:
            reason = (
                f"Language PPL degraded by {worst_ppl_deg_pct:+.2f}% "
                f"(exceeds +{GATE_MAX_PPL_DEGRADATION_PCT:.1f}% gate)."
            )
        else:
            reason = (
                f"Capacity washed out curriculum gap at 30M "
                f"(delta {delta_carry_pp:+.2f} pp < +{GATE_REVISE_MIN_DELTA_PP:.1f} pp)."
            )

    return {
        "verdict": verdict,
        "reason": reason,
        "delta_carry_pp": float(delta_carry_pp),
        "ci_low_pp": float(ci_low_pp),
        "rel_ppl_fineweb_pct": float(rel_ppl_fw_pct),
        "rel_ppl_wikitext2_pct": float(rel_ppl_wt2_pct),
        "worst_ppl_degradation_pct": float(worst_ppl_deg_pct),
        "probe_error_shift_pp": float(probe_error_shift_pp),
        "ppl_gate_passed": bool(ppl_ok),
    }
