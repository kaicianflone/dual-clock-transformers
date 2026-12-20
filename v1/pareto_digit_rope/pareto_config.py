"""Preregistered configuration & gate rules for Option 1D (Pareto Closure: Digit-Masked RoPE vs 1L w=2 SW-RoPE)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

VOCAB_SIZE = 8192
SEQ_LEN = 512
BATCH_SIZE = 100
TOKENS_PER_STEP = SEQ_LEN * BATCH_SIZE  # 51,200
MATH_FRACTION = 0.15
PREREGISTERED_SEEDS: Tuple[int, ...] = (4201, 4202)
ABACUS_TRAIN_MAX_K = 16

# Historical baselines for exact Pareto tracking
PR8_30M_ROPE_MSD = {"fw_ppl": 23.2471, "wt2_ppl": 33.1329, "ood1": 0.0, "ood2": 0.0}
PR11_10M_ROPE_REF = {"fw_ppl": 33.892, "wt2_ppl": 52.192, "ood1": 0.60, "ood2": 0.0}
PR11_30M_HYBRID = {"fw_ppl": 22.847, "wt2_ppl": 32.172, "ood1": 4.70, "ood2": 0.40}
PR14_30M_NOPE_SSMAX = {"fw_ppl": 25.141, "wt2_ppl": 35.530, "ood1": 98.30, "ood2": 70.30}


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


SCALE_SPECS: Dict[str, ScaleSpec] = {
    "10m": ScaleSpec("10m", 6, 320, 5, 896, 8e-4, 250_000_000),
    "30m": ScaleSpec("30m", 8, 512, 8, 1408, 6e-4, 600_000_000),
}


@dataclass(frozen=True)
class ParetoArmSpec:
    name: str
    mode: str                 # "digit_masked_rope2" | "sw1_w2_rope"
    n_rope_layers: int        # 2 for digit_masked_rope2, 1 for sw1_w2_rope
    sw_window: int            # 0 = full doc context, 2 = ultra-local bigram window
    digit_mask_rope: bool     # True = zero RoPE rotation + frozen RoPE clock on digit tokens 0-9
    use_ssmax_all_layers: bool
    use_abacus: bool
    abacus_train_max_k: int
    description: str


PARETO_ARMS: Dict[str, ParetoArmSpec] = {
    "digit_masked_rope2_ssmax_abacus16": ParetoArmSpec(
        name="digit_masked_rope2_ssmax_abacus16",
        mode="digit_masked_rope2",
        n_rope_layers=2,
        sw_window=0,
        digit_mask_rope=True,
        use_ssmax_all_layers=True,
        use_abacus=True,
        abacus_train_max_k=ABACUS_TRAIN_MAX_K,
        description="L1-L2 Digit-Masked RoPE (frozen clock + identity rotation on digits 0-9) + Global NoPE/Log-SSMax + Dense Abacus16",
    ),
    "sw1_w2_rope_ssmax_abacus16": ParetoArmSpec(
        name="sw1_w2_rope_ssmax_abacus16",
        mode="sw1_w2_rope",
        n_rope_layers=1,
        sw_window=2,
        digit_mask_rope=False,
        use_ssmax_all_layers=True,
        use_abacus=True,
        abacus_train_max_k=ABACUS_TRAIN_MAX_K,
        description="L1 Ultra-Local Bigram SW-RoPE (w=2, 1L) + L2..N Global NoPE/Log-SSMax + Dense Abacus16 (modality-agnostic)",
    ),
    "sw1_w2_rope_ssmax_no_abacus": ParetoArmSpec(
        name="sw1_w2_rope_ssmax_no_abacus",
        mode="sw1_w2_rope",
        n_rope_layers=1,
        sw_window=2,
        digit_mask_rope=False,
        use_ssmax_all_layers=True,
        use_abacus=False,
        abacus_train_max_k=0,
        description="Clean Control: L1 Ultra-Local Bigram SW-RoPE (w=2, 1L) + L2..N Global NoPE/Log-SSMax with Abacus explicitly DISABLED",
    ),
}

ARM_ORDER: Tuple[str, ...] = (
    "digit_masked_rope2_ssmax_abacus16",
    "sw1_w2_rope_ssmax_abacus16",
    "sw1_w2_rope_ssmax_no_abacus",
)


def evaluate_pareto_gate(
    ood1_acc: float,
    ood2_acc: float,
    rel_fw_ppl_pct: float,
    rel_wt2_ppl_pct: float,
) -> Dict[str, object]:
    """Preregistered Option 1D Pareto-Closure Gate against 30M PR #8 baseline."""
    worst_ppl_delta = max(rel_fw_ppl_pct, rel_wt2_ppl_pct)
    if ood1_acc >= 90.0 and ood2_acc >= 50.0 and worst_ppl_delta <= 1.0:
        verdict = "PARETO_CLOSED"
        reason = (
            f"30M closed the Pareto frontier: +1 OOD={ood1_acc:.2f}% (>=90%), "
            f"+2 OOD={ood2_acc:.2f}% (>=50%), worst PPL delta={worst_ppl_delta:+.2f}% (<=+1.0%)."
        )
    elif ood1_acc >= 50.0 and worst_ppl_delta <= 3.0:
        verdict = "PARTIAL_PARETO_GAIN"
        reason = (
            f"30M strictly dominated prior frontier: +1 OOD={ood1_acc:.2f}% (>=50%), "
            f"+2 OOD={ood2_acc:.2f}%, worst PPL delta={worst_ppl_delta:+.2f}% (<=+3.0%)."
        )
    elif ood1_acc >= 50.0:
        verdict = "UNLOCKED_OOD_WITH_PPL_TAX"
        reason = f"30M unlocked OOD (+1={ood1_acc:.2f}%, +2={ood2_acc:.2f}%) but worst PPL delta={worst_ppl_delta:+.2f}% (>+3.0%)."
    else:
        verdict = "PARETO_TRADE_OFF_PERSISTS"
        reason = f"30M did not clear +50% +1 OOD ({ood1_acc:.2f}%) with PPL delta {worst_ppl_delta:+.2f}%."
    return {
        "verdict": verdict,
        "reason": reason,
        "ood1_acc": round(ood1_acc, 4),
        "ood2_acc": round(ood2_acc, 4),
        "rel_fw_ppl_pct": round(rel_fw_ppl_pct, 4),
        "rel_wt2_ppl_pct": round(rel_wt2_ppl_pct, 4),
    }
