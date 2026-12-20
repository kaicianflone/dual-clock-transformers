"""Locked configs for Option 1C: Beam Sliding-Window Local RoPE + Global NoPE + SSMax."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple


VOCAB_SIZE = 8192
SEQ_LEN = 512
BATCH_SEQS = 100
TOKENS_PER_STEP = BATCH_SEQS * SEQ_LEN
ROPE_THETA = 10000.0

ABACUS_MAX_POS = 64
ABACUS_TRAIN_MAX_K = 16  # 4x denser updates per slot (0..22 covers up to 23-digit OOD!)
LOCAL_SLIDING_WINDOW = 6  # < 12-token operand-to-answer distance -> blocks global RoPE shortcut!

PREREGISTERED_SEEDS: Tuple[int, ...] = (4201, 4202)
HARD_BUDGET_CAP_USD = 22.00

# Prior baselines on exact same FineWeb-Edu val / WikiText-2 test splits
PR8_30M_ROPE_MSD = {"fw_ppl": 23.2462, "wt2_ppl": 33.1313, "ood1": 0.0, "ood2": 0.0}
PR11_10M_ROPE_REF = {"fw_ppl": 33.89, "wt2_ppl": 52.19}
PR11_30M_HYBRID_FULL_ROPE = {"fw_ppl": 22.845, "wt2_ppl": 32.17, "ood1": 4.70, "ood2": 0.40}


@dataclass(frozen=True)
class BeamArmConfig:
    name: str
    local_rope_layers: int      # 0 for pure NoPE, 2 for Beam local-SW-RoPE + global-NoPE
    sliding_window: int         # 0 = full context, 6 = local sliding window w=6 on RoPE layers
    ssmax_mode: str             # "none", "log", or "root" (applied on global NoPE layers)
    use_abacus: bool

    def to_dict(self) -> Dict:
        return asdict(self)


ARMS: Dict[str, BeamArmConfig] = {
    "nope_ssmax_log": BeamArmConfig(
        "nope_ssmax_log", local_rope_layers=0, sliding_window=0, ssmax_mode="log", use_abacus=False
    ),
    "nope_ssmax_abacus16": BeamArmConfig(
        "nope_ssmax_abacus16", local_rope_layers=0, sliding_window=0, ssmax_mode="log", use_abacus=True
    ),
    "beam_sw6_log_abacus16": BeamArmConfig(
        "beam_sw6_log_abacus16", local_rope_layers=2, sliding_window=LOCAL_SLIDING_WINDOW, ssmax_mode="log", use_abacus=True
    ),
    "beam_sw6_root_abacus16": BeamArmConfig(
        "beam_sw6_root_abacus16", local_rope_layers=2, sliding_window=LOCAL_SLIDING_WINDOW, ssmax_mode="root", use_abacus=True
    ),
}
ARM_ORDER: List[str] = [
    "nope_ssmax_log",
    "nope_ssmax_abacus16",
    "beam_sw6_log_abacus16",
    "beam_sw6_root_abacus16",
]


@dataclass(frozen=True)
class ScaleSpec:
    name: str
    d_model: int
    n_heads: int
    d_ff: int
    n_layers: int
    peak_lr: float
    steps: int


SCALES: Dict[str, ScaleSpec] = {
    "10m": ScaleSpec("10m", d_model=320, n_heads=5, d_ff=896, n_layers=6, peak_lr=8.0e-4, steps=4880),
    "30m": ScaleSpec("30m", d_model=512, n_heads=8, d_ff=1408, n_layers=8, peak_lr=6.0e-4, steps=11720),
}


def evaluate_beam_gate(
    ood1_acc: float,
    ood2_acc: float,
    rel_fw_pct: float,
    rel_wt2_pct: float,
) -> Dict[str, object]:
    worst_ppl = max(rel_fw_pct, rel_wt2_pct)
    ppl_clean = worst_ppl <= 1.0
    if ood1_acc >= 50.0 and ood2_acc >= 20.0 and ppl_clean:
        verdict = "UNLOCKED_OOD_CLEAN"
        reason = (
            f"JACKPOT: 30M achieved {ood1_acc:.2f}% (+1 8d) and {ood2_acc:.2f}% (+2 9d) OOD "
            f"with English PPL delta {worst_ppl:+.2f}% <= +1.0%!"
        )
    elif ood1_acc >= 50.0 and ppl_clean:
        verdict = "UNLOCKED_OOD1_CLEAN"
        reason = (
            f"30M achieved {ood1_acc:.2f}% on +1 (8d) OOD (+2 9d: {ood2_acc:.2f}%) "
            f"with clean English PPL ({worst_ppl:+.2f}% <= +1.0%)!"
        )
    elif ood1_acc >= 50.0:
        verdict = "UNLOCKED_OOD_WITH_PPL_TAX"
        reason = f"30M unlocked +1 OOD ({ood1_acc:.2f}%, +2: {ood2_acc:.2f}%) with PPL delta {worst_ppl:+.2f}%."
    elif ood1_acc >= 10.0 and ppl_clean:
        verdict = "PARTIAL_OOD_CLEAN"
        reason = f"30M reached {ood1_acc:.2f}% (+1 8d) and {ood2_acc:.2f}% (+2 9d) with clean PPL ({worst_ppl:+.2f}%)."
    else:
        verdict = "BLOCKED_OOD"
        reason = f"+1 OOD={ood1_acc:.2f}%, +2 OOD={ood2_acc:.2f}%, worst PPL delta={worst_ppl:+.2f}%."

    return {
        "verdict": verdict,
        "reason": reason,
        "ood_plus1_8d_acc": round(float(ood1_acc), 4),
        "ood_plus2_9d_acc": round(float(ood2_acc), 4),
        "rel_ppl_fineweb_pct": round(float(rel_fw_pct), 4),
        "rel_ppl_wikitext2_pct": round(float(rel_wt2_pct), 4),
        "worst_ppl_degradation_pct": round(float(worst_ppl), 4),
        "ppl_clean_gate_passed": bool(ppl_clean),
    }
