"""Locked configs, 4-arm ablation definitions, gentle iso-token schedule, and OOD gate."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple
import numpy as np


VOCAB_SIZE = 8192
SEQ_LEN = 512
BATCH_SEQS = 100
TOKENS_PER_STEP = BATCH_SEQS * SEQ_LEN
ROPE_THETA = 10000.0

ABACUS_MAX_POS = 128
ABACUS_TRAIN_MAX_K = 64  # random start offset k ~ UniformInt[0, 64] during training

PREREGISTERED_SEEDS: Tuple[int, ...] = (4201, 4202)
HARD_BUDGET_CAP_USD = 30.00
STAGE0_MAX_BUDGET_USD = 1.50

# PR #8 30M rope_msd baseline (same FineWeb-Edu & WikiText-2 splits, V=8192)
PR8_30M_BASELINE = {
    "fineweb_edu_val_ppl": 23.2462,
    "wikitext2_test_ppl": 33.1313,
    "id_carry_cliff_acc": 99.85,
    "ood_plus1_8d_acc": 0.0,
    "ood_plus2_9d_acc": 0.0,
}

# Preregistered OOD unlock gate thresholds
GATE_UNLOCK_OOD1_MIN = 50.0
GATE_UNLOCK_OOD2_MIN = 20.0
GATE_PARTIAL_OOD1_MIN = 10.0
GATE_MAX_PPL_DEG_PCT = 1.0


@dataclass(frozen=True)
class ArmConfig:
    name: str
    use_abacus: bool
    digit_order: str  # "msd" or "lsd"

    def to_dict(self) -> Dict:
        return asdict(self)


ARMS: Dict[str, ArmConfig] = {
    "rope_msd": ArmConfig("rope_msd", use_abacus=False, digit_order="msd"),
    "abacus_msd": ArmConfig("abacus_msd", use_abacus=True, digit_order="msd"),
    "rope_lsd": ArmConfig("rope_lsd", use_abacus=False, digit_order="lsd"),
    "abacus_lsd": ArmConfig("abacus_lsd", use_abacus=True, digit_order="lsd"),
}
ARM_ORDER: List[str] = ["rope_msd", "abacus_msd", "rope_lsd", "abacus_lsd"]


@dataclass(frozen=True)
class ScaleSpec:
    name: str
    d_model: int
    n_heads: int
    d_ff: int
    n_layers: int
    peak_lr: float
    steps: int
    micro_batch_seqs: int = 100

    @property
    def grad_accum(self) -> int:
        assert BATCH_SEQS % self.micro_batch_seqs == 0
        return BATCH_SEQS // self.micro_batch_seqs

    @property
    def total_tokens(self) -> int:
        return self.steps * TOKENS_PER_STEP


SCALES: Dict[str, ScaleSpec] = {
    "10m": ScaleSpec(
        name="10m",
        d_model=320,
        n_heads=5,
        d_ff=896,
        n_layers=6,
        peak_lr=8.0e-4,
        steps=4880,   # 249.9M tokens
        micro_batch_seqs=100,
    ),
    "30m": ScaleSpec(
        name="30m",
        d_model=512,
        n_heads=8,
        d_ff=1408,
        n_layers=8,
        peak_lr=6.0e-4,
        steps=11720,  # 600.1M tokens
        micro_batch_seqs=100,
    ),
}


def build_ood_schedule(schedule_name: str, total_steps: int) -> np.ndarray:
    """Exact iso-math-token schedule (15.00% math integral) for `uniform` or `gentle_early`.

    - uniform:      15 math / 85 English every step -> mean 15.00%
    - gentle_early: 24 math on [0, 20%), symmetric taper 24->12 on [20%, 30%) (mean 18),
                    12 math on [30%, 100%) -> 0.20*24 + 0.10*18 + 0.70*12 = 15.00% exact!
    """
    if total_steps <= 0 or total_steps % 20 != 0:
        raise ValueError(f"total_steps must be a positive multiple of 20, got {total_steps}")

    if schedule_name == "uniform":
        sched = np.full(total_steps, 15, dtype=np.int32)
    elif schedule_name == "gentle_early":
        hi, lo = 24, 12
        n_high = int(round(total_steps * 0.20))
        n_ramp = int(round(total_steps * 0.10))
        n_low = total_steps - n_high - n_ramp
        assert n_high + n_ramp + n_low == total_steps and n_ramp % 2 == 0
        sched = np.empty(total_steps, dtype=np.int32)
        sched[:n_high] = hi
        sched[n_high + n_ramp :] = lo
        half = n_ramp // 2
        ramp = np.empty(n_ramp, dtype=np.int32)
        for j in range(half):
            frac = (j + 0.5) / n_ramp
            val = int(round(hi - frac * (hi - lo)))
            val = max(lo, min(hi, val))
            ramp[j] = val
            ramp[n_ramp - 1 - j] = (hi + lo) - val
        sched[n_high : n_high + n_ramp] = ramp
    else:
        raise ValueError(f"Unknown schedule_name: {schedule_name!r}")

    assert int(sched.sum()) == 15 * total_steps, f"Schedule integral mismatch: {int(sched.sum())}"
    return sched


def evaluate_ood_gate(
    ood1_acc: float,
    ood2_acc: float,
    rel_ppl_fw_pct: float,
    rel_ppl_wt2_pct: float,
) -> Dict[str, object]:
    """Apply the preregistered Option 1 UNLOCKED_OOD / PARTIAL_OOD / BLOCKED_OOD gate."""
    worst_ppl = max(rel_ppl_fw_pct, rel_ppl_wt2_pct)
    ppl_ok = worst_ppl <= GATE_MAX_PPL_DEG_PCT

    if ppl_ok and ood1_acc >= GATE_UNLOCK_OOD1_MIN and ood2_acc >= GATE_UNLOCK_OOD2_MIN:
        verdict = "UNLOCKED_OOD"
        reason = (
            f"30M winning arm reached {ood1_acc:.2f}% on +1 (8d) OOD (>=50%) and "
            f"{ood2_acc:.2f}% on +2 (9d) OOD (>=20%), up from 0.00% RoPE baseline, "
            f"with worst English PPL delta {worst_ppl:+.2f}% <= +1.0%."
        )
    elif ppl_ok and ood1_acc >= GATE_PARTIAL_OOD1_MIN:
        verdict = "PARTIAL_OOD"
        reason = (
            f"30M winning arm reached {ood1_acc:.2f}% on +1 (8d) OOD (>=10%) and "
            f"{ood2_acc:.2f}% on +2 (9d) OOD with PPL preserved ({worst_ppl:+.2f}% <= +1.0%)."
        )
    else:
        verdict = "BLOCKED_OOD"
        if not ppl_ok:
            reason = f"English PPL degraded by {worst_ppl:+.2f}% (> +1.0% gate)."
        else:
            reason = f"+1 (8d) OOD exact accuracy was {ood1_acc:.2f}% (< 10.0% gate)."

    return {
        "verdict": verdict,
        "reason": reason,
        "ood_plus1_8d_acc": round(float(ood1_acc), 4),
        "ood_plus2_9d_acc": round(float(ood2_acc), 4),
        "rel_ppl_fineweb_pct": round(float(rel_ppl_fw_pct), 4),
        "rel_ppl_wikitext2_pct": round(float(rel_ppl_wt2_pct), 4),
        "worst_ppl_degradation_pct": round(float(worst_ppl), 4),
        "ppl_gate_passed": bool(ppl_ok),
    }
