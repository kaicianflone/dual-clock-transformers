"""Locked configurations for Option 1B (NoPE + Abacus + EOS Doc-Masking)."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple


VOCAB_SIZE = 8192
SEQ_LEN = 512
BATCH_SEQS = 100
TOKENS_PER_STEP = BATCH_SEQS * SEQ_LEN
ROPE_THETA = 10000.0

ABACUS_MAX_POS = 128
ABACUS_TRAIN_MAX_K = 64

PREREGISTERED_SEEDS: Tuple[int, ...] = (4201, 4202)
HARD_BUDGET_CAP_USD = 25.00
STAGE0_MAX_BUDGET_USD = 1.00

PR8_30M_BASELINE = {
    "fineweb_edu_val_ppl": 23.2462,
    "wikitext2_test_ppl": 33.1313,
    "id_carry_cliff_acc": 99.85,
    "ood_plus1_8d_acc": 0.0,
    "ood_plus2_9d_acc": 0.0,
}

PR9_30M_ROPE_ABACUS_LSD = {
    "fineweb_edu_val_ppl": 23.1032,
    "wikitext2_test_ppl": 32.9687,
    "id_carry_cliff_acc": 99.9667,
    "ood_plus1_8d_acc": 0.10,
    "ood_plus2_9d_acc": 0.0,
}


@dataclass(frozen=True)
class NoPEArmConfig:
    name: str
    rope_layers: str  # "all", "none", or "first2"
    use_abacus: bool

    def layer_uses_rope(self, layer_idx_zero_based: int) -> bool:
        if self.rope_layers == "all":
            return True
        if self.rope_layers == "none":
            return False
        if self.rope_layers == "first2":
            return layer_idx_zero_based < 2
        raise ValueError(f"Unknown rope_layers: {self.rope_layers}")

    def to_dict(self) -> Dict:
        return asdict(self)


ARMS: Dict[str, NoPEArmConfig] = {
    "rope_abacus_docmask": NoPEArmConfig("rope_abacus_docmask", rope_layers="all", use_abacus=True),
    "nope_only": NoPEArmConfig("nope_only", rope_layers="none", use_abacus=False),
    "nope_abacus": NoPEArmConfig("nope_abacus", rope_layers="none", use_abacus=True),
    "hybrid_rope2_nope_abacus": NoPEArmConfig("hybrid_rope2_nope_abacus", rope_layers="first2", use_abacus=True),
}
ARM_ORDER: List[str] = [
    "rope_abacus_docmask",
    "nope_only",
    "nope_abacus",
    "hybrid_rope2_nope_abacus",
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
    micro_batch_seqs: int = 100

    @property
    def total_tokens(self) -> int:
        return self.steps * TOKENS_PER_STEP


SCALES: Dict[str, ScaleSpec] = {
    "10m": ScaleSpec("10m", d_model=320, n_heads=5, d_ff=896, n_layers=6, peak_lr=8.0e-4, steps=4880),
    "30m": ScaleSpec("30m", d_model=512, n_heads=8, d_ff=1408, n_layers=8, peak_lr=6.0e-4, steps=11720),
}


def evaluate_nope_gate(
    ood1_acc: float,
    ood2_acc: float,
    rel_ppl_fw_pct: float,
    rel_ppl_wt2_pct: float,
) -> Dict[str, object]:
    worst_ppl = max(rel_ppl_fw_pct, rel_ppl_wt2_pct)
    ppl_clean = worst_ppl <= 1.0
    if ood1_acc >= 50.0 and ood2_acc >= 20.0 and ppl_clean:
        verdict = "UNLOCKED_OOD_CLEAN"
        reason = (
            f"30M winning arm achieved {ood1_acc:.2f}% on +1 (8d) OOD and {ood2_acc:.2f}% on +2 (9d) OOD "
            f"(up from 0.00% RoPE baseline) with worst English PPL delta {worst_ppl:+.2f}% <= +1.0%!"
        )
    elif ood1_acc >= 50.0 and ood2_acc >= 20.0:
        verdict = "UNLOCKED_OOD_WITH_PPL_TAX"
        reason = (
            f"30M winning arm UNLOCKED OOD ({ood1_acc:.2f}% on +1 8d, {ood2_acc:.2f}% on +2 9d), "
            f"with English PPL delta {worst_ppl:+.2f}% (> +1.0% clean gate)."
        )
    elif ood1_acc >= 10.0:
        verdict = "PARTIAL_OOD"
        reason = f"+1 (8d) OOD reached {ood1_acc:.2f}% (+2 9d: {ood2_acc:.2f}%, worst PPL delta {worst_ppl:+.2f}%)."
    else:
        verdict = "BLOCKED_OOD"
        reason = f"+1 (8d) OOD remained {ood1_acc:.2f}% (< 10.0% gate; worst PPL delta {worst_ppl:+.2f}%)."

    return {
        "verdict": verdict,
        "reason": reason,
        "ood_plus1_8d_acc": round(float(ood1_acc), 4),
        "ood_plus2_9d_acc": round(float(ood2_acc), 4),
        "rel_ppl_fineweb_pct": round(float(rel_ppl_fw_pct), 4),
        "rel_ppl_wikitext2_pct": round(float(rel_ppl_wt2_pct), 4),
        "worst_ppl_degradation_pct": round(float(worst_ppl), 4),
        "ppl_clean_gate_passed": bool(ppl_clean),
    }
