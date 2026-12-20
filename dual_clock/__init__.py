"""Dual-Clock Transformers (Dual-Clock-D4H-30M) standalone Python API facade.

Copyright 2026 Kai Cianflone. Licensed under Apache-2.0 (see LICENSE).
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_P1K_DIR = _REPO_ROOT / "v1" / "pareto_1k_cascade"
if str(_P1K_DIR) not in sys.path:
    sys.path.insert(0, str(_P1K_DIR))

from pareto1k_config import (  # noqa: E402
    OPTION1K_BY_ID,
    OPTION1K_RUNS,
    SCALE_30M,
    SEQ_LEN,
    VOCAB_SIZE,
    Option1KRunSpec as DualClockConfig,
    ScaleSpec,
)
from pareto1k_model import (  # noqa: E402
    Pareto1KLoomNanoModel as DualClockModel,
    causal_digit_run_zero_based,
    model_fingerprint,
)
from ssmax_factorial_harness import build_ssmax_factorial_specs  # noqa: E402

__version__ = "1.0.0"
__all__ = [
    "DualClockConfig",
    "DualClockModel",
    "OPTION1K_BY_ID",
    "OPTION1K_RUNS",
    "SCALE_30M",
    "SEQ_LEN",
    "ScaleSpec",
    "VOCAB_SIZE",
    "build_ssmax_factorial_specs",
    "causal_digit_run_zero_based",
    "model_fingerprint",
]
