"""Unit tests for the 2x2 Architecture x Log-SSMax factorial harness ($0 local CPU verification)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
PARENT_DIR = THIS_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from ssmax_factorial_harness import (  # noqa: E402
    build_ssmax_factorial_specs,
    estimate_campaign_cost,
    verify_backbone_rng_alignment,
)
from pareto1k_config import SCALE_30M  # noqa: E402
from pareto1k_model import Pareto1KLoomNanoModel  # noqa: E402


def test_ssmax_factorial_manifest_and_costs() -> None:
    runs = build_ssmax_factorial_specs(include_d4h_no_ssmax=True)
    assert len(runs) == 6
    fr_runs = [r for r in runs if r.arch_mode == "full_rope"]
    d4h_runs = [r for r in runs if r.arch_mode == "d4h"]
    assert len(fr_runs) == 3 and all(r.use_ssmax is True for r in fr_runs)
    assert len(d4h_runs) == 3 and all(r.use_ssmax is False for r in d4h_runs)
    cost = estimate_campaign_cost()
    assert cost["option_b_full_2x2_factorial"]["n_runs"] == 6
    assert 15.0 < cost["option_b_full_2x2_factorial"]["est_usd_on_2x_h100_balanced"] < 25.0


def test_exact_backbone_init_and_forward_pass() -> None:
    ver = verify_backbone_rng_alignment(seed=4201)
    assert ver["full_rope_pair"]["param_delta"] == 64
    assert ver["full_rope_pair"]["exact_backbone_init_match"] is True
    assert ver["d4h_pair"]["param_delta"] == 64
    assert ver["d4h_pair"]["exact_backbone_init_match"] is True

    # Smoke forward pass on both new arms with dummy tokens
    runs = build_ssmax_factorial_specs(include_d4h_no_ssmax=True)
    dummy_digits = list(range(10, 20))
    x = torch.tensor([[1, 5, 10, 11, 12, 6, 13, 14, 15, 7, 16, 17, 18, 1]], dtype=torch.long)
    for spec in (runs[0], runs[1]):
        m = Pareto1KLoomNanoModel(SCALE_30M, spec, eos_id=1, digit_token_ids=dummy_digits)
        logits, loss = m(x[:, :-1], x[:, 1:], digit_k_shift=0, use_doc_mask=True)
        assert logits.shape == (1, x.shape[1] - 1, 8192)
        assert torch.isfinite(loss)
