"""Minimal Reproducible Inference and Causal Carry Intervention Example.

Demonstrates on a released Dual-Clock-D4H-30M checkpoint (.safetensors or .pt):
  1. Greedy least-significant-digit (LSD) arithmetic inference (6d ID & 9d OOD).
  2. Zero-shot causal carry intervention on unseen 9-digit addition using the
     frozen 6-digit-trained Layer 4 DAS subspace (r=1 and r=8 out of 512 dims),
     together with same-carry and random-orthogonal specificity controls.

Copyright 2026 Kai Cianflone. Licensed under Apache-2.0 (see LICENSE).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
for _sub in (
    "pareto_1k_cascade",
    "pareto_1j_das_seed4201",
    "pareto_digit_rope",
    "beam_sw_ssmax",
    "ood_nope_abacus",
    "ood_length_gen",
    "arith_scaling_30m",
):
    _p = str(REPO_ROOT / "v1" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dual_clock import DualClockModel, OPTION1K_BY_ID, SCALE_30M
from ood_data import rev_digits, unrev_digits
from tokenizer_util import EOS_TOKEN, get_digit_token_ids, load_tokenizer


def load_dual_clock_checkpoint(
    checkpoint_path: Path,
    run_id: str,
    tokenizer_path: Path,
    device: torch.device,
):
    tok = load_tokenizer(tokenizer_path)
    eos_id = tok.token_to_id(EOS_TOKEN)
    assert eos_id is not None
    digit_map = get_digit_token_ids(tok)
    digit_ids = [int(digit_map[str(d)]) for d in range(10)]

    model = DualClockModel(SCALE_30M, OPTION1K_BY_ID[run_id], eos_id=eos_id, digit_token_ids=digit_ids)
    if checkpoint_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(checkpoint_path), device="cpu")
    else:
        raw = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = raw["state_dict"] if "state_dict" in raw else raw

    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()
    return model, tok, digit_ids


@torch.no_grad()
def greedy_add_lsd(model, tok, a: int, b: int, device: torch.device, max_new: int = 16) -> tuple[str, str, str]:
    prompt_lsd = f"Add: {rev_digits(a)} + {rev_digits(b)} = "
    ids = torch.tensor([tok.encode(prompt_lsd).ids], dtype=torch.long, device=device)
    gen_ids, _ = model.generate_cached(ids, max_new_tokens=max_new, digit_k_shift=0)
    out_toks = []
    for tid in gen_ids[0].cpu().tolist():
        if tid == model.eos_id:
            break
        out_toks.append(tid)
    pred_lsd = tok.decode(out_toks, skip_special_tokens=True).split("\n")[0].strip().split()[0]
    pred_msd = unrev_digits(pred_lsd)
    return prompt_lsd, pred_lsd, pred_msd


@torch.no_grad()
def predict_next_digit_with_l4_subspace_patch(
    model,
    tok,
    digit_ids: list[int],
    recip_prefix: str,
    donor_prefix: str | None,
    Q: torch.Tensor | None,
    device: torch.device,
) -> tuple[int, float]:
    """Patch Layer 4 residual at the last prefix token using orthonormal basis Q (512 x r)."""
    xr = torch.tensor([tok.encode(recip_prefix).ids], dtype=torch.long, device=device)
    pos = xr.shape[1] - 1
    if donor_prefix is None or Q is None:
        logits, _ = model(xr, digit_k_shift=0, use_doc_mask=True)
    else:
        xd = torch.tensor([tok.encode(donor_prefix).ids], dtype=torch.long, device=device)
        assert xd.shape[1] == xr.shape[1], "Recipient and donor prefixes must have identical length."
        _, _, hiddens_r = model(xr, digit_k_shift=0, use_doc_mask=True, return_hiddens=True)
        _, _, hiddens_d = model(xd, digit_k_shift=0, use_doc_mask=True, return_hiddens=True)
        hr = hiddens_r[3][:, pos, :].float()
        hd = hiddens_d[3][:, pos, :].float()
        Qf = Q.to(device=device, dtype=torch.float32)
        h_patched = hr + ((hd - hr) @ Qf) @ Qf.T

        def _patch_l4(h: torch.Tensor) -> torch.Tensor:
            h_out = h.clone()
            h_out[:, pos, :] = h_patched.to(h.dtype)
            return h_out

        logits, _ = model(
            xr,
            digit_k_shift=0,
            use_doc_mask=True,
            patch_layer_idx=3,
            patch_fn=_patch_l4,
        )
    dig_logits = logits[0, pos, digit_ids].float()
    probs = torch.softmax(dig_logits, dim=-1)
    pred = int(dig_logits.argmax().item())
    return pred, float(probs[pred].item())


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal Dual-Clock-D4H-30M inference and causal carry intervention.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to Dual-Clock-D4H-30M-s4209.safetensors (or .pt).",
    )
    parser.add_argument("--run-id", type=str, default="30m_D4H_s4209", choices=sorted(OPTION1K_BY_ID.keys()))
    parser.add_argument("--tokenizer", type=Path, default=REPO_ROOT / "data" / "tokenizer.json")
    parser.add_argument(
        "--das-bases",
        type=Path,
        default=REPO_ROOT / "results" / "das_bases" / "primary" / "30m_D4H_s4209_das_bases.pt",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    model, tok, digit_ids = load_dual_clock_checkpoint(args.checkpoint, args.run_id, args.tokenizer, device)
    print(f"Loaded {args.checkpoint.name} ({args.run_id}) on {device}")

    print("\n=== 1. Greedy LSD Arithmetic Inference (4-7d Training -> 9d OOD) ===")
    examples = [
        ("6d ID full-carry", 999999, 1),
        ("8d OOD (+1 digit)", 12345678, 87654321),
        ("9d OOD (+2 digits)", 331592752, 668407246),
    ]
    for label, a, b in examples:
        prompt_lsd, pred_lsd, pred_msd = greedy_add_lsd(model, tok, a, b, device)
        truth = str(a + b)
        status = "EXACT" if pred_msd == truth else "MISMATCH"
        print(f"  [{label}] {a} + {b} = {truth}")
        print(f"    LSD prompt : {prompt_lsd}")
        print(f"    LSD output : {pred_lsd}  ->  MSD: {pred_msd} [{status}]")

    print("\n=== 2. Zero-Shot 9-Digit OOD Causal Carry Intervention (Frozen 6d Layer 4 DAS) ===")
    # Recipient (9d, column j=5): 412312111 + 341212111 = 753524222
    #   LSD operands: 111213214 + 111212143 -> LSD prefix up to j=5 (5 digits): 22242
    #   At j=5: a_5=3, b_5=2, carry_in=0 -> clean d_5 = 5; counterfactual carry_in=1 -> target d_5 = 6.
    # Opposite-carry anti-copy donor (9d, column j=5): 126956789 + 217867892 = 344824681
    #   At j=5: a_5=9, b_5=8, carry_in=1 (from 5+6+1=12 at j=4) -> donor d_5 = (9+8+1)%10 = 8 (notin {5, 6}!).
    # Same-carry anti-copy donor (9d, column j=5): 126112345 + 217213412 = 343325757
    #   At j=5: a_5=1, b_5=2, carry_in=0 (from 1+1=2 at j=4) -> donor d_5 = (1+2+0)%10 = 3 (same c_in=0!).
    recip_a, recip_b = 412312111, 341212111
    opp_a, opp_b = 126956789, 217867892
    same_a, same_b = 126112345, 217213412

    j = 5
    recip_ans_lsd = rev_digits(recip_a + recip_b)
    opp_ans_lsd = rev_digits(opp_a + opp_b)
    same_ans_lsd = rev_digits(same_a + same_b)

    recip_prefix = f"Add: {rev_digits(recip_a)} + {rev_digits(recip_b)} = {recip_ans_lsd[:j]}"
    opp_prefix = f"Add: {rev_digits(opp_a)} + {rev_digits(opp_b)} = {opp_ans_lsd[:j]}"
    same_prefix = f"Add: {rev_digits(same_a)} + {rev_digits(same_b)} = {same_ans_lsd[:j]}"

    clean_expected = int(recip_ans_lsd[j])
    target_expected = (clean_expected + 1) % 10
    opp_donor_digit = int(opp_ans_lsd[j])
    same_donor_digit = int(same_ans_lsd[j])

    bases = torch.load(args.das_bases, map_location="cpu", weights_only=True)
    Q1 = bases["L4_r1"]  # shape (512, 1) — frozen 6d-trained subspace (0.20% of residual dims)
    Q8 = bases["L4_r8"]  # shape (512, 8) — frozen 6d-trained subspace (1.56% of residual dims)
    gen = torch.Generator().manual_seed(0)
    Q_rand, _ = torch.linalg.qr(torch.randn(512, 8, generator=gen))

    d_clean, p_clean = predict_next_digit_with_l4_subspace_patch(model, tok, digit_ids, recip_prefix, None, None, device)
    d_r1, p_r1 = predict_next_digit_with_l4_subspace_patch(model, tok, digit_ids, recip_prefix, opp_prefix, Q1, device)
    d_r8, p_r8 = predict_next_digit_with_l4_subspace_patch(model, tok, digit_ids, recip_prefix, opp_prefix, Q8, device)
    d_same, p_same = predict_next_digit_with_l4_subspace_patch(model, tok, digit_ids, recip_prefix, same_prefix, Q8, device)
    d_rand, p_rand = predict_next_digit_with_l4_subspace_patch(model, tok, digit_ids, recip_prefix, opp_prefix, Q_rand, device)

    print(f"  Recipient (9d, j={j}, c_in=0): clean expected={clean_expected}, carry-flipped target={target_expected}")
    print(f"  Opp-carry donor digit={opp_donor_digit} (anti-copy: {opp_donor_digit} not in {{{clean_expected}, {target_expected}}}); Same-carry donor digit={same_donor_digit}")
    print(f"  1. Clean forward pass               : pred={d_clean} (p={p_clean:.4f}) [expected {clean_expected}]")
    print(f"  2. Frozen 6d L4 DAS r=1 (opp donor) : pred={d_r1} (p={p_r1:.4f}) [expected flip -> {target_expected}]")
    print(f"  3. Frozen 6d L4 DAS r=8 (opp donor) : pred={d_r8} (p={p_r8:.4f}) [expected flip -> {target_expected}]")
    print(f"  4. Frozen 6d L4 DAS r=8 (same donor): pred={d_same} (p={p_same:.4f}) [expected unchanged -> {clean_expected}]")
    print(f"  5. Random 8D orthogonal (opp donor) : pred={d_rand} (p={p_rand:.4f}) [expected unchanged -> {clean_expected}]")

    assert d_clean == clean_expected, f"Clean mismatch: {d_clean} != {clean_expected}"
    assert d_r1 == target_expected, f"DAS r=1 did not flip carry: {d_r1} != {target_expected}"
    assert d_r8 == target_expected, f"DAS r=8 did not flip carry: {d_r8} != {target_expected}"
    assert d_same == clean_expected, f"Same-carry control corrupted output: {d_same} != {clean_expected}"
    assert d_rand == clean_expected, f"Random 8D control corrupted output: {d_rand} != {clean_expected}"
    print("\nALL ASSERTIONS PASSED (zero-shot 6d -> 9d causal carry flip with zero donor copying and 100% control specificity).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
