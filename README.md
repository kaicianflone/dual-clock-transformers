# Dual-Clock Transformers

**Positional Symmetry and Length-Generalizing Causal Carry Representations**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25470761.svg)](https://doi.org/10.5281/zenodo.25470761)

Two parameter-matched 30M Transformers can tie at `99.93%–99.99%` on 4–7 digit arithmetic while organizing the task into completely different internal circuits. Decoupling a digit-frozen linguistic clock from a per-operand numerical clock (`Dual-Clock D4H`, `+0.04%` parameters over standard `Full-RoPE`) roughly doubles causal carry controllability independently of Log-SSMax (`83.3%–84.2%` vs. `39.4%–40.8%`), yields an 8D Layer 4 carry subspace that transfers zero-shot from 6 digits to 9–16 digits, and keeps held-out English perplexity within `+0.84%` of `Full-RoPE + Log-SSMax` (compared to Pure NoPE's `+8.1%` penalty).

*Independent research preprint by Kai Cianflone (`v1.0.0`, December 2026) · [Zenodo Preprint (DOI)](https://doi.org/10.5281/zenodo.25470761) · [Preprint PDF (26 pages)](paper/Dual_Clock_Transformers_Preprint.pdf) · [arXiv Source](paper/Dual_Clock_Transformers_arXiv_source.tar.gz) · [Checkpoints & DAS Bases (Hugging Face)](https://huggingface.co/kfrancesco1/dual-clock-transformers) · [Model Card](MODEL_CARD.md) · [Reproducibility](REPRODUCIBILITY.md)*

![Dual-Clock Transformers: 2x2 Language-Extrapolation Frontier and Three-Way Carry Propagation Dissociation](paper/figures/fig1_hero_dissociation_and_pareto.png)

---

## Headline Results

All models are 8-layer Llama-style decoders (`29.89M–29.91M` params, `d_model=512`, `H=8`, `d_ff=1408`) trained from scratch on `600M` mixed tokens (`85%` FineWeb-Edu, `15%` 4–7 digit least-significant-digit arithmetic).

### Matched `2×2` Architecture × Log-SSMax Factorial (3 Paired Seeds: `s4201*`, `s4208*`, `s4209*`)

| Configuration (`30M`, `Proc-FC`) | FW PPL ↓ | 4–7d ID | 8d AR | 9d AR | Best-L 6d DAS | 9d `m=2` Casc. (Same Unch.) | `DAS+ClnKV` |
|---|---:|---:|---:|---:|---:|---|---|
| `Full-RoPE − Log-SSMax` | `23.52` | `99.93%` | `2.1%` | `0.2%` | `39.4%` | `20.5%` (`55.4%`) | `0/1,326` |
| `Full-RoPE + Log-SSMax` | **`22.93`** | `99.99%` | `2.3%` | `0.1%` | `40.8%` | `29.0%` (`54.1%`) | `0/1,296` |
| `Dual-Clock D4H − Log-SSMax` | `23.34` | `99.96%` | `75.2%` | `52.6%` | **`84.2%`** | **`64.3%`** (**`97.1%`**) | **`0/1,929`** |
| `Dual-Clock D4H + Log-SSMax` | `23.12` | `99.93%` | **`91.3%`** | **`78.9%`** | **`83.3%`** | **`81.5%`** (**`99.3%`**) | **`0/2,039`** |

*(Full 13-column breakdown—including WikiText-2 PPL, 12d/16d AR & TF-Dig, and Layer 4 9d `j ≥ 6` transfer [`80.6%–85.6%`]—is in Table 2 of the preprint and `paper/master_data.json`.)*

### Unbiased 10-Seed Replication (`Dual-Clock D4H`, `s4201..s4210`)

| `n = 10` Seeds | 8d AR | 9d AR | 12d AR (TF-Dig) | 16d AR (TF-Dig) | L4 `r=8` 9d DAS (Copy / Rand) | FW / WT2 PPL |
|---|---:|---:|---|---|---|---|
| **Mean (± SD)** | `88.6%` (`±11.2`) | `74.0%` (`±18.0`) | `16.7%` (`32.3%`) | `4.1%` (`16.1%`) | `81.6%` (`0.1%` / `0.2%`) | `23.19` / `33.22` |
| **Median** | `92.5%` | `80.4%` | `13.3%` (`34.0%`) | `0.5%` (`14.0%`) | `84.8%` (`0.0%` / `0.0%`) | `23.19` / `33.14` |

*(Cohort distinction: the `2×2` table uses 3 purposively selected seeds `{4201, 4208, 4209}` spanning fused L4, early L3, and staged L5 readout geometries; the 10-seed table is the unbiased replication cohort. Conditional local DAS intervention success is distinct from unconditional end-to-end exact match.)*

### Five Main Takeaways
1. **Tied ID Accuracy ≠ Equivalent Causal Organization:** Despite tying at `99.93%–99.99%` ID accuracy, the Dual-Clock positional architecture—independently of Log-SSMax—produces ~2× higher best-layer 6d DAS carry controllability (`83.3%–84.2%` vs. `39.4%–40.8%`) and `97.1%–99.3%` vs. `54.1%–55.4%` same-carry non-interference on 9d cascades.
2. **Clean `2×2` Attribution:** Log-SSMax drives absolute English perplexity gains (`Full-RoPE`: `23.52 → 22.93` FW PPL with zero OOD benefit), while interacting synergistically with `Dual-Clock D4H` (`+26.4 pp` on 9d OOD at `+0.84%` English PPL).
3. **Zero-Shot Cross-Length, Propagated-Carry, & Natural-Manifold Transfer:** A frozen 6d-trained 8D Layer 4 DAS subspace (`1.56%` of residual dims; $\cos = 0.84$ with the natural difference-in-means direction) transfers zero-shot to 9–16d sums (`81.6%` 10-seed 9d mean, `0.1%` donor copy, `0.2%` random), strictly unseen columns $j \ge 7, 8$ (`77.6%–79.4%`), and propagated carries $a_{j-1} + b_{j-1} = 9$ (`79.1%`).
4. **Token-Mediated Carry Propagation & Off-Manifold Comparator Boundary:** Across all four arms, patching Layer 4 (keeping diverged L5–L8 KV caches intact) while forcing the clean digit yields **`0.0%`** downstream cascade (`0/6,922` D4H; `0/2,622` Full-RoPE 6–9d; `0/885` multi-layer `L3+L4`/`L4+L5`/`L3+L4+L5`). Off-manifold forced-digit grids (Figure 6) trace a smooth behavioral boundary consistent with a maximum-margin comparator near $a_j + b_j - d_j \approx 4.5$.
5. **Formal Shift Symmetry Verified in Unbroken FP64:** Removing the periodic $\mathbb{Z}_{24}$ Fourier ring yields `Pure-IsoRoPE`, satisfying exact per-document digit-clock shift invariance (Proposition 1; `1.42 × 10⁻¹⁴` max abs / `8.15 × 10⁻¹⁶` rel logit delta at $k = 0$ vs. $k = 137$ in unbroken IEEE-754 FP64).

---

## Quickstart: Inference & Causal Carry Intervention (~3 Seconds)

Install dependencies and run [`examples/inference_and_carry_intervention.py`](examples/inference_and_carry_intervention.py) against a `Dual-Clock-D4H-30M` checkpoint downloaded from [Hugging Face](https://huggingface.co/kfrancesco1/dual-clock-transformers):

```bash
pip install -r requirements.txt

python examples/inference_and_carry_intervention.py \
  --checkpoint path/to/Dual-Clock-D4H-30M-s4209.safetensors
```

Observed output (identical on CUDA and CPU):

```text
Loaded Dual-Clock-D4H-30M-s4209.safetensors (30m_D4H_s4209) on cuda

=== 1. Greedy LSD Arithmetic Inference (4-7d Training -> 9d OOD) ===
  [6d ID full-carry] 999999 + 1 = 1000000
    LSD prompt : Add: 999999 + 1 =
    LSD output : 0000001  ->  MSD: 1000000 [EXACT]
  [8d OOD (+1 digit)] 12345678 + 87654321 = 99999999
    LSD prompt : Add: 87654321 + 12345678 =
    LSD output : 99999999  ->  MSD: 99999999 [EXACT]
  [9d OOD (+2 digits)] 331592752 + 668407246 = 999999998
    LSD prompt : Add: 257295133 + 642704866 =
    LSD output : 899999999  ->  MSD: 999999998 [EXACT]

=== 2. Zero-Shot 9-Digit OOD Causal Carry Intervention (Frozen 6d Layer 4 DAS) ===
  Recipient (9d, j=5, c_in=0): clean expected=5, carry-flipped target=6
  Opp-carry donor digit=8 (anti-copy: 8 not in {5, 6}); Same-carry donor digit=3
  1. Clean forward pass               : pred=5 (p=0.9999) [expected 5]
  2. Frozen 6d L4 DAS r=1 (opp donor) : pred=6 (p=0.9998) [expected flip -> 6]
  3. Frozen 6d L4 DAS r=8 (opp donor) : pred=6 (p=0.9998) [expected flip -> 6]
  4. Frozen 6d L4 DAS r=8 (same donor): pred=5 (p=0.9999) [expected unchanged -> 5]
  5. Random 8D orthogonal (opp donor) : pred=5 (p=0.9999) [expected unchanged -> 5]
```

Minimal Python snippet to load `.safetensors` weights and the frozen Layer 4 carry basis:

```python
import torch
from safetensors.torch import load_file
from dual_clock import DualClockModel, OPTION1K_BY_ID, SCALE_30M
from v1.arith_scaling_30m.tokenizer_util import EOS_TOKEN, get_digit_token_ids, load_tokenizer

tok = load_tokenizer("data/tokenizer.json")
eos_id = tok.token_to_id(EOS_TOKEN)
digit_ids = [int(get_digit_token_ids(tok)[str(d)]) for d in range(10)]

model = DualClockModel(SCALE_30M, OPTION1K_BY_ID["30m_D4H_s4209"], eos_id=eos_id, digit_token_ids=digit_ids)
model.load_state_dict(load_file("Dual-Clock-D4H-30M-s4209.safetensors"), strict=True)
model.eval()

Q1 = torch.load("results/das_bases/primary/30m_D4H_s4209_das_bases.pt", map_location="cpu", weights_only=True)["L4_r1"]
```

### Zero-GPU Verification (~15 Seconds)

```bash
# Unit tests & 2x2 Log-SSMax backbone initialization parity
pytest v1/pareto_1k_cascade/tests/test_ssmax_factorial_harness.py -v
python v1/pareto_1k_cascade/ssmax_factorial_harness.py --dry-run --verify-init

# Regenerate all 7 figures from paper/master_data.json & audit all manuscript numbers
python paper/generate_figures.py
python paper/audit_paper_numbers.py
```

---

## Explicit Negative Results & Scope Boundaries

All negative findings from Section 6 of the preprint are preserved here:
- **Zero-shot unseen prompt wrappers (`0.0%`):** Completely unseen prompt phrasings and lexicons fail even with 3,888 procedural training templates (`Proc-FC`) or `[CALC]` suffix routing.
- **Hard 24–100 digit wall (`0.0%`):** Unconditional exact match collapses at 24+ digits (trailing-digit stopping errors cause `48.2%` of 12d and `74.5%` of 16d digit-correct failures, alongside $\mathbb{Z}_{24}$ Fourier-ring aliasing at $j = 24$).
- **Seed & cross-cohort variance:** Long-horizon AR varies substantially across the 10-seed cohort (`s4204`: `28.6%` 9d vs. `s4208`: `54.5%` 12d / `24.5%` 16d) and across independent BF16 GPU runs.
- **Purposive `n = 3` matched cohort & unablated subcomponents:** The `2×2` factorial uses 3 purposively selected paired seeds (`4201, 4208, 4209`), and individual `D4H` subcomponents plus external `Proc-FC` baselines (`Position Coupling`, `Abacus`) are not yet evaluated on DAS.
- **Narrow task & scale scope:** 30M-parameter models, forced single-digit BPE tokenization, LSD digit order, and addition evaluation only. This is an independent preprint and has not yet undergone peer review or independent third-party reproduction.

---

## Related Research Project & AI Assistance

- **Related Project:** Dual-Clock Transformers is a standalone codebase with zero external repository dependencies. It grew out of earlier small-model arithmetic experiments in [LoomNano](https://github.com/kaicianflone/LoomNano) (Apache-2.0).
- **AI Assistance:** I used Gemini and Codex heavily for PyTorch/CUDA engineering, evaluation harnesses, statistical aggregation, and editing. I directed the research questions, designed the architecture and experiments, set the negative controls, and verified all reported numbers against the released checkpoints and locked results; I take sole responsibility for the work.

---

## Reproducibility, Provenance, & Licensing

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for reproducing the `$0` local RTX 3060 Ti forensic controls (`220.4s`) and full 30M H100 training runs (`$209.81` cumulative cloud spend across 12 stages).

<details>
<summary>Checkpoint Provenance, Checksums, & Local Hardware Reconciliation</summary>

| Artifact Group | Reproduction Level | Location |
|---|---|---|
| **`Dual-Clock-D4H-30M` FP32 checkpoints (`s4201*`, `s4208*`, `s4209*`)** | **Exact checkpoint reproduction** (lossless FP32 in `.safetensors` [verified bit-exact `62/62` tensors `torch.equal=True`, `max_abs_diff=0.0`] & `.pt`, `136.4 MB` each) | [Hugging Face `checkpoints/`](https://huggingface.co/kfrancesco1/dual-clock-transformers) |
| **Frozen 6d Layer 1–8 DAS bases (all 12 `2×2` models, ranks 1/2/4/8)** | **Exact artifact reproduction** | `results/das_bases/` & Hugging Face `das_bases/` |
| **Locked evaluation JSONs & figure/audit scripts** | **Exact numerical & figure reproduction** | `results/`, `paper/master_data.json` |
| **`Full-RoPE ±SSMax`, `D4H −SSMax`, 10-seed, & Table 1 weights** | **Script-level retraining reproducibility** (not archived locally; reproducible from released scripts & seeds subject to BF16 GPU nondeterminism) | `v1/pareto_1k_cascade/run_pareto1k_campaign.py` |

- **Local 500-Item 9d OOD Reconciliation (`seed=202688`, RTX 3060 Ti BF16 on `.safetensors` vs. H100):** `s4201`: `74.2%` vs. `74.2%`; `s4208`: `83.2%` vs. `83.2%`; `s4209`: `79.0%` vs. `79.4%` (3-seed mean `78.80%` vs. `78.93%`; `8d` mean `91.20%` vs. `91.27%`). Full SHA-256 digests are in [`SHA256SUMS`](SHA256SUMS) and [`results/checkpoint_provenance.json`](results/checkpoint_provenance.json).

</details>

<details>
<summary>Licensing & Third-Party Notices</summary>

- **Code, training/evaluation/DAS harnesses, tokenizer** (subject to FineWeb-Edu ODC-BY 1.0 attribution), **frozen DAS bases, and model weights:** **Apache-2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- **Manuscript PDF, arXiv source, original figures, experimental JSONs, and documentation:** **CC-BY-4.0** ([`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0)).
- **Third-party datasets & dependencies:** FineWeb-Edu (`ODC-BY 1.0`, training & tokenizer fitting), WikiText-2 (`CC-BY-SA-3.0`, held-out perplexity evaluation only). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

</details>

---

## Citation

Machine-readable citation metadata is in [`CITATION.cff`](CITATION.cff):

```bibtex
@misc{cianflone2026dualclock,
  title     = {Dual-Clock Transformers: Positional Symmetry and Length-Generalizing Causal Carry Representations},
  author    = {Cianflone, Kai},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.25470761},
  url       = {https://doi.org/10.5281/zenodo.25470761},
  note      = {Independent research preprint. Code: https://github.com/kaicianflone/dual-clock-transformers; Weights: https://huggingface.co/kfrancesco1/dual-clock-transformers}
}
```
