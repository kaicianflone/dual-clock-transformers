# Model Card: `Dual-Clock-D4H-30M`

**Architecture:** Dual-Clock Transformer with 4 Digit-RoPE Heads (`Dual-Clock D4H`)  
**Release:** `v1.0.0` (December 2026) · **Author:** Kai Cianflone (Independent Researcher)  
**Preprint & Repositories:** [Zenodo Preprint (`10.5281/zenodo.25470761`)](https://doi.org/10.5281/zenodo.25470761) · [GitHub (`kaicianflone/dual-clock-transformers`)](https://github.com/kaicianflone/dual-clock-transformers) · [Hugging Face (`kfrancesco1/dual-clock-transformers`)](https://huggingface.co/kfrancesco1/dual-clock-transformers)

---

## 1. Model Overview

`Dual-Clock-D4H-30M` is a `29,905,472`-parameter 8-layer Llama-style decoder Transformer (`d_model=512`, `H=8` heads, `d_head=64`, SwiGLU `d_ff=1408`, RMSNorm, tied embeddings, context length `512`, custom $V=8{,}192$ forced single-digit BPE tokenizer) built to test how decoupling linguistic sequential coordinates from numerical place-value coordinates shapes mixed-domain length generalization and internal causal representations.

Relative to a parameter-matched standard `Full-RoPE` decoder (`29,893,120` parameters), `Dual-Clock D4H` adds `12,352` parameters (`+0.0413%`):
- **Layers 1–2:** Digit-Masked Text RoPE ($\theta_{\mathrm{text}} = 10{,}000$) rotated by a digit-frozen linguistic clock $p_{\mathrm{text}}$ on non-digits and identity $I$ (NoPE) on digits.
- **Layers 3–8, Heads 1–4:** Modality-Isolated Relative Digit-RoPE ($\theta_d = 250$) over per-operand digit clock $p_d$ (digit-to-digit attention only; cross-modal pairs masked to $-\infty$).
- **Layers 3–8, Heads 5–8:** Global NoPE bridge heads.
- **Layers 1–8:** Per-head learnable Logarithmic Scalable-Softmax (Log-SSMax; `64` params).
- **Input Digit Embedding:** Periodic $\mathbb{Z}_{24}$ Fourier ring projection ($\mathbb{R}^{24 \to 512}$, `12,288` params; omitting this ring defines the strictly $\mathbb{Z}$-shift-invariant `Pure-IsoRoPE` variant).

---

## 2. Training Data & Provenance

Each checkpoint was trained from scratch for **`600M` tokens** (`11,718` steps, batch size `100 × 512`, BF16 mixed precision with FP32 master weights, AdamW, cosine LR `6e-4 → 6e-5`) on:
- **85% Natural Language:** `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `train` split; **ODC-BY 1.0**).
- **15% Synthetic Arithmetic (`Proc-FC`):** Original procedural generator of 4–7 digit least-significant-digit (LSD) addition, subtraction, and word arithmetic across 3,888 phrasing templates with structured full-carry coverage, algebraically hash-partitioned (BLAKE2b buckets `[0, 90)` train vs. `[95, 100)` ID test).
- **Tokenizer (`data/tokenizer.json`):** Custom $V=8{,}192$ BPE tokenizer with forced single-digit tokens `0`–`9`, fitted exclusively on FineWeb-Edu `train` text (ODC-BY 1.0).
- **Held-Out Evaluation Only:** `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test` split; CC-BY-SA-3.0) was used **exclusively for perplexity evaluation** and never for training or tokenizer fitting.

---

## 3. Released Checkpoints & Cohort Context

Three lossless FP32 `Dual-Clock-D4H-30M` checkpoints from the **purposively selected 3-seed matched `2×2` cohort (`s4201*`, `s4208*`, `s4209*`)** are released in both `.safetensors` (recommended) and `.pt` formats:

| Checkpoint (`Dual-Clock-D4H-30M-*`) | Seed | FW PPL | WT2 PPL | 4–7d ID | 8d AR | 9d AR | 12d AR | 16d AR | L4 `r=8` 9d DAS | 9d `m=2` Casc. | 9d `m=2` Same Unch. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s4201.{safetensors,pt}` | `4201` | `23.10` | `33.05` | `99.93%` | `93.8%` | `74.2%` | `13.0%` | `2.0%` | `73.3%` | `74.8%` | `99.0%` |
| `s4208.{safetensors,pt}` | `4208` | `23.12` | `32.98` | `99.93%` | `97.8%` | `83.2%` | `6.0%` | `5.5%` | `82.3%` | `71.9%` | `99.0%` |
| `s4209.{safetensors,pt}` | `4209` | `23.15` | `32.82` | `99.93%` | `82.2%` | `79.4%` | `35.5%` | `7.5%` | `99.2%` (`100%` `r=1`) | `98.0%` | `100.0%` |
| **3-Seed Matched Mean** | *(Purposive `n=3`)* | **`23.12`** | **`32.95`** | **`99.93%`** | **`91.3%`** | **`78.9%`** | **`18.2%`** | **`5.0%`** | **`84.9%`** | **`81.5%`** | **`99.3%`** |

- **Cohort Distinction — Purposive `n=3` vs. Unbiased `n=10` Replication:** Seeds `{4201, 4208, 4209}` were purposively selected from the **unbiased 10-seed replication cohort (`s4201..s4210`)** to span distinct Layer 4 carry geometries (fused L4 readout, early L3 readout, and staged L5 readout with a 1D L4 carry axis). Across the unbiased 10-seed cohort, unconditional AR exact match is **`88.6%` mean (`92.5%` median) on 8d, `74.0%` (`80.4%`) on 9d, `57.2%` on 10d, `39.0%` on 11d, `16.7%` on 12d (`32.3%` TF-Dig), and `4.1%` on 16d (`16.1%` TF-Dig)**, with `81.6%` fixed-rank-8 9d DAS flip (`0.1%` donor copy, `0.2%` random control) and `23.19` FW / `33.22` WT2 PPL.
- **Related Research Project:** Standalone release with zero external repository dependencies; builds on earlier small-model arithmetic experiments in [LoomNano](https://github.com/kaicianflone/LoomNano) (Apache-2.0).

<details>
<summary>Provenance, Checksums, & Local Hardware Reconciliation</summary>

- **Exact vs. Retraining Reproducibility:** The three FP32 checkpoints and all 12 frozen 6d DAS basis bundles support exact artifact reproduction. Baseline `Full-RoPE ±SSMax`, `D4H −SSMax`, 10-seed, and Table 1 ablation weights were not synced from cloud pods and support script-level retraining reproducibility from released code and seeds (subject to BF16 GPU nondeterminism documented in Section 6 of the preprint).
- **`.safetensors` Equality & Digests:** All three `.safetensors` checkpoints match their `.pt` files bit-for-bit (`62/62` tensors `torch.equal=True`, `max_abs_diff=0.0`). Exact SHA-256 digests are recorded in [`SHA256SUMS`](SHA256SUMS) and [`results/checkpoint_provenance.json`](results/checkpoint_provenance.json).
- **Local 500-Item 9d OOD Reconciliation (`seed=202688`, RTX 3060 Ti BF16 on `.safetensors` vs. H100):** `s4201`: `74.2%` vs. `74.2%` (`8d`: `93.8%` vs. `93.8%`); `s4208`: `83.2%` vs. `83.2%` (`8d`: `97.6%` vs. `97.8%`); `s4209`: `79.0%` vs. `79.4%` (`8d`: `82.2%` vs. `82.2%`).

</details>

---

## 4. Intended Use, Limitations, & Risks

- **Intended Use:** Controlled scientific research in positional encodings, algorithmic length generalization, causal abstraction, Distributed Alignment Search (DAS), and mechanistic interpretability.
- **Out-of-Scope Uses:** Not intended as a general-purpose assistant, production calculator, or safety-critical reasoning system.
- **Known Limitations & Negative Results:**
  1. **Zero-shot unseen prompt wrappers (`0.0%`):** Fails completely on unseen natural-language math phrasings outside training template structures.
  2. **24–100 digit collapse (`0.0%`):** Unconditional exact match falls to `0.0%` at 24+ digits (trailing-digit termination failures plus $\mathbb{Z}_{24}$ ring aliasing).
  3. **LSD digit formatting & single-digit tokenization only:** Addition evaluated in reversed least-significant-digit order; MSD, multiplication, division, and standard multi-digit tokenizers are untested.
  4. **Unexamined prose-digit side effects:** Digit-clock freezing applies to all decimal digits in text; localized effects on number-heavy prose were not separately measured.
  5. **Scale & verification boundary:** 30M-parameter study only; mechanistic controllability and shift symmetry do not constitute a formal numerical correctness guarantee.

---

## 5. AI Assistance & Licensing

- **AI Assistance:** I used Gemini and Codex heavily for PyTorch/CUDA engineering, evaluation harnesses, statistical aggregation, and editing. I directed the research questions, designed the architecture and experiments, set the negative controls, and verified all reported numbers against the released checkpoints and locked results; I take sole responsibility for the work.
- **Licensing:** **Apache-2.0** for weights, architecture code, frozen DAS bases, and tokenizer (subject to FineWeb-Edu ODC-BY 1.0 attribution; see [`LICENSE`](LICENSE) & [`NOTICE`](NOTICE)); **CC-BY-4.0** for preprint, figures, and evaluation JSONs ([`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
