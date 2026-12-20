# Third-Party Notices and Data Provenance

This project builds on publicly available open-source libraries, datasets, and published research methods. All third-party datasets and dependencies retain their original licenses and attribution requirements.

---

## 1. Datasets

### FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, `sample-10BT`)
- **License:** Open Data Commons Attribution License v1.0 (**ODC-BY 1.0**) — https://opendatacommons.org/licenses/by/1-0/
- **Usage in Dual-Clock Transformers:**
  - `train` split (`520M` tokenized training tokens, `85%` of the `600M`-token mixed training budget).
  - `val` split (`2.5M` held-out validation tokens for FineWeb-Edu perplexity evaluation and `262,144`-token calibrated English ablation overlap).
  - Tokenizer fitting (`data/tokenizer.json`, $V = 8{,}192$ forced single-digit BPE fitted exclusively on FineWeb-Edu train text).
- **Attribution:** Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., von Werra, L., & Wolf, T. (2024). *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale.* NeurIPS 2024 Datasets & Benchmarks (`arXiv:2406.17557`).
- **Licensing Note:** Under ODC-BY 1.0, trained model weights (`Dual-Clock-D4H-30M`) and derived tokenizer vocabularies are Produced Works; downstream users must preserve FineWeb-Edu ODC-BY attribution notice. No raw FineWeb-Edu text shards are redistributed in this release.

### WikiText-2 (`Salesforce/wikitext`, `wikitext-2-raw-v1`, `test` split)
- **License:** Creative Commons Attribution-ShareAlike 3.0 Unported (**CC BY-SA 3.0**) — https://creativecommons.org/licenses/by-sa/3.0/
- **Usage in Dual-Clock Transformers:** **Held-out perplexity evaluation ONLY (`wikitext2_test_ppl`).** WikiText-2 was **never** included in model training shards and **never** used to fit the tokenizer. No WikiText-2 text is redistributed in this release.
- **Attribution:** Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2017). *Pointer Sentinel Mixture Models.* ICLR 2017 (`arXiv:1609.07843`).

### Synthetic Arithmetic Benchmarks (`Proc-FC`, `MFFC-6`, `orig`)
- **License:** Original procedural generators created by Kai Cianflone (`v1/arith_scaling_30m/math_data.py`, `v1/pareto_1j_das_seed4201/routed_proc_data.py`), licensed under **Apache-2.0**. Contains no third-party copyrighted datasets.

---

## 2. Software Dependencies

| Package | License | Role |
|---|---|---|
| **PyTorch** (`torch`) | BSD-3-Clause | Model training, inference, and DAS optimization |
| **Hugging Face `safetensors`** | Apache-2.0 | Safe, bit-exact tensor serialization for released model weights |
| **Hugging Face `tokenizers`** | Apache-2.0 | Forced single-digit BPE tokenizer fitting and inference |
| **Hugging Face `datasets`** | Apache-2.0 | Streaming FineWeb-Edu and WikiText-2 during data prep |
| **NumPy** (`numpy`) | BSD-3-Clause | Numerical arrays and statistics |
| **SciPy** (`scipy`) | BSD-3-Clause | Confidence intervals and paired statistical tests |
| **Matplotlib** (`matplotlib`) | PSF-based (Matplotlib License) | Vector PDF and PNG figure generation (`paper/generate_figures.py`) |
| **pytest** | MIT | Automated harness and initialization-parity unit tests |
| **PyMuPDF** (`pymupdf`, optional) | AGPL-3.0 / Commercial | Optional PDF text verification inside `paper/audit_paper_numbers.py` (not required for model training, inference, or DAS; omitted from runtime model dependencies) |

---

## 3. Published Research Methods Cited & Adapted

This work cites and builds on standard open academic methods (complete 24-entry bibliography in `paper/references.bib`):
- **RoPE:** Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, Neurocomputing 2024 (`arXiv:2104.09864`).
- **NoPE:** Kazemnejad et al., *The Impact of Positional Encoding on Length Generalization in Transformers*, NeurIPS 2023 (`arXiv:2305.19466`).
- **Scalable-Softmax (Log-SSMax):** Nakanishi, *Scalable-Softmax Is Superior for Attention*, 2025 (`arXiv:2501.19399`).
- **Randomized Positional Encodings:** Ruoss et al., ACL 2023 (`arXiv:2305.16843`).
- **Abacus Embeddings:** McLeish et al., *Transformers Can Do Arithmetic with the Right Embeddings*, NeurIPS 2024 (`arXiv:2405.17399`).
- **Position Coupling:** Cho et al., NeurIPS 2024 (`arXiv:2405.20671`).
- **Bilevel Positional Encoding (BiPE):** He et al., ICML 2024 (`arXiv:2401.16421`).
- **Causal Abstraction & Distributed Alignment Search (DAS):** Geiger et al., NeurIPS 2021 (`arXiv:2106.02997`) and CLeaR 2024 (`arXiv:2303.02536`).
- **Subspace Interpretability Illusion:** Makelov et al., ICLR 2024 (`arXiv:2311.17030`).
