# Detecting Silent Failures of Uncertainty Estimators Under Distribution Shift

[![Offline Verification CI](https://github.com/mmnsrti/Detecting-Silent-Failures-of-Uncertainty-Estimators/actions/workflows/ci.yml/badge.svg)](https://github.com/mmnsrti/Detecting-Silent-Failures-of-Uncertainty-Estimators/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v1.0.0--pr--course--submission-green.svg)](https://github.com/mmnsrti/Detecting-Silent-Failures-of-Uncertainty-Estimators/releases/tag/v1.0.0-pr-course-submission)

**Pattern Recognition Course Project — Academic Release (`v1.0.0-pr-course-submission`)**

This repository contains **two clearly separated experimental tracks** built around `CommonsenseQA` and `ARC-Challenge`:

1. **Track A — Original Course Baseline ([notebooks/01–05](notebooks/), preserved untouched):** Structural text feature extraction (`14,692` items) and **dataset-source classification** (`CommonsenseQA` vs. `ARC-Challenge`).
2. **Track B — Revised LLM Error-Detection Pipeline ([notebooks/uncertainty_pr/01–04](notebooks/uncertainty_pr/), audited & frozen):** Predicting incorrect LLM answers (`y = 0`: correct, `y = 1`: incorrect) from Black-Box, Grey-Box, White-Box, and Structural signals extracted on **`Qwen/Qwen3-4B-Instruct-2507` (`FP16`, unquantized, eager attention)** over `dev1000` (`1,000` development items).

> **Scope & Frozen Status:** All Track B results are **development-set measurements** on `1,000` `train`-split items (`826` correct `y=0`, `174` incorrect `y=1`; `CommonsenseQA`: `380/120`, `ARC-Challenge`: `446/54`). They are audited and frozen ([final_pr_audit_report.md](docs/final_pr_audit_report.md)). The earlier `40`-question feasibility pilot (`qwen3_4b_pilot`) sampled `20` items each from `CommonsenseQA` and `ARC-Challenge` `validation` splits (`seed=42`); all remaining `validation` items (`1,201` CSQA, `279` ARC) and all `test` splits (`1,172` ARC labeled, `1,140` CSQA unlabeled) remain **untouched** for independent final evaluation, and no final independent research validation claim is made here.

---

## Course Assignment Sequence (Track B: Revised LLM Error-Detection Pipeline)

The revised assignments are organized in the exact sequence of the professor's Pattern Recognition course requirements and Lecture 7:

| Course Sequence | Course Topic | Executed Notebook, Report PDF & Artifact Directory | Summary of What Was Implemented |
|---|---|---|---|
| **1. Assignment 1** | Numerical Dataset Preparation | [01_prepare_uncertainty_features.ipynb](notebooks/uncertainty_pr/01_prepare_uncertainty_features.ipynb) · [Step 1 PDF](docs/pr/Step_1_Pattern_Recognition_Revised.pdf) → [01_data/](outputs/uncertainty_pr/01_data/) | 1-to-1 `sample_uid` join across `1,000` dev items, `0` nulls, anti-leakage removal of gold NLL / correctness / dataset-ID features, export of `65` clean combined scalar features (`64` excluding `option_count`), edge-case audits (`low_option_mass < 0.10`, `gb_matches_ref == 0`). |
| **2. Assignment 2** | Statistical Analysis & Distributions | [02_statistics_and_normalization.ipynb](notebooks/uncertainty_pr/02_statistics_and_normalization.ipynb) (Sections 1–2) · [Step 2 PDF](docs/pr/Step_2_Pattern_Recognition_Revised.pdf) → [02_stats_norm/](outputs/uncertainty_pr/02_stats_norm/) | Min, Max, Range, Q1–Q4 (Median/IQR), Mean, Variance, SD; Empirical Rule (`±1σ/2σ/3σ` vs. `68.27%/95.45%/99.73%`); `y=0` vs. `y=1` Cohen's $d$, Mann–Whitney $U$, and normal-overlay histograms. |
| **3. Assignment 3** | Three Normalizations | [02_statistics_and_normalization.ipynb](notebooks/uncertainty_pr/02_statistics_and_normalization.ipynb) (Section 3) · [Step 2 PDF](docs/pr/Step_2_Pattern_Recognition_Revised.pdf) → [02_stats_norm/](outputs/uncertainty_pr/02_stats_norm/) | Min-Max, Z-Score, and Decimal Scaling ($v' = v / 10^j$) fitted strictly on the 80% stratified training split (`n=800`) and applied to the 20% test split (`n=200`), plus collinearity diagnostics (`\|r\| \ge 0.98`). |
| **4. Assignment 4** | Pearson Correlation, Discretization, NBC & TAN BBN | [03_uncertainty_classification.ipynb](notebooks/uncertainty_pr/03_uncertainty_classification.ipynb) · [Step 3 PDF](docs/pr/Step_3_Pattern_Recognition_Revised.pdf) → [03_classification/](outputs/uncertainty_pr/03_classification/) | Training-split Pearson correlation matrix & heatmap, inside-fold quantile discretization, Laplace-smoothed Discrete NBC, Conditional Mutual Information (CMI) MST TAN BBN (`tan_structure.png`), feature-group ablation, TAN CPT sparsity audit, and difficult-subgroup recall checks. |
| **5. Assignment 5** | Linear & RBF SVM Classification | [03_uncertainty_classification.ipynb](notebooks/uncertainty_pr/03_uncertainty_classification.ipynb) & [04_model_evaluation_and_comparison.ipynb](notebooks/uncertainty_pr/04_model_evaluation_and_comparison.ipynb) | Leak-free `DropZeroVarianceTransformer -> StandardScaler -> SVC` pipelines (`class_weight="balanced"`) with inner 3-fold tuning of `C` and `gamma`, compared against `MajorityBaseline`, single-score baselines, `DiscreteNBC`, and `TAN_BBN`. |
| **6. Lecture 7** | Comprehensive Evaluation, Cross-Domain Shift & Selective Risk-Coverage | [04_model_evaluation_and_comparison.ipynb](notebooks/uncertainty_pr/04_model_evaluation_and_comparison.ipynb) · [Step 4 PDF](docs/pr/Step_4_Pattern_Recognition_Revised.pdf) → [04_evaluation/](outputs/uncertainty_pr/04_evaluation/) | Stratified Holdout (`80/20`), `5-Fold Nested CV` (`n=1,000`), `Random Subsampling ×20`, `Bootstrap (B=100)`, `Exact LOO (n=1,000)`, `Learning Curves`, `ROC/AUROC`, `Confusion Matrices`, `Cross-Domain (CSQA ↔ ARC)`, separated `Source-Calibrated` vs. `Retrospective Matched-Coverage` selective evaluation, `Paired Bootstrap (B=2,000)` vs. Probability Margin, and [reproducibility_manifest.json](outputs/uncertainty_pr/reproducibility_manifest.json). |

Full item-by-item verification is recorded in [docs/assignment_compliance_checklist.md](docs/assignment_compliance_checklist.md).

---

## Key Audited & Frozen Results (Track B: `dev1000`, `65` Combined Features)

### 1. Model Comparison Across Lecture 7 Protocols

> **Hyperparameter Policy:** `Holdout` and `5-Fold Nested CV` tune hyperparameters via inner 3-fold CV strictly inside training folds. Following the Final Audit ([docs/final_pr_audit_report.md](docs/final_pr_audit_report.md)), `Random Subsampling`, `Bootstrap`, `Exact LOO`, and `Learning Curves` use strictly **a priori default hyperparameters** (`DiscreteNBC(n_bins=4, alpha=1.0, uniform_prior=True)`, `TAN_BBN(n_bins=4, alpha=1.0, uniform_prior=True)`, `LinearSVM(C=1.0)`, `RBF_SVM(C=1.0, gamma='scale')`) so zero held-out information influences model configuration.

| Model | Holdout (`n=200`) AUROC / BAcc | 5-Fold Nested CV (`n=1,000`) Mean AUROC [95% CI] / Pooled OOF | RandSub ×20 (A Priori) AUROC ± SD | Bootstrap `B=100` (A Priori) AUROC [95% CI] | Exact LOO `n=1,000` (A Priori) AUROC / AP / BAcc |
|---|---:|---:|---:|---:|---:|
| `MajorityBaseline` | `0.500` / `0.500` | `0.500 [0.500, 0.500]` / `0.500` | `0.500 ± 0.000` | `0.500 [0.500, 0.500]` | `0.500` / `0.174` / `0.500` |
| `Simple_bb_verbal_conf` | `0.641` / `0.580` | `0.630 [0.578, 0.681]` / `0.630` | `0.637 ± 0.027` | `0.631 [0.583, 0.672]` | `0.630` / `0.247` / `0.600` |
| `Simple_gb_prob_margin` | `0.879` / `0.809` | `0.841 [0.823, 0.860]` / `0.840` | `0.838 ± 0.028` | `0.840 [0.805, 0.881]` | `0.840` / **`0.509`** / `0.768` |
| `DiscreteNBC` | `0.894` / **`0.860`** | `0.843 [0.816, 0.871]` / `0.838` | **`0.841 ± 0.027`** | **`0.843 [0.809, 0.882]`** | **`0.842`** / `0.474` / `0.773` |
| `TAN_BBN` | `0.874` / `0.689` | `0.806 [0.795, 0.818]` / `0.805` | `0.814 ± 0.031` | `0.804 [0.762, 0.846]` | `0.817` / `0.473` / `0.706` |
| `LinearSVM` | `0.888` / `0.843` | `0.846 [0.831, 0.861]` / **`0.844`** | `0.836 ± 0.029` | `0.797 [0.733, 0.843]` | `0.839` / `0.489` / **`0.782`** |
| `RBF_SVM` | **`0.896`** / `0.851` | **`0.847 [0.819, 0.874]`** / `0.844` | `0.829 ± 0.030` | `0.812 [0.774, 0.850]` | `0.826` / `0.460` / `0.760` |

### 2. Lack of Statistically Established Improvement Over Probability Margin

Paired bootstrap tests (`B = 2,000`, `seed = 42`, [paired_bootstrap_vs_margin.csv](outputs/uncertainty_pr/04_evaluation/paired_bootstrap_vs_margin.csv)) on identical 5-Fold Nested CV OOF predictions (`n = 1,000`, `174` errors) show that multi-feature classifiers do **not** yield a statistically significant AUROC, AURC, or Selective Risk@0.80 gain over `Simple_gb_prob_margin` (`AUROC = 0.8401`, `AURC = 0.0519`, `SR@80 = 0.0950`):

- `LinearSVM`: $\Delta\text{AUROC} = +0.0043$ (`95% CI [-0.0125, +0.0217]`, $p = 0.609$); $\Delta\text{AURC} = -0.0031$ ($p = 0.290$)
- `RBF_SVM`: $\Delta\text{AUROC} = +0.0034$ (`95% CI [-0.0144, +0.0215]`, $p = 0.696$); $\Delta\text{AURC} = -0.0014$ ($p = 0.666$)
- `DiscreteNBC`: $\Delta\text{AUROC} = -0.0025$ (`95% CI [-0.0156, +0.0110]`, $p = 0.730$); $\Delta\text{AP} = -0.0534$ ($p = 0.039$)
- `TAN_BBN`: $\Delta\text{AUROC} = -0.0348$ (`95% CI [-0.0586, -0.0121]`, $p = 0.003$ — significantly worse due to CPT zero-cell sparsity: `48.5%` empty `y=1` cells on `greybox n_bins=4`, `29.5%` on `combined n_bins=4`)
- `Simple_bb_verbal_conf`: $\Delta\text{AUROC} = -0.2103$ (`95% CI [-0.2538, -0.1656]`, $p < 0.001$ — severely limited by `600/1,000` scores tied at `0.95` confidence)

*(CI Caveats: OOF CIs do not adjust for cross-fold training overlap; Holdout `n=200` has only `35` error cases, giving wide CIs.)*

### 3. Source-Calibrated Coverage vs. Retrospective Matched Coverage (`Target = 0.80`)

| Evaluation Mode | Dataset (`Errors`) | Model | Observed Coverage | Selective Risk (`FN / Acc`) | Missed Error Rate (`FN / Err`) | Silent Failure Rate (`FN / N`) |
|---|---|---|---:|---:|---:|---:|
| **Source-Calibrated** (OOF `80%` quantile $\tau$) | Holdout (`35/200`) | `Simple_gb_prob_margin` | `152/200` (`0.760`) | `10/152` (`6.58%`) | `10/35` (`28.57%`) | `10/200` (`5.00%`) |
| **Source-Calibrated** (OOF `80%` quantile $\tau$) | Holdout (`35/200`) | `LinearSVM` | `148/200` (`0.740`) | `6/148` (`4.05%`) | `6/35` (`17.14%`) | `6/200` (`3.00%`) |
| **Source-Calibrated** (OOF `80%` quantile $\tau$) | Holdout (`35/200`) | `RBF_SVM` | `149/200` (`0.745`) | `5/149` (`3.36%`) | `5/35` (`14.29%`) | `5/200` (`2.50%`) |
| **Retrospective Matched** (exact `k=800`) | OOF (`174/1,000`) | `Simple_gb_prob_margin` | `800/1000` (`0.800`) | `76/800` (`9.50%`) | `76/174` (`43.68%`) | `76/1000` (`7.60%`) |
| **Retrospective Matched** (exact `k=800`) | OOF (`174/1,000`) | `DiscreteNBC` | `800/1000` (`0.800`) | `74/800` (`9.25%`) | `74/174` (`42.53%`) | `74/1000` (`7.40%`) |
| **Retrospective Matched** (exact `k=800`) | OOF (`174/1,000`) | `RBF_SVM` | `800/1000` (`0.800`) | `72/800` (`9.00%`) | `72/174` (`41.38%`) | `72/1000` (`7.20%`) |

### 4. Cross-Domain Generalization (`combined_no_optcount`, Zero Target Adaptation)

- `CommonsenseQA → ARC-Challenge` (`n=500`, `54` errors): `DiscreteNBC AUROC = 0.884` (`BAcc = 0.810`), `Simple_gb_prob_margin 0.878`, `LinearSVM 0.868`, `TAN_BBN 0.860`, while `RBF_SVM` drops to `0.758` on `64` combined features (recovering to `0.878` on `19` `greybox` features).
- `ARC-Challenge → CommonsenseQA` (`n=500`, `120` errors): `Simple_gb_prob_margin AUROC = 0.802`, `DiscreteNBC 0.789` (`0.807` on `greybox`), `LinearSVM 0.786`, `RBF_SVM 0.786`.

---

## Original Track A Baseline (Preserved)

The original dataset-source classification notebooks ([01_prepare_numeric_features.ipynb](notebooks/01_prepare_numeric_features.ipynb), [02_statistics_and_distributions.ipynb](notebooks/02_statistics_and_distributions.ipynb), [03_three_normalizations.ipynb](notebooks/03_three_normalizations.ipynb), [04_pearson_bbn_classification_corrected.ipynb](notebooks/04_pearson_bbn_classification_corrected.ipynb), [04_pearson_bbn_classification_rewritten.ipynb](notebooks/04_pearson_bbn_classification_rewritten.ipynb), [05_svm_classification.ipynb](notebooks/05_svm_classification.ipynb)) and their outputs under `outputs/` (`numeric_features.csv`, `charts/`, `classification/`, `svm_classification/`) remain completely unmodified and passing (`test_notebooks_execution.py`).

---

## Setup, Verification, and Documentation Index

### Environment Setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# Exact tested environment:
pip install -r requirements-lock.txt
# Or flexible ranges (includes interactive notebook>=7):
pip install -r requirements.txt
```

### Offline Verification
```powershell
pytest -v experiments/tests/ test_notebooks_execution.py test_download_datasets.py
```
All unit, integration, dataset-recovery (via isolated `tmp_path` fixtures), notebook-regeneration, audit-recalculation, and release-hygiene tests run completely offline without touching `datasets/` or triggering network calls.

## Repository Structure

```text
├── .github/workflows/ci.yml           # Offline verification CI (Python 3.13 + requirements-lock.txt)
├── .gitattributes / .gitignore        # Cross-platform line endings & secret/cache exclusions
├── CITATION.cff / LICENSE / NOTICE / THIRD_PARTY_NOTICES.md
├── README.md / CHANGELOG.md / REPRODUCIBILITY.md
├── requirements.txt / requirements-lock.txt
├── datasets/                          # Preserved raw CommonsenseQA (MIT) & ARC-Challenge (CC BY-SA 4.0) Parquet
├── notebooks/
│   ├── 01..05*.ipynb                  # Track A: Original dataset-source classification baseline (untouched)
│   └── uncertainty_pr/                # Track B: Revised LLM error-detection notebooks (01..04)
├── experiments/
│   ├── pr_uncertainty/                # Modular data loader, NBC/TAN/SVM models, Lecture 7 evaluation & builder
│   ├── configs/                       # Deterministic pilot & dev1000 sample manifests
│   └── tests/                         # Unit, audit recalculation, regeneration & release-hygiene tests
├── kaggle/                            # Kaggle GPU execution notebooks & job manager
├── outputs/
│   ├── charts/, classification*, svm_classification/  # Preserved Track A outputs
│   ├── kaggle_smoke_test/, qwen3_4b_pilot/, qwen3_4b_dev1000/  # Upstream LLM extraction artifacts
│   └── uncertainty_pr/                # Audited Track B metrics, predictions, figures & manifest
└── docs/
    ├── README.md                      # Categorized documentation index
    ├── pr/                            # Final revised course PDFs (Step_1..Step_4_Pattern_Recognition_Revised.pdf)
    └── *.md / *.docx / *.pdf          # Audit reports, compliance checklist, submission & release guides
```

### Key Guides & Reports
- [docs/README.md](docs/README.md) — Categorized index of all reports and revised course PDFs
- [CITATION.cff](CITATION.cff) — Machine-readable citation metadata
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md) — Exact environments, checksums, and verification vs. regeneration policy
- [CHANGELOG.md](CHANGELOG.md) — Versioned change log (`1.0.0-pr-course-submission`)
- [docs/academic_submission_guide.md](docs/academic_submission_guide.md) — Instructor / reviewer submission guide & release checklist
- [docs/experiment_index.md](docs/experiment_index.md) — Complete inventory of notebooks, scripts, datasets, outputs, figures, and tests
- [docs/final_pr_audit_report.md](docs/final_pr_audit_report.md) — Full 9-point audit report with recalculated metrics and statistical caveats
- [docs/assignment_compliance_checklist.md](docs/assignment_compliance_checklist.md) — Mapping to course assignments `01–05` & Lecture 7
- [docs/release_v1.0.0.md](docs/release_v1.0.0.md) — Release notes, proposed commit/tag commands, and open blockers
- [outputs/uncertainty_pr/reproducibility_manifest.json](outputs/uncertainty_pr/reproducibility_manifest.json) — Pinned SHA, environment versions, and input hashes

### GitHub Compatibility, Credentials & Licensing
- **GitHub File Size Compliance:** Largest file is `outputs/qwen3_4b_dev1000/whitebox_tensors.npz` (`45.23 MB`), strictly under GitHub's `50 MB` warning and `100 MB` hard limit. Cross-platform line endings and binary exclusions are configured in [.gitattributes](.gitattributes).
- **Credential Safety:** Automated secret scanning verified `0` API tokens, private keys, or credentials inside the repository (Kaggle auth resides externally in user profile storage).
- **Licensing & Third-Party Notices:** Original source code, original notebook code/markdown, tests, and documentation authored in this repository are licensed under **Apache-2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)). Third-party datasets and model artifacts retain their own licenses without relicensing (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)): **ARC-Challenge** and ARC-derived records remain under **CC BY-SA 4.0**, **CommonsenseQA** under **MIT**, and **Qwen3-4B-Instruct-2507** under **Apache-2.0** (weights not redistributed).
