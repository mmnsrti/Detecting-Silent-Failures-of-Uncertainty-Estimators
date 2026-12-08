# Complete Repository & Experiment Index

Complete inventory of frozen course baselines, Kaggle LLM extraction runs, audited Pattern Recognition notebooks, saved predictions, figures, documentation, and test suites.

---

## 1. Datasets & Raw Artifacts (Preserved Untouched)

| Item | Path | Details |
|---|---|---|
| **ARC-Challenge Parquet** | `datasets/arc_challenge/ARC-Challenge/` | `train` (`1,119`), `validation` (`299`), `test` (`1,172`) |
| **CommonsenseQA Parquet** | `datasets/commonsense_qa/data/` | `train` (`9,741`), `validation` (`1,221`), `test` (`1,140`, unlabeled) |
| **Original Course Reference PDF** | `Detecting Silent Failures of Uncertainty Estimators.pdf` | Reference course/research paper (`~0.37 MB`) |

---

## 2. Track A — Original Course Baseline (`Dataset-Source Classification`)

| Stage / Notebook | Code / Output Location | Key Artifacts |
|---|---|---|
| **NB01 Feature Extraction** | `notebooks/01_prepare_numeric_features.ipynb` → `outputs/numeric_features.csv` | `14,692` samples, `4` structural text features |
| **NB02 Stats & Empirical Rule** | `notebooks/02_statistics_and_distributions.ipynb` → `outputs/charts/` | `descriptive_statistics.csv`, `quartile_intervals.csv`, `empirical_rule_vs_normal.csv`, `16` PNG charts |
| **NB03 Three Normalizations** | `notebooks/03_three_normalizations.ipynb` | `normalized_features.csv`, `normalization_parameters.csv`, `normalization_quality_checks.csv` |
| **NB04 Pearson & BBN/TAN** | `notebooks/04_pearson_bbn_classification_corrected.ipynb`, `04_pearson_bbn_classification_rewritten.ipynb` → `outputs/classification*` | Pearson matrices, CMI TAN graphs, confusion matrices |
| **NB05 Linear & RBF SVM** | `notebooks/05_svm_classification.ipynb` → `outputs/svm_classification/` | `classifier_comparison_test.csv`, `svm_experiment_summary.json`, confusion matrices |
| **Track A Automation & Tests** | `download_datasets.py`, `execute_notebooks.py`, `test_download_datasets.py`, `test_notebooks_execution.py` | Baseline data download & execution test suites |

---

## 3. Upstream Kaggle LLM Feature-Extraction Experiments (Completed & Frozen)

| Experiment | Config & Generator | Kaggle Files | Output Artifacts | Measured Outcome |
|---|---|---|---|---|
| **Kaggle GPU Smoke Test** | `kaggle/submit_and_fetch.py` | `kaggle/smoke_test/{smoke_test.ipynb, kernel-metadata.json}` | `outputs/kaggle_smoke_test/smoke_test_result.json` | Verified `2 × Tesla T4`, `torch 2.11.0+cu130`, `matmul_ok: true` |
| **40-Question Pilot (`qwen3_4b_pilot`)** | `experiments/configs/{qwen3_4b_pilot.json, pilot_sample_40.json}`, `experiments/{prepare_pilot_subset.py, build_kaggle_pilot.py}` | `kaggle/qwen3_4b_pilot/{qwen3_4b_pilot.ipynb, kernel-metadata.json}` | `outputs/qwen3_4b_pilot/{pilot_records.csv, pilot_records.jsonl, pilot_summary.json, pilot_tensors.npz}` | `20` CSQA val + `20` ARC val, `FP16`, `7.65 GB` peak VRAM, `124.67 s` |
| **1,000-Question Dev Extraction (`qwen3_4b_dev1000`)** | `experiments/configs/{qwen3_4b_dev1000.json, dev_sample_1000.json}`, `experiments/{prepare_dev_subset.py, build_kaggle_dev1000.py, parsing_and_metrics.py}` | `kaggle/qwen3_4b_dev1000/{qwen3_4b_dev1000.ipynb, kernel-metadata.json}` | `outputs/qwen3_4b_dev1000/{features_blackbox, features_greybox, features_whitebox, features_structural, targets}.{csv, parquet}`, `whitebox_tensors.npz` (`45.23 MB`), `raw_responses.jsonl`, `dev_summary.json` | `500` CSQA train + `500` ARC train (`K=10`), `2 × Tesla T4` (`1404.11 s`), pinned SHA `cdbee75f17c01a7cc42f958dc650907174af0554` |

---

## 4. Track B — Revised LLM Error-Detection Pipeline (`notebooks/uncertainty_pr/` & `outputs/uncertainty_pr/`)

Shared pure-Python package: `experiments/pr_uncertainty/{__init__.py, data_loader.py, models.py, evaluation.py, build_and_run_notebooks.py}`.

| Notebook & Course Mapping | Tabular / JSON Outputs | Figures |
|---|---|---|
| **NB01** (`01_prepare_uncertainty_features.ipynb` — Assignment 1) | `01_data/{class_distribution.csv, data_audit_summary.json, feature_catalog.csv, low_mass_and_disagreement_audit.json, uncertainty_features_clean.csv, uncertainty_features_clean.parquet}` | — |
| **NB02** (`02_statistics_and_normalization.ipynb` — Assignments 2 & 3) | `02_stats_norm/{descriptive_statistics.csv, empirical_rule_vs_normal.csv, correct_vs_incorrect_stats.csv, normalization_comparison.csv, redundant_pairs_train.csv}` | `02_stats_norm/{correct_vs_incorrect_distributions.png, normalization_comparison.png}` |
| **NB03** (`03_uncertainty_classification.ipynb` — Assignments 4 & 5) | `03_classification/{pearson_train_matrix.csv, pearson_target_correlations.csv, simple_estimators_cv.csv, feature_group_comparison_cv.csv, oof_predictions.parquet, tan_structure_edges.csv, tan_cpt_sparsity.csv, difficult_subgroups_audit.csv}` | `03_classification/{pearson_heatmap_train.png, feature_group_comparison.png, tan_structure.png}` |
| **NB04** (`04_model_evaluation_and_comparison.ipynb` — Lecture 7 & Audit) | `04_evaluation/{holdout_metrics.csv, holdout_predictions.parquet, kfold_cv_metrics.csv, oof_primary_predictions.parquet, random_subsampling_metrics.csv, bootstrap_metrics.csv, loo_metrics.csv, loo_predictions.parquet, learning_curves.csv, cross_domain_metrics.csv, cross_domain_predictions.parquet, source_calibrated_selective_eval.csv, matched_coverage_silent_failures.csv, retrospective_matched_coverage_holdout.csv, retrospective_matched_coverage_oof.csv, risk_coverage_aurc.csv, paired_bootstrap_vs_margin.csv}` + `outputs/uncertainty_pr/reproducibility_manifest.json` | `04_evaluation/{roc_curves_holdout.png, confusion_matrices_holdout.png, roc_curves_oof.png, learning_curves.png, cross_domain_comparison.png, risk_coverage_curves.png, paired_bootstrap_vs_margin.png}` |

| **Shared Module Files (`Track B`)** | `experiments/pr_uncertainty/{__init__.py, data_loader.py, models.py, evaluation.py, build_and_run_notebooks.py, notebook_docs.py}` |

---

## 5. Documentation, Licensing, Release & Verification Test Suites

| Category | Files |
|---|---|
| **Licensing, CI & Release Metadata** | `LICENSE` (`Apache-2.0`), `NOTICE`, `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, `.github/workflows/ci.yml`, `.gitattributes`, `requirements.txt`, `requirements-lock.txt`, `REPRODUCIBILITY.md`, `CHANGELOG.md` |
| **Revised Course Assignment PDFs (`docs/pr/`)** | `docs/pr/{Step_1_Pattern_Recognition_Revised.pdf, Step_2_Pattern_Recognition_Revised.pdf, Step_3_Pattern_Recognition_Revised.pdf, Step_4_Pattern_Recognition_Revised.pdf}` |
| **Setup & Pilot Reports** | `docs/{kaggle_gpu_setup_and_troubleshooting.md, qwen3_4b_pilot_methodology.md, qwen3_4b_pilot_report.md, pilot_audit.md, silent_failure_protocol.md}` |
| **Dev1000 & PR Audit Reports** | `docs/{qwen3_4b_dev1000_report.md, dev1000_data_audit.md, uncertainty_pr_report.md, assignment_compliance_checklist.md, final_pr_audit_report.md}` |
| **Submission & Release Guides** | `README.md`, `docs/{README.md, academic_submission_guide.md, experiment_index.md, progress_and_decisions.md, release_v1.0.0.md}` |
| **Course Write-up Drafts (Preserved)** | `docs/{Detecting_Silent_Failures_Final_Updated.docx, Detecting_Silent_Failures_SVM_Compact_Final.docx, Detecting_Silent_Failures_SVM_Compact_Final.pdf, Detecting_Silent_FailuresPearson_BBN_NBC_Performance_Analysis.pdf}` |
| **Pytest Suites (All Offline)** | `test_download_datasets.py`, `test_notebooks_execution.py`, `experiments/tests/{test_pilot_pipeline.py, test_job_management.py, test_dev1000_pipeline.py, test_uncertainty_pr.py, test_final_audit.py, test_notebook_regeneration.py, test_release_hygiene.py}` |
| **Retained Duplicate / Empty Artifacts (Preservation Policy)** | `outputs.zip`, `outputs/classification_v3.zip`, `outputs/svm_classification.zip` (archive duplicates of tracked `outputs/`), `outputs/uncertainty_pr/04_evaluation/matched_coverage_silent_failures.csv` (byte-identical backward-compatibility copy of `source_calibrated_selective_eval.csv`), and empty directory `outputs/qwen3_4b_dev1000_prev/` |
