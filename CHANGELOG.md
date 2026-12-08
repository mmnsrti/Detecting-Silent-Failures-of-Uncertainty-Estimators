# Changelog

All notable changes for the Pattern Recognition course project release are recorded here.

## [Unreleased]

### Added & Changed
- Added [CITATION.cff](CITATION.cff), GitHub Actions offline verification workflow [.github/workflows/ci.yml](.github/workflows/ci.yml), and categorized documentation index [docs/README.md](docs/README.md).
- Integrated revised Pattern Recognition course report PDFs (`docs/pr/Step_1..4_Pattern_Recognition_Revised.pdf`) into [README.md](README.md), [docs/academic_submission_guide.md](docs/academic_submission_guide.md), [docs/experiment_index.md](docs/experiment_index.md), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Added concise Repository Structure diagram and status badges to [README.md](README.md).

## [1.0.0-pr-course-submission] - 2026-12-05 (Commit `9954bf9`)

### Added
- **Revised LLM Error-Detection Pipeline (`notebooks/uncertainty_pr/01–04` & `experiments/pr_uncertainty/`):**
  - Replaced dataset-source classification with binary LLM error detection (`y = 0` correct, `y = 1` incorrect) on `dev1000` (`500` `CommonsenseQA` train + `500` `ARC-Challenge` train; `826` correct / `174` errors) extracted from `Qwen/Qwen3-4B-Instruct-2507` (`FP16`, pinned SHA `cdbee75f17c01a7cc42f958dc650907174af0554`).
  - Implemented all course assignments (`NB01–NB05`) and Lecture 7 protocols (`Holdout 80/20`, `5-Fold Nested CV`, `Random Subsampling ×20`, `Bootstrap B=100`, `Exact LOO n=1,000`, `Learning Curves`, `ROC/AUROC`, `Confusion Matrices`, `Cross-Domain CSQA ↔ ARC`).
  - Added saved prediction Parquet files (`holdout_predictions.parquet`, `oof_primary_predictions.parquet`, `oof_predictions.parquet`, `loo_predictions.parquet`, `cross_domain_predictions.parquet`) and [outputs/uncertainty_pr/reproducibility_manifest.json](outputs/uncertainty_pr/reproducibility_manifest.json).
- **Final Audit & Statistical Remediation:**
  - Switched non-nested fixed-hyperparameter protocols (`LOO`, `Bootstrap`, `Random Subsampling`, `Learning Curves`) to strictly **a priori default hyperparameters**, eliminating outer-CV modal-parameter selection leakage.
  - Separated **Source-Calibrated** threshold evaluation ([source_calibrated_selective_eval.csv](outputs/uncertainty_pr/04_evaluation/source_calibrated_selective_eval.csv)) from **Retrospective Genuinely Matched Coverage** ([retrospective_matched_coverage_holdout.csv](outputs/uncertainty_pr/04_evaluation/retrospective_matched_coverage_holdout.csv), [retrospective_matched_coverage_oof.csv](outputs/uncertainty_pr/04_evaluation/retrospective_matched_coverage_oof.csv)) with exact integer numerators and denominators.
  - Added paired bootstrap comparisons (`B = 2,000`, `seed = 42`) against `Simple_gb_prob_margin` ([paired_bootstrap_vs_margin.csv](outputs/uncertainty_pr/04_evaluation/paired_bootstrap_vs_margin.csv)), documenting that no multi-feature classifier achieves a statistically established improvement in AUROC, AURC, or Selective Risk@0.80 over Probability Margin on `dev1000` (`LinearSVM p = 0.609`, `RBF_SVM p = 0.696`, `DiscreteNBC p = 0.730`; `TAN_BBN` significantly worse at `p = 0.003` due to CPT sparsity).
  - Documented `dev1000` development-only scope (official `validation` and `test` splits remain untouched).
- **Licensing, Reproducibility & Verification:**
  - Added Apache-2.0 [LICENSE](LICENSE), [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [.gitattributes](.gitattributes), [requirements-lock.txt](requirements-lock.txt), [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [docs/academic_submission_guide.md](docs/academic_submission_guide.md), [docs/experiment_index.md](docs/experiment_index.md), [docs/final_pr_audit_report.md](docs/final_pr_audit_report.md), [docs/assignment_compliance_checklist.md](docs/assignment_compliance_checklist.md), and [docs/release_v1.0.0.md](docs/release_v1.0.0.md).
  - Made `test_download_datasets.py::test_corrupt_file_auto_recovery` completely non-destructive using `tmp_path` + `monkeypatch`.
  - Preserved notebook markdown methodology, LaTeX formulas, explanations, and limitations in `experiments/pr_uncertainty/notebook_docs.py` verified by `experiments/tests/test_notebook_regeneration.py`, plus release checks in `experiments/tests/test_release_hygiene.py`.

### Preserved Unchanged
- Original Track A course baseline notebooks (`notebooks/01–05`), raw `datasets/**`, raw Kaggle outputs (`outputs/qwen3_4b_dev1000/`, `outputs/qwen3_4b_pilot/`, `outputs/kaggle_smoke_test/`), and baseline `outputs/**`.
