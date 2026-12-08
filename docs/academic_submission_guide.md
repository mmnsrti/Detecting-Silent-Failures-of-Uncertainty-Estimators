# Academic Submission Guide — Pattern Recognition Course Project

**Status:** Development Results Frozen & Audited (`dev1000`) | **Target Release Tag (Pending Approval):** `v1.0.0-pr-course-submission`

---

## 1. Purpose & Scope Declaration

This repository supports **two distinct Pattern Recognition tracks**:
- **Track A (Original Baseline, Preserved):** Dataset-source classification (`CommonsenseQA` vs. `ARC-Challenge`) across `14,692` questions using structural text features (`notebooks/01–05`, `outputs/`).
- **Track B (Revised Course Project, Audited & Frozen):** Binary LLM error detection (`y = 0` correct vs. `y = 1` incorrect) on `Qwen/Qwen3-4B-Instruct-2507` (`FP16`, `dev1000` `train`-split sample, `826` correct / `174` errors) across `notebooks/uncertainty_pr/01–04` and `outputs/uncertainty_pr/`.

> **Important Boundaries:** No new LLM inference or model tuning is included. The earlier `40`-question pilot (`qwen3_4b_pilot`) used `20` items each from `CommonsenseQA` and `ARC-Challenge` `validation` (`seed=42`); all remaining `validation` items (`1,201` CSQA, `279` ARC) and all `test` splits remain completely untouched and reserved for future independent final validation.

---

## 2. Recommended Grading / Review Sequence (Professor's Course Order)

1. **Assignment 1 — Numerical Dataset Preparation:**  
   Review [01_prepare_uncertainty_features.ipynb](../notebooks/uncertainty_pr/01_prepare_uncertainty_features.ipynb), [Step_1_Pattern_Recognition_Revised.pdf](pr/Step_1_Pattern_Recognition_Revised.pdf), and [dev1000_data_audit.md](dev1000_data_audit.md). Inspect `outputs/uncertainty_pr/01_data/feature_catalog.csv` and `low_mass_and_disagreement_audit.json`.
2. **Assignments 2 & 3 — Statistical Analysis, Distributions & Three Normalizations:**  
   Review [02_statistics_and_normalization.ipynb](../notebooks/uncertainty_pr/02_statistics_and_normalization.ipynb) and [Step_2_Pattern_Recognition_Revised.pdf](pr/Step_2_Pattern_Recognition_Revised.pdf). Inspect `outputs/uncertainty_pr/02_stats_norm/descriptive_statistics.csv`, `empirical_rule_vs_normal.csv`, `correct_vs_incorrect_stats.csv`, `correct_vs_incorrect_distributions.png`, `normalization_comparison.csv`, and `normalization_comparison.png`.
3. **Assignments 4 & 5 — Pearson Correlation, Discrete NBC, TAN BBN & Linear/RBF SVM:**  
   Review [03_uncertainty_classification.ipynb](../notebooks/uncertainty_pr/03_uncertainty_classification.ipynb) and [Step_3_Pattern_Recognition_Revised.pdf](pr/Step_3_Pattern_Recognition_Revised.pdf). Inspect `pearson_heatmap_train.png`, `feature_group_comparison_cv.csv`, `tan_structure.png`, `tan_cpt_sparsity.csv`, and `difficult_subgroups_audit.csv`.
4. **Lecture 7 — Comprehensive Model Evaluation, Cross-Domain Shift & Risk-Coverage:**  
   Review [04_model_evaluation_and_comparison.ipynb](../notebooks/uncertainty_pr/04_model_evaluation_and_comparison.ipynb) and [Step_4_Pattern_Recognition_Revised.pdf](pr/Step_4_Pattern_Recognition_Revised.pdf). Inspect `holdout_metrics.csv`, `kfold_cv_metrics.csv`, `loo_metrics.csv`, `bootstrap_metrics.csv`, `random_subsampling_metrics.csv`, `learning_curves.png`, `roc_curves_oof.png`, `cross_domain_metrics.csv`, `source_calibrated_selective_eval.csv`, `retrospective_matched_coverage_oof.csv`, `paired_bootstrap_vs_margin.csv`, and [reproducibility_manifest.json](../outputs/uncertainty_pr/reproducibility_manifest.json).
5. **Compliance & Final Audit Summary:**  
   Review [assignment_compliance_checklist.md](assignment_compliance_checklist.md) and [final_pr_audit_report.md](final_pr_audit_report.md).

---

## 3. Offline Reproduction & Verification Commands

All notebooks and audit calculations can be verified locally on CPU without network access or Kaggle GPU execution:

```powershell
# 1. Run full offline verification suite (non-destructive, zero network calls)
pytest -v experiments/tests/ test_notebooks_execution.py test_download_datasets.py

# 2. (Optional) Run only the independent prediction-level audit suite
pytest -v experiments/tests/test_final_audit.py
```

- `test_final_audit.py` independently recomputes Confusion Matrices, Accuracy, Error Rate, Precision, Sensitivity, Specificity, FPR, Balanced Accuracy, F1, AUROC, and AP directly from saved Parquet predictions (`< 1e-9` tolerance), verifies exact numerator/denominator identities, tests zero target-domain leakage in cross-domain evaluation, and confirms zero `modal_param` leakage in `NB04`.
- `reproducibility_manifest.json` pins model revision SHA `cdbee75f17c01a7cc42f958dc650907174af0554`, seed `42`, library versions, hyperparameter policies, and SHA-256 input checksums.

---

## 4. Release Readiness Checklist (GitHub Compatibility, Credentials & Licensing)

| Check | Status | Notes |
|---|---|---|
| **GitHub File Size Limit** | PASS | Largest file in workspace is `outputs/qwen3_4b_dev1000/whitebox_tensors.npz` at `45.23 MB` (below GitHub's `50 MB` warning and `100 MB` hard limit). |
| **Credential & Secret Scan** | PASS | `0` API keys, Kaggle tokens (`KGAT_*`), HF tokens (`hf_*`), or `.pem`/`.key` files exist inside the repository; `.gitignore` ignores `.env`, `kaggle.json`, `access_token`, and `.kaggle/`. |
| **Original Files Preserved** | PASS | `notebooks/01–05`, `datasets/`, raw baseline `outputs/`, and `outputs/qwen3_4b_dev1000/` are untouched. |
| **Repository License & Notices** | PASS | Root `LICENSE` (`Apache-2.0` for original code/docs), `NOTICE`, and `THIRD_PARTY_NOTICES.md` (`MIT`, `CC BY-SA 4.0`, `Apache-2.0`) added. Research proposal PDF (`Detecting Silent Failures of Uncertainty Estimators.pdf`) and course write-ups (`docs/*.docx|*.pdf`) are repository-owned. |
| **Git Commit / Tag / Push** | HELD FOR APPROVAL | Working tree contains untracked/modified project deliverables; nothing has been committed or pushed. |
