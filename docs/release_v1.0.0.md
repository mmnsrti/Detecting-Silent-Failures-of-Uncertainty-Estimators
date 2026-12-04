# Release Notes — `v1.0.0-pr-course-submission`

**Status:** Prepared and verified offline; awaiting explicit user approval before `git commit`, `git tag`, or `git push`.

---

## 1. Release Summary

This release freezes the **Pattern Recognition Course Project** after full independent audit and remediation:
- **Track A (Original Course Baseline, Preserved):** Dataset-source classification (`CommonsenseQA` vs. `ARC-Challenge`) in `notebooks/01–05` remains unmodified.
- **Track B (Revised LLM Error-Detection Pipeline, Frozen & Audited):** Binary prediction of incorrect `Qwen/Qwen3-4B-Instruct-2507` answers (`0 = correct`, `1 = incorrect`) across `dev1000` (`500` CSQA `train` + `500` ARC `train`; `826` correct / `174` errors) in `notebooks/uncertainty_pr/01–04`.
- **Key Scientific Takeaways (Development Set Only):**
  - Leak-free evaluation removes `modal_param` tuning from `LOO`, `Bootstrap`, `Random Subsampling`, and `Learning Curves` (strictly using a priori defaults).
  - Source-calibrated thresholds (`source_calibrated_selective_eval.csv`) and genuinely matched top-$k$ coverage (`retrospective_matched_coverage_{holdout,oof}.csv`) are reported separately with exact numerators and denominators.
  - Paired bootstrap tests (`B = 2,000` on `n = 1,000` OOF) show **no statistically established improvement** over `Simple_gb_prob_margin` (`AUROC = 0.8401`): `LinearSVM` ($+0.0043, p = 0.609$), `RBF_SVM` ($+0.0034, p = 0.696$), `DiscreteNBC` ($-0.0025, p = 0.730$), while `TAN_BBN` is significantly worse ($-0.0348, p = 0.003$) due to CPT sparsity.
  - **Evaluation Split Distinction:** The earlier `40`-question pilot (`qwen3_4b_pilot`) sampled `20` items each from `CommonsenseQA` and `ARC-Challenge` `validation` (`seed=42`); all remaining `validation` items (`1,201` CSQA, `279` ARC) and all `test` splits (`1,172` ARC labeled, `1,140` CSQA unlabeled) remain untouched for independent final evaluation.

---

## 2. Selective Git Staging Plan (Not Executed)

Stage **only** verified release files (`0` credentials, `0` personal paths, all `< 50 MiB`):

```powershell
# 1. Stage modified tracked files
git add .gitignore README.md requirements.txt test_download_datasets.py

# 2. Stage new root licensing, line-ending & reproducibility files
git add .gitattributes LICENSE NOTICE THIRD_PARTY_NOTICES.md REPRODUCIBILITY.md CHANGELOG.md requirements-lock.txt

# 3. Stage audited code, tests, Kaggle runners, notebooks & frozen outputs
git add docs/ experiments/ kaggle/ notebooks/uncertainty_pr/ outputs/kaggle_smoke_test/ outputs/qwen3_4b_pilot/ outputs/qwen3_4b_dev1000/ outputs/uncertainty_pr/
```

**Explicitly Excluded from Staging / Ignored:**
- `.pytest_cache/`, `__pycache__/`, `datasets/*/.cache/`, `.kaggle/`, `*.tmp`, `.env*` (ignored via `.gitignore`).
- Untouched tracked baseline files (`notebooks/01–05`, `datasets/**`, `outputs/charts/`, `outputs/classification*`, `outputs/svm_classification/`, `Detecting Silent Failures of Uncertainty Estimators.pdf`) remain preserved as-is.

### Proposed Commit, Tag & Push Commands (Awaiting Approval)
```powershell
git commit -m "release: v1.0.0-pr-course-submission — frozen PR course project, audit, licensing"
git tag -a v1.0.0-pr-course-submission -m "Pattern Recognition course submission (dev1000 audited & frozen)"
git push origin HEAD --follow-tags
```

---

## 3. Genuine Pre-Release Considerations

1. **Authorship & Embedded Content Confirmation:** `Detecting Silent Failures of Uncertainty Estimators.pdf` (research proposal) and `docs/*.docx|*.pdf` (course write-ups) are repository-owned; confirm no restricted third-party figures are embedded before public release.
2. **Retained Legacy Archives:** `outputs.zip` (`1.52 MB`), `outputs/classification_v3.zip`, and `outputs/svm_classification.zip` (duplicates of tracked baseline directories) remain preserved; optionally prune in a future cleanup commit.
3. **Deferred Independent Evaluation:** Final evaluation on the untouched `validation` (`1,201` CSQA / `279` ARC) and `test` (`1,172` ARC / `1,140` CSQA) splits remains intentionally deferred.
