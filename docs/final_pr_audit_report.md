# Final Pattern Recognition Assignment Audit Report (`dev1000`)

> **Development vs. Final Evaluation Boundary:** Every result in this report comes exclusively from `outputs/qwen3_4b_dev1000/` (`500` `CommonsenseQA` train + `500` `ARC-Challenge` train; `826` correct `y=0`, `174` incorrect `y=1`). **Zero additional LLM inference or Kaggle GPU execution was run.** Official `validation` and `test` splits remain completely untouched and reserved for future independent final evaluation. Original course notebooks (`notebooks/01–05`) and baseline outputs remain unmodified.

---

## Executive Summary of Audit Findings & Remediation

All 9 audit checks were completed across code inspection, independent prediction-level recalculation, notebook re-execution (`nbclient`), and automated verification (`experiments/tests/test_final_audit.py`):

1. **Hyperparameter-Selection Leakage Detected & Remediated (Check #4):**
   - **Finding:** In the pre-audit `04_model_evaluation_and_comparison.ipynb`, `modal_param(cv5["fold_params"])` extracted modal hyperparameters chosen across all 5 outer folds of the full `1,000`-item dataset and fed them into fixed-parameter `Random Subsampling`, `Bootstrap`, `LOOCV`, and `Learning Curves`. While Holdout (`80/20`) and `5-Fold Nested CV` were leak-free, reusing outer-CV modal hyperparameters slightly inflated fixed-param LOO AUROC (e.g., `RBF_SVM` appeared at `0.846` vs probability margin `0.840`).
   - **Fix:** Removed `modal_param` completely and replaced it with strictly **a priori default hyperparameters** (`DiscreteNBC(n_bins=4, alpha=1.0, uniform_prior=True)`, `TAN_BBN(n_bins=4, alpha=1.0, uniform_prior=True)`, `LinearSVM(C=1.0)`, `RBF_SVM(C=1.0, gamma='scale')`) across LOO, Bootstrap, Random Subsampling, and Learning Curves. Under leak-free LOO (`n=1,000`), `RBF_SVM` drops to `0.8263`, `LinearSVM` is `0.8389`, and `DiscreteNBC` is `0.8416` — virtually tied with `Simple_gb_prob_margin` (`0.8401`).
2. **Independent Prediction-Level Recalculation Verified (Check #2):**
   - Saved full prediction artifacts (`holdout_predictions.parquet`, `oof_primary_predictions.parquet`, `oof_predictions.parquet`, `loo_predictions.parquet`, `cross_domain_predictions.parquet`) and independently recomputed Confusion Matrices, Accuracy, Error Rate, Precision, Sensitivity, Specificity, FPR, Balanced Accuracy, F1, AUROC, and AP using raw `sklearn.metrics`. Maximum discrepancy across all protocols and all `24` `(feature_group, model)` pairs was `< 1e-9` (`0.00e+00`).
3. **Matched-Coverage Ambiguity Resolved (Checks #5 & #6):**
   - Separated **(A) Source-Calibrated Threshold Evaluation** (quantile thresholds fitted on training OOF scores, where actual Holdout coverage varies from `0.720` for `TAN_BBN` to `0.905` for `Simple_bb_verbal_conf` at nominal `0.80`) from **(B) Retrospective Matched-Coverage Evaluation** (exact top-$k$ acceptance matching coverage across all models on both Holdout `n=200` and OOF `n=1,000`, with explicit boundary tie averaging for `Simple_bb_verbal_conf`), reporting exact integer numerators and denominators (`TP, FP, TN, FN`).
4. **Statistical Significance vs. Probability Margin (Check #7):**
   - Paired bootstrap (`B=2,000`, `seed=42`) on identical 5-Fold Nested CV OOF predictions (`n=1,000`, `174` errors) shows **no statistically significant AUROC, AURC, or Selective Risk@0.80 improvement** for `LinearSVM` (`ΔAUROC = +0.0043`, 95% CI `[-0.0125, +0.0217]`, `p = 0.609`), `RBF_SVM` (`ΔAUROC = +0.0034`, 95% CI `[-0.0144, +0.0215]`, `p = 0.696`), or `DiscreteNBC` (`ΔAUROC = -0.0025`, 95% CI `[-0.0156, +0.0110]`, `p = 0.730`) over `Simple_gb_prob_margin` (`AUROC = 0.8401`, `AURC = 0.0519`, `SR@0.80 = 0.0950`). `TAN_BBN` is significantly worse (`ΔAUROC = -0.0348`, `p = 0.003`), and `Simple_bb_verbal_conf` is dramatically worse (`ΔAUROC = -0.2103`, `p < 0.001`).

---

## 1. Assignment & Lecture 7 Compliance + Independent Verification (Checks #1–#3)

Full mapping of every previous course assignment (`NB01–NB05`) and Lecture 7 item is documented in [assignment_compliance_checklist.md](assignment_compliance_checklist.md).

### 1.1 Corrected Evaluation Protocol Summary on `combined` (`65` Scalar Features)

| Model | Holdout (`n=200`) AUROC / AP / BAcc | 5-Fold Nested CV (`n=1,000` inner-tuned) Mean AUROC [95% CI] / Pooled OOF AUROC | RandSub ×20 (A Priori) AUROC ± SD | Bootstrap `B=100` (A Priori) AUROC [95% CI] | Exact LOO `n=1,000` (A Priori) AUROC / AP / BAcc / F1 |
|---|---:|---:|---:|---:|---:|
| `MajorityBaseline` | `0.5000` / `0.1750` / `0.5000` | `0.5000` `[0.500, 0.500]` / `0.5000` | `0.5000 ± 0.0000` | `0.5000` `[0.500, 0.500]` | `0.5000` / `0.1740` / `0.5000` / `0.0000` |
| `Simple_bb_verbal_conf` | `0.6413` / `0.2631` / `0.5801` | `0.6297` `[0.578, 0.681]` / `0.6298` | `0.6371 ± 0.0273` | `0.6307` `[0.583, 0.672]` | `0.6298` / `0.2474` / `0.5996` / `0.3442` |
| `Simple_gb_prob_margin` | `0.8795` / `0.5624` / `0.8087` | `0.8413` `[0.823, 0.860]` / `0.8401` | `0.8379 ± 0.0278` | `0.8405` `[0.805, 0.881]` | `0.8401` / `0.5086` / `0.7681` / `0.5325` |
| `DiscreteNBC` | `0.8940` / `0.5812` / **`0.8602`** | `0.8431` `[0.816, 0.871]` / `0.8376` | **`0.8406 ± 0.0268`** | **`0.8428`** `[0.809, 0.882]` | **`0.8416`** / `0.4737` / `0.7734` / `0.5489` |
| `TAN_BBN` | `0.8745` / **`0.6113`** / `0.6892` | `0.8064` `[0.795, 0.818]` / `0.8053` | `0.8144 ± 0.0310` | `0.8043` `[0.762, 0.846]` | `0.8166` / `0.4726` / `0.7061` / `0.4962` |
| `LinearSVM` | `0.8881` / `0.5750` / `0.8429` | `0.8459` `[0.831, 0.861]` / **`0.8444`** | `0.8362 ± 0.0285` | `0.7971` `[0.733, 0.843]` | `0.8389` / `0.4894` / **`0.7825`** / **`0.5562`** |
| `RBF_SVM` | **`0.8958`** / `0.5922` / `0.8511` | **`0.8466`** `[0.819, 0.874]` / `0.8435` | `0.8294 ± 0.0299` | `0.8119` `[0.774, 0.850]` | `0.8263` / `0.4604` / `0.7599` / `0.5309` |

**Key Methodological Observation (Why Tuned `C`/`gamma` Mattered for SVMs):**
- On `65` correlated features (`n=800..999`), untuned a priori SVMs (`LinearSVM C=1.0`, `RBF_SVM C=1.0, gamma='scale'`) overfit compared to stronger regularization (`C=0.01` for LinearSVM, `C=0.1, gamma=0.01` for RBF SVM selected inside inner CV folds), causing `Bootstrap AUROC` (`0.7971` and `0.8119`) and `LOO AUROC` (`0.8389` and `0.8263`) to drop relative to inner-tuned Nested CV (`0.8459` and `0.8466`). Meanwhile, `Learning Curves` confirm `RBF_SVM` and `LinearSVM` climb smoothly from `n=80` (`0.775` / `0.684`) to `n=800` (`0.829` / `0.821`), whereas `DiscreteNBC` stabilizes early (`0.836` at `n=80` → `0.844` at `n=800`).

### 1.2 Independent Holdout Confusion Matrix Check (`n=200`: `165` Correct `y=0`, `35` Incorrect `y=1`)

| Model | TN | FP | FN | TP | Acc | Err | Prec | Sens | Spec | FPR | BAcc | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MajorityBaseline` | `165` | `0` | `35` | `0` | `0.825` | `0.175` | `0.000` | `0.000` | `1.000` | `0.000` | `0.500` | `0.000` |
| `Simple_bb_verbal_conf` | `50` | `115` | `5` | `30` | `0.400` | `0.600` | `0.207` | `0.857` | `0.303` | `0.697` | `0.580` | `0.333` |
| `Simple_gb_prob_margin` | `116` | `49` | `3` | `32` | `0.740` | `0.260` | `0.395` | `0.914` | `0.703` | `0.297` | `0.809` | `0.552` |
| `DiscreteNBC` | `133` | `32` | `3` | `32` | `0.825` | `0.175` | `0.500` | `0.914` | `0.806` | `0.194` | **`0.860`** | **`0.646`** |
| `TAN_BBN` | `152` | `13` | `19` | `16` | **`0.840`** | **`0.160`** | **`0.552`** | `0.457` | **`0.921`** | **`0.079`** | `0.689` | `0.500` |
| `LinearSVM` | `132` | `33` | `4` | `31` | `0.815` | `0.185` | `0.484` | `0.886` | `0.800` | `0.200` | `0.843` | `0.626` |
| `RBF_SVM` | `130` | `35` | `3` | `32` | `0.810` | `0.190` | `0.478` | `0.914` | `0.788` | `0.212` | `0.851` | `0.627` |

*(All values independently verified `< 1e-9` from `holdout_predictions.parquet`.)*

---

## 2. Leakage Audit Across Preprocessing, Discretization, Tuning & Calibration (Check #4)

| Pipeline Stage | Leakage Risk Inspected | Actual Code & Data Verification |
|---|---|---|
| Feature Filtering (`data_loader.py`) | Zero-variance & gold-derived target proxies | Excludes gold NLL, target labels, correctness indicators, dataset/split metadata, constant columns; `validate_no_target_leakage` enforces column allow/block checks; `combined_no_optcount` removes `option_count` domain proxy. |
| Normalization (`NB02`, `build_linear_svm`, `build_rbf_svm`) | Scaling test statistics into train | `NB02` fits Min-Max, Z-Score, Decimal Scaling strictly on 80% training split (`n=800`); SVMs wrap `DropZeroVarianceTransformer -> StandardScaler` inside scikit-learn `Pipeline`, refitted per fold. |
| Discretization (`DiscreteNaiveBayes`, `TANBayesianNetwork`) | Global bin edges leaking test quantiles | `QuantileDiscretizer.fit` runs exclusively inside each classifier's `.fit(X_tr, y_tr)` on training folds only. |
| Hyperparameter Selection (`Holdout`, `5-Fold CV`, `Cross-Domain`) | Tuning on held-out test/OOF | `fit_nested_estimator` uses inner 3-fold `StratifiedKFold` strictly inside `X_tr, y_tr`. |
| Hyperparameter Selection (`LOOCV`, `Bootstrap`, `RandSub`, `LearningCurves`) | Reusing outer-CV modal params (`modal_param(cv5)`) | **Leak found & fixed:** Removed `modal_param`; all four fixed-param protocols now use strictly a priori defaults (`APRIORI_DEFAULT_PARAMS`). |
| Threshold Calibration (`SingleScoreEstimator`, `evaluate_source_calibrated_selective`) | Selecting selective cutoff $\tau$ on test quantiles | `SingleScoreEstimator` learns Youden threshold strictly inside training fold; `evaluate_source_calibrated_selective` learns quantile $\tau$ on training OOF scores (`n=800`). |

---

## 3. Selective Evaluation: Source-Calibrated vs. Genuinely Matched Coverage (Checks #5 & #6)

Two distinct evaluations are reported below at nominal coverage `0.80`, with exact numerators and denominators (`Actual Coverage = n_accepted / N`, `Selective Risk = FN / n_accepted`, `Missed Error Rate = FN / n_errors_total`, `Silent Failure Rate = FN / N`).

### 3A. Source-Calibrated Threshold Evaluation (`Holdout n=200`, `35` errors; $\tau$ calibrated on training OOF `80%` quantile)

Because training quantile thresholds shift on held-out scores (and tie heavily for discrete scores), **observed test coverage differs across models**:

| Model | $\tau_{\text{train}}$ | Coverage (Frac) | Selective Risk (Frac) | Missed Error Rate (Frac) | Silent Failure Rate (Frac) | Accepted `(TN, FN)` | Rejected `(TP, FP)` | Holdout AURC |
|---|---:|---|---|---|---:|---:|---:|---:|
| `Simple_bb_verbal_conf` | `0.0500` | `0.9050` (`181/200`) | `0.1436` (`26/181`) | `0.7429` (`26/35`) | `0.1300` (`26/200`) | `(155, 26)` | `(9, 10)` | `0.1203` |
| `Simple_gb_prob_margin` | `0.00023` | `0.7600` (`152/200`) | `0.0658` (`10/152`) | `0.2857` (`10/35`) | `0.0500` (`10/200`) | `(142, 10)` | `(25, 23)` | `0.0413` |
| `DiscreteNBC` | `0.99998` | `0.7550` (`151/200`) | `0.0530` (`8/151`) | `0.2286` (`8/35`) | `0.0400` (`8/200`) | `(143, 8)` | `(27, 22)` | `0.0370` |
| `TAN_BBN` | `0.1034` | `0.7200` (`144/200`) | `0.0486` (`7/144`) | `0.2000` (`7/35`) | `0.0350` (`7/200`) | `(137, 7)` | `(28, 28)` | `0.0420` |
| `LinearSVM` | `0.5487` | `0.7400` (`148/200`) | `0.0405` (`6/148`) | `0.1714` (`6/35`) | `0.0300` (`6/200`) | `(142, 6)` | `(29, 23)` | `0.0383` |
| `RBF_SVM` | `0.4600` | `0.7450` (`149/200`) | **`0.0336`** (`5/149`) | **`0.1429`** (`5/35`) | **`0.0250`** (`5/200`) | `(144, 5)` | `(30, 21)` | **`0.0359`** |

*(Notice why comparing `LinearSVM` at `74.0%` coverage against `Simple_gb_prob_margin` at `76.0%` coverage under a single "matched-coverage" label was misleading: `RBF_SVM` accepted `3` fewer items, and `TAN_BBN` accepted `8` fewer items than `Simple_gb_prob_margin`.)*

### 3B. Retrospective Genuinely Matched Coverage at Exact `80%`

#### On Holdout (`n=200`, `k = 160` accepted, `40` rejected, `35` errors total)
| Model | Exact Coverage | Boundary Ties | Selective Risk (`tie-avg` / `mergesort Frac`) | Missed Error Rate (`tie-avg` / `mergesort Frac`) | Silent Failure Rate (`tie-avg` / `mergesort Frac`) |
|---|---|---:|---|---|---|
| `Simple_bb_verbal_conf` | `0.8000` (`160/200`) | `126` (tied at `0.05`; `105` slots) | `0.1406` / `0.1500` (`24/160`) | `0.6429` / `0.6857` (`24/35`) | `0.1125` / `0.1200` (`24/200`) |
| `Simple_gb_prob_margin` | `0.8000` (`160/200`) | `1` (unique) | `0.0812` (`13/160`) | `0.3714` (`13/35`) | `0.0650` (`13/200`) |
| `DiscreteNBC` | `0.8000` (`160/200`) | `1` | `0.0812` (`13/160`) | `0.3714` (`13/35`) | `0.0650` (`13/200`) |
| `TAN_BBN` | `0.8000` (`160/200`) | `1` | `0.0875` (`14/160`) | `0.4000` (`14/35`) | `0.0700` (`14/200`) |
| `LinearSVM` | `0.8000` (`160/200`) | `1` | **`0.0688`** (`11/160`) | **`0.3143`** (`11/35`) | **`0.0550`** (`11/200`) |
| `RBF_SVM` | `0.8000` (`160/200`) | `1` | `0.0750` (`12/160`) | `0.3429` (`12/35`) | `0.0600` (`12/200`) |

#### On 5-Fold Nested CV Pooled OOF (`n=1,000`, `k = 800` accepted, `200` rejected, `174` errors total)
| Model | Exact Coverage | Boundary Ties | Selective Risk (`tie-avg` / `mergesort Frac`) | Missed Error Rate (`tie-avg` / `mergesort Frac`) | Silent Failure Rate (`tie-avg` / `mergesort Frac`) | OOF AURC |
|---|---|---:|---|---|---|---:|
| `Simple_bb_verbal_conf` | `0.8000` (`800/1000`) | `600` (`risk=0.05`) | `0.1510` / `0.1613` (`129/800`) | `0.6941` / `0.7414` (`129/174`) | `0.1208` / `0.1290` (`129/1000`) | `0.1196` |
| `Simple_gb_prob_margin` | `0.8000` (`800/1000`) | `1` | `0.0950` (`76/800`) | `0.4368` (`76/174`) | `0.0760` (`76/1000`) | `0.0519` |
| `DiscreteNBC` | `0.8000` (`800/1000`) | `1` | `0.0925` (`74/800`) | `0.4253` (`74/174`) | `0.0740` (`74/1000`) | `0.0522` |
| `TAN_BBN` | `0.8000` (`800/1000`) | `1` | `0.1063` (`85/800`) | `0.4885` (`85/174`) | `0.0850` (`85/1000`) | `0.0603` |
| `LinearSVM` | `0.8000` (`800/1000`) | `1` | `0.0938` (`75/800`) | `0.4310` (`75/174`) | `0.0750` (`75/1000`) | **`0.0488`** |
| `RBF_SVM` | `0.8000` (`800/1000`) | `1` | **`0.0900`** (`72/800`) | **`0.4138`** (`72/174`) | **`0.0720`** (`72/1000`) | `0.0504` |

At genuinely matched `80%` coverage on `n=1,000` OOF, `RBF_SVM` avoids `4` more silent errors than `Simple_gb_prob_margin` (`72` vs `76` out of `800` accepted; `9.00%` vs `9.50%`), a real but modest difference rather than a 2× reduction.

---

## 4. Paired Bootstrap Comparison vs. Probability Margin (Check #7)

Paired bootstrap (`B=2,000`, `seed=42`) on identical held-out predictions vs. `Simple_gb_prob_margin`:

| Eval Set | Model | $\Delta\text{AUROC}$ [95% CI] | $p_{\text{AUROC}}$ | $\Delta\text{AP}$ [95% CI] | $p_{\text{AP}}$ | $\Delta\text{AURC}$ [95% CI] | $p_{\text{AURC}}$ | $\Delta\text{SR@80}$ [95% CI] | $p_{\text{SR80}}$ |
|---|---|---|---:|---|---:|---|---:|---|---:|
| **OOF (`n=1,000`)** | `Simple_bb_verbal_conf` | `-0.2103 [-0.2538, -0.1656]` | `0.000` | `-0.2613 [-0.3324, -0.1999]` | `0.000` | `+0.0677 [+0.0492, +0.0869]` | `0.000` | `+0.0560 [+0.0422, +0.0722]` | `0.000` |
| **OOF (`n=1,000`)** | `DiscreteNBC` | `-0.0025 [-0.0156, +0.0110]` | `0.730` | `-0.0534 [-0.1103, -0.0026]` | `0.039` | `+0.0003 [-0.0045, +0.0053]` | `0.913` | `-0.0025 [-0.0125, +0.0088]` | `0.852` |
| **OOF (`n=1,000`)** | `TAN_BBN` | `-0.0348 [-0.0586, -0.0121]` | `0.003` | `-0.0609 [-0.1224, -0.0053]` | `0.032` | `+0.0085 [+0.0017, +0.0156]` | `0.012` | `+0.0113 [0.0000, +0.0275]` | `0.054` |
| **OOF (`n=1,000`)** | `LinearSVM` | `+0.0043 [-0.0125, +0.0217]` | `0.609` | `-0.0418 [-0.1008, +0.0165]` | `0.169` | `-0.0031 [-0.0089, +0.0023]` | `0.290` | `-0.0013 [-0.0113, +0.0088]` | `0.945` |
| **OOF (`n=1,000`)** | `RBF_SVM` | `+0.0034 [-0.0144, +0.0215]` | `0.696` | `-0.0228 [-0.0858, +0.0299]` | `0.383` | `-0.0014 [-0.0083, +0.0069]` | `0.666` | `-0.0050 [-0.0138, +0.0075]` | `0.590` |
| **Holdout (`n=200`)** | `DiscreteNBC` | `+0.0145 [-0.0117, +0.0405]` | `0.264` | `+0.0189 [-0.1201, +0.1424]` | `0.708` | `-0.0043 [-0.0128, +0.0017]` | `0.193` | `0.0000 [-0.0314, +0.0188]` | `0.741` |
| **Holdout (`n=200`)** | `LinearSVM` | `+0.0087 [-0.0186, +0.0393]` | `0.542` | `+0.0126 [-0.1310, +0.1241]` | `0.931` | `-0.0030 [-0.0114, +0.0039]` | `0.417` | `-0.0125 [-0.0375, +0.0188]` | `0.660` |
| **Holdout (`n=200`)** | `RBF_SVM` | `+0.0163 [-0.0096, +0.0437]` | `0.207` | `+0.0298 [-0.1065, +0.1451]` | `0.757` | `-0.0054 [-0.0140, +0.0008]` | `0.096` | `-0.0063 [-0.0313, +0.0188]` | `0.964` |

**Confidence Interval Limitations (Explicitly Documented):**
1. **Pooled OOF Dependence:** Resampling the `n=1,000` pooled 5-fold OOF array treats out-of-fold predictions as independent even though models across folds share `75%` of their training sets, slightly narrowing true variance. Even with that optimistic variance estimate, every 95% CI comparing `LinearSVM`, `RBF_SVM`, or `DiscreteNBC` against `Simple_gb_prob_margin` on AUROC, AURC, and SR@80 comfortably spans `0`.
2. **Holdout Small Positive Count:** On the `20%` holdout (`n=200`), there are only `35` positive errors (`n_pos=35`), giving wide CIs (`±0.026` to `±0.030` AUROC width and `±0.13` AP width).
3. **Scientific Conclusion:** On `dev1000`, multi-feature Pattern Recognition classifiers do **not** provide a statistically significant gain in ranking (`AUROC`), `AURC`, or matched-`80%` selective risk over `Simple_gb_prob_margin` alone; their practical advantages are (i) threshold/decision calibration yielding higher Holdout F1 (`0.646` for `DiscreteNBC`, `0.627` for `RBF_SVM` vs `0.552` for `Simple_gb_prob_margin`) and (ii) modest gains on specific sub-metrics (`AURC = 0.0488` vs `0.0519` for `LinearSVM`) that require an independent test set to confirm.

---

## 5. Cross-Domain Generalization Integrity (Check #8)

Verified via both code inspection (`evaluation.py::evaluate_cross_domain`) and an adversarial permutation test (`test_final_audit.py::test_cross_domain_uses_zero_target_domain_information`):
- In `CommonsenseQA -> ARC-Challenge`, corrupting target-domain `ARC-Challenge` rows `[50:500]` leaves source-selected hyperparameters and predictions on target rows `[0:50]` bitwise identical (`max |Δ| = 0.0`). Zero target-domain fitting, scaling, discretization, calibration, or hyperparameter selection occurs.
- Domain-shift findings (`combined_no_optcount` vs `greybox`):
  - `CommonsenseQA -> ARC-Challenge` (`n=500`, `54` errors): `DiscreteNBC` achieves `AUROC = 0.8837` (`BAcc = 0.8098`, `AP = 0.4919`), outperforming `Simple_gb_prob_margin` (`0.8779`) slightly, while `RBF_SVM` collapses on `64` combined features (`AUROC = 0.7581`, `BAcc = 0.6342`, `FPR = 0.639`) due to white-box/black-box scale shift, yet recovers completely on `19` `greybox` features (`AUROC = 0.8783`, `BAcc = 0.8053`).
  - `ARC-Challenge -> CommonsenseQA` (`n=500`, `120` errors): `Simple_gb_prob_margin` (`AUROC = 0.8021`) slightly leads `combined_no_optcount` models (`DiscreteNBC 0.7894`, `LinearSVM 0.7861`, `RBF_SVM 0.7861`), while `greybox` `DiscreteNBC` achieves `AUROC = 0.8074` (`AP = 0.5589`).

---

## 6. TAN Sparsity & Difficult Subgroup Investigation (Check #9)

### 6.1 TAN CPT Pre-Smoothing Zero-Count Sparsity (`n_train = 800`, `n_train_y1 = 139`)

| Feature Set | `n_bins` | Active Features | Root Feature | Total CPT Cells | Zero Cells (All) | Total Cells (`y=1`) | Zero Cells (`y=1`) | Median Count (`y=1`) |
|---|---:|---|---|---:|---:|---:|---:|---:|
| `greybox` | `3` | `19` | `gb_second_prob` | `308` | `107` (**`34.7%`**) | `154` | `63` (**`40.9%`**) | `3.0` |
| `greybox` | `4` | `19` | `gb_greedy_ans_tok_entropy` | `544` | `237` (**`43.6%`**) | `272` | `132` (**`48.5%`**) | `1.0` |
| `combined` | `3` | `65` | `gb_second_prob` | `1080` | `222` (`20.6%`) | `540` | `129` (`23.9%`) | `9.0` |
| `combined` | `4` | `65` | `gb_greedy_ans_tok_entropy` | `1812` | `479` (**`26.4%`**) | `906` | `267` (**`29.5%`**) | `4.0` |

With only `139` training errors in each `80/20` fold, conditioning each node $P(X_i \mid \text{pa}(X_i), Y=1)$ splits `139` positives into `4 × 4 = 16` cells (median `1.0` count per cell on `greybox n_bins=4`, `48.5%` empty `y=1` cells; `29.5%` empty on `combined n_bins=4`). Heavy Laplace smoothing (`alpha=1.0`) dominates sparse cells, making TAN overly conservative (`OOF Sensitivity = 0.419`, `OOF AUROC = 0.8053`). *(On `combined` n_bins=4, saturated binary/discrete features drop effective cardinalities below 4 in some nodes, which explains why `greybox` continuous features exhibit higher relative sparsity.)*

### 6.2 Low Option-Token Probability Mass & Reference/Argmax Disagreement (`n=1,000`, All Retained)

- **`gb_option_mass_in_vocab < 0.10`:** `19/1,000` samples (`1.9%`), `6/19` errors (`31.6%` error rate vs `17.1%` baseline).
- **`gb_matches_ref == 0` (first-token greedy argmax disagrees with extracted answer):** `19/1,000` samples (`1.9%`), `14/19` errors (`73.7%` error rate).

Across 5-Fold Nested CV OOF (`combined`):
- `RBF_SVM`: `1.000` recall (`6/6`) on low option-mass errors (`AUROC = 0.769` inside subgroup) and `1.000` recall (`14/14`) on disagreement errors; excluding low-mass items barely changes overall AUROC (`0.8435 -> 0.8430`).
- `LinearSVM` & `DiscreteNBC`: `0.833` recall (`5/6`) on low option-mass errors and `1.000` recall (`14/14`) on disagreement errors; excluding low-mass items changes AUROC from `0.8444 -> 0.8464` and `0.8376 -> 0.8385`.
- Because models handle both subgroups cleanly and keeping them preserves real-world failure modes (especially high-error `gb_matches_ref == 0` items), **all `1,000` samples are retained without filtering**.

---

## 7. Reproducibility & Test Verification

- **Manifest:** `outputs/uncertainty_pr/reproducibility_manifest.json` pins `Qwen/Qwen3-4B-Instruct-2507` SHA `cdbee75f17c01a7cc42f958dc650907174af0554`, Python `3.13.1`, `scikit-learn 1.8.0`, `numpy 2.3.5`, `pandas 2.3.3`, `scipy 1.17.0`, `pyarrow 23.0.1`, random seed `42`, and input SHA-256 checksums.
- **Automated Audit Suite:** `experiments/tests/test_final_audit.py` independently verifies all metric recalculations (`< 1e-9`), selective numerator/denominator identities, zero target-domain leakage in `evaluate_cross_domain`, absence of `modal_param` in NB04, manifest integrity, and preservation of `notebooks/01–05`.
