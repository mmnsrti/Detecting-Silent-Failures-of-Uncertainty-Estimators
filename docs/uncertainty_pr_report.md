# Pattern Recognition Experiments on Real LLM Uncertainty Data (`dev1000`)

> **Scope Distinction:** Original course notebooks (`notebooks/01–05`) and `outputs/` (`charts/`, `classification/`, `svm_classification/`) perform **dataset-source classification** (`CommonsenseQA` vs `ARC-Challenge`) and remain completely preserved. This separate series (`notebooks/uncertainty_pr/01–04` and `outputs/uncertainty_pr/`) implements **LLM error detection** (`0 = correct`, `1 = incorrect`) on `Qwen/Qwen3-4B-Instruct-2507` (`outputs/qwen3_4b_dev1000/`). **These are development-set measurements (`n = 1,000` train-split items), not final test conclusions.**

## 1. Notebooks & Reproducible Artifacts

1. [01_prepare_uncertainty_features.ipynb](../notebooks/uncertainty_pr/01_prepare_uncertainty_features.ipynb) → [outputs/uncertainty_pr/01_data/](../outputs/uncertainty_pr/01_data/)
   - Verified 1-to-1 `sample_uid` join across all `1,000` items (`826` correct `y=0`, `174` incorrect `y=1`; `ARC-Challenge`: `446/54`, `CommonsenseQA`: `380/120`), zero nulls, zero target leakage, and low option-mass / ref-argmax disagreement diagnostics ([docs/dev1000_data_audit.md](dev1000_data_audit.md)).
2. [02_statistics_and_normalization.ipynb](../notebooks/uncertainty_pr/02_statistics_and_normalization.ipynb) → [outputs/uncertainty_pr/02_stats_norm/](../outputs/uncertainty_pr/02_stats_norm/)
   - Descriptive statistics, empirical rule vs normal, `y=0` vs `y=1` distribution tests (`correct_vs_incorrect_stats.csv`, `correct_vs_incorrect_distributions.png`), train-fitted Min-Max/Z-Score/Decimal normalizations (`normalization_comparison.csv`), and redundancy diagnostics (`|r| >= 0.98`).
   - Strongest single separators (`|Cohen's d|`, `Mann-Whitney p`): `gb_ref_logit_margin` (`d = -1.486`, `p = 2.54e-45`), `gb_logit_margin` (`d = -1.481`), `wb_mlp_l35_out_max_abs` (`d = +1.173`, `p = 5.83e-38`), `wb_mlp_l35_out_l2` (`d = +1.035`), `gb_entropy` (`d = +0.982`), `wb_hs_l27_norm` (`d = -0.939`).
3. [03_uncertainty_classification.ipynb](../notebooks/uncertainty_pr/03_uncertainty_classification.ipynb) → [outputs/uncertainty_pr/03_classification/](../outputs/uncertainty_pr/03_classification/)
   - Training-split Pearson correlation (`pearson_train_matrix.csv`, `pearson_heatmap_train.png`), TAN MST structure (`tan_structure_edges.csv`, `tan_structure.png`), TAN CPT sparsity audit (`tan_cpt_sparsity.csv`), difficult subgroup sensitivity (`difficult_subgroups_audit.csv`), and 5-fold nested CV across all feature groups (`feature_group_comparison_cv.csv`, `simple_estimators_cv.csv`).
4. [04_model_evaluation_and_comparison.ipynb](../notebooks/uncertainty_pr/04_model_evaluation_and_comparison.ipynb) → [outputs/uncertainty_pr/04_evaluation/](../outputs/uncertainty_pr/04_evaluation/)
   - Full Lecture 7 evaluation (`Holdout 80/20`, `Random Subsampling ×20`, `5-Fold Nested CV`, `Leave-One-Out`, `Bootstrap B=100`, `Learning Curves`, `ROC/AUROC`, `Confusion Matrices`), `Cross-Domain Generalization` (`CSQA ↔ ARC`), **separately reported** `Source-Calibrated` vs. `Retrospective Matched-Coverage` selective evaluation, `Paired Bootstrap vs. Probability Margin` (`B=2,000`), saved predictions (`*.parquet`), and `reproducibility_manifest.json`. See [final_pr_audit_report.md](final_pr_audit_report.md) and [assignment_compliance_checklist.md](assignment_compliance_checklist.md).

## 2. Feature-Group Comparison (5-Fold Stratified Nested CV, `n = 1,000`)

| Feature Group (`d`) | Best Model | AUROC (Mean ± SD) | Balanced Acc | F1 | Average Precision |
|---|---|---:|---:|---:|---:|
| `MajorityBaseline` | Constant `0` | `0.500 ± 0.000` | `0.500` | `0.000` | `0.174` |
| Single BB (`bb_consistency_ref`) | Threshold | `0.522 ± 0.014` | `0.522` | `0.087` | `0.207` |
| Single BB (`bb_verbal_conf`) | Threshold | `0.630 ± 0.041` | `0.600` | `0.344` | `0.258` |
| Single GB (`gb_ref_prob`) | Threshold | `0.841 ± 0.015` | `0.773` | `0.541` | `0.534` |
| `structural` (`6`) | `RBF_SVM` | `0.646 ± 0.042` | `0.616` | `0.357` | `0.276` |
| `blackbox` (`12`) | `DiscreteNBC` | `0.647 ± 0.042` | `0.573` | `0.289` | `0.284` |
| `whitebox` (`29`) | `RBF_SVM` | `0.834 ± 0.020` | `0.749` | `0.508` | `0.504` |
| `greybox` (`19`) | `DiscreteNBC` | `0.836 ± 0.023` | `0.755` | `0.543` | `0.529` |
| `combined` (`65`) | `RBF_SVM` | **`0.847 ± 0.022`** | `0.766` | `0.532` | `0.509` |
| `combined_no_optcount` (`64`) | `RBF_SVM` | `0.846 ± 0.023` | **`0.770`** | `0.537` | `0.508` |

## 3. Comprehensive Model Comparison on `combined` (`65` Scalar Features)

> **Note on Hyperparameter Selection:** `Holdout` and `5-Fold Nested CV` tune hyperparameters strictly inside training folds (`inner 3-fold CV`). Following the Final PR Audit ([final_pr_audit_report.md](final_pr_audit_report.md)), `Random Subsampling`, `Bootstrap`, `Exact LOO`, and `Learning Curves` use strictly **a priori default hyperparameters** (`DiscreteNBC(n_bins=4, alpha=1.0, uniform_prior=True)`, `TAN_BBN(n_bins=4, alpha=1.0, uniform_prior=True)`, `LinearSVM(C=1.0)`, `RBF_SVM(C=1.0, gamma='scale')`) to eliminate any held-out parameter-selection leakage.

| Model | Holdout AUROC | 5-Fold Nested CV AUROC (95% CI) | RandSub ×20 (A Priori) AUROC | Exact LOO (A Priori) AUROC | Bootstrap B=100 (A Priori) AUROC (95% CI) |
|---|---:|---:|---:|---:|---:|
| `MajorityBaseline` | `0.500` | `0.500 [0.500, 0.500]` | `0.500 ± 0.000` | `0.500` | `0.500 [0.500, 0.500]` |
| `Simple_bb_verbal_conf` | `0.641` | `0.630 [0.578, 0.681]` | `0.637 ± 0.027` | `0.630` | `0.631 [0.583, 0.672]` |
| `Simple_gb_prob_margin` | `0.879` | `0.841 [0.823, 0.860]` | `0.838 ± 0.028` | `0.840` | `0.840 [0.805, 0.881]` |
| `DiscreteNBC` | `0.894` | `0.843 [0.816, 0.871]` | **`0.841 ± 0.027`** | **`0.842`** | **`0.843 [0.809, 0.882]`** |
| `TAN_BBN` | `0.874` | `0.806 [0.795, 0.818]` | `0.814 ± 0.031` | `0.817` | `0.804 [0.762, 0.846]` |
| `LinearSVM` | `0.888` | `0.846 [0.831, 0.861]` | `0.836 ± 0.029` | `0.839` | `0.797 [0.733, 0.843]` |
| `RBF_SVM` | **`0.896`** | **`0.847 [0.819, 0.874]`** | `0.829 ± 0.030` | `0.826` | `0.812 [0.774, 0.850]` |

## 4. Cross-Domain Generalization, Selective Risk-Coverage, and Paired Bootstrap

- **Cross-Domain Generalization (`combined_no_optcount`, zero target adaptation):**
  - `CommonsenseQA → ARC-Challenge`: `DiscreteNBC` achieved `AUROC = 0.884` (`BAcc = 0.810`), `Simple_gb_prob_margin` `0.878`, `LinearSVM` `0.868`, `TAN_BBN` `0.860`, while `RBF_SVM` dropped to `0.758` on `64` features (whereas `RBF_SVM` on `greybox` `19` features maintained `0.878`, showing RBF sensitivity to high-dimensional domain shift!).
  - `ARC-Challenge → CommonsenseQA`: `Simple_gb_prob_margin` `0.802`, `DiscreteNBC` `0.789` (`0.807` on `greybox`), `LinearSVM` `0.786` (`0.788` on `greybox`), `RBF_SVM` `0.786` (`0.790` on `greybox`).
- **Source-Calibrated Selective Evaluation (`Holdout n=200`, threshold calibrated on training OOF `0.80` quantile — actual coverage varies across models):**
  - `Simple_bb_verbal_conf`: `Holdout AURC = 0.1203` (`coverage = 181/200 = 0.905`, `missed_error_rate = 26/35 = 74.3%`, `silent_failure_rate = 26/200 = 13.0%`, `selective_risk = 26/181 = 14.36%`).
  - `Simple_gb_prob_margin`: `Holdout AURC = 0.0413` (`coverage = 152/200 = 0.760`, `missed_error_rate = 10/35 = 28.6%`, `silent_failure_rate = 10/200 = 5.0%`, `selective_risk = 10/152 = 6.58%`).
  - `LinearSVM`: `Holdout AURC = 0.0383` (`coverage = 148/200 = 0.740`, `missed_error_rate = 6/35 = 17.1%`, `silent_failure_rate = 6/200 = 3.0%`, `selective_risk = 6/148 = 4.05%`).
  - `RBF_SVM`: **`Holdout AURC = 0.0359`** (`coverage = 149/200 = 0.745`, `missed_error_rate = 5/35 = 14.3%`, `silent_failure_rate = 5/200 = 2.5%`, `selective_risk = 5/149 = 3.36%`).
- **Retrospective Genuinely Matched Coverage (`800/1000 = 0.800` on 5-Fold Nested CV OOF, `174` errors):**
  - `Simple_bb_verbal_conf` (`tie-avg` across `600`-item tie): `OOF AURC = 0.1196`, `SR@80 = 15.10%` (`69.4%` missed errors).
  - `Simple_gb_prob_margin`: `OOF AURC = 0.0519`, `SR@80 = 76/800 = 9.50%` (`76/174 = 43.7%` missed errors).
  - `DiscreteNBC`: `OOF AURC = 0.0522`, `SR@80 = 74/800 = 9.25%` (`74/174 = 42.5%` missed errors).
  - `LinearSVM`: **`OOF AURC = 0.0488`**, `SR@80 = 75/800 = 9.38%` (`75/174 = 43.1%` missed errors).
  - `RBF_SVM`: `OOF AURC = 0.0504`, **`SR@80 = 72/800 = 9.00%`** (`72/174 = 41.4%` missed errors).
- **Paired Bootstrap Significance vs. `Simple_gb_prob_margin` (`B=2,000`, `n=1,000` OOF):**
  - Neither `LinearSVM` (`ΔAUROC = +0.0043`, `95% CI [-0.0125, +0.0217]`, `p = 0.609`), `RBF_SVM` (`ΔAUROC = +0.0034`, `95% CI [-0.0144, +0.0215]`, `p = 0.696`), nor `DiscreteNBC` (`ΔAUROC = -0.0025`, `95% CI [-0.0156, +0.0110]`, `p = 0.730`) achieves a statistically significant AUROC, AURC, or SR@80 improvement over `Simple_gb_prob_margin`, whereas `TAN_BBN` (`ΔAUROC = -0.0348`, `p = 0.003`) and `Simple_bb_verbal_conf` (`ΔAUROC = -0.2103`, `p < 0.001`) are significantly worse.

## 5. Limitations
1. **Development-Only Scope:** All evaluations use `dev1000` (`1,000` `train`-split items); official `validation` and `test` splits remain untouched.
2. **A Priori Fixed Hyperparameters in Non-Nested Protocols:** Exact `1,000`-fold LOO, `Bootstrap B=100`, `Random Subsampling ×20`, and `Learning Curves` fix `DiscreteNBC`, `TAN_BBN`, `LinearSVM`, and `RBF_SVM` at a priori defaults (`APRIORI_DEFAULT_PARAMS`) to prevent held-out parameter-selection leakage; untuned SVMs (`C=1.0`, `gamma='scale'`) perform slightly worse than inner-CV tuned SVMs (`C=0.01`/`C=0.1, gamma=0.01`).
3. **TAN on `65` Features & CPT Sparsity:** `TAN_BBN` (`OOF AUROC = 0.805`) underperformed `DiscreteNBC` (`0.838`) because `48.5%` of `y=1` CPT cells on `greybox n_bins=4` (`29.5%` on `combined n_bins=4`) have zero raw counts in `n=800` training folds (`139` errors).
4. **White-Box Scalar Compression:** Only summary scalar statistics were used here; raw `whitebox_tensors.npz` (`hidden_states`, `mlp_outputs`, `attn_*`) remains available for future linear/MLP probes.
