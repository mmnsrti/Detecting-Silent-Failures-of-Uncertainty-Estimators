# Phase 1 Data & Anti-Leakage Audit: `outputs/qwen3_4b_dev1000/`

## 1. Scope & Sample Integrity

Audited all artifacts from the completed `mmnosrati/qwen3-4b-uncertainty-dev1000` (`v4`) development experiment:
- [features_structural.parquet](../outputs/qwen3_4b_dev1000/features_structural.parquet) (`1000 × 9`, `0` nulls)
- [features_blackbox.parquet](../outputs/qwen3_4b_dev1000/features_blackbox.parquet) (`1000 × 19`, `0` nulls)
- [features_greybox.parquet](../outputs/qwen3_4b_dev1000/features_greybox.parquet) (`1000 × 23`, `0` nulls)
- [features_whitebox.parquet](../outputs/qwen3_4b_dev1000/features_whitebox.parquet) (`1000 × 33`, `0` nulls)
- [targets.parquet](../outputs/qwen3_4b_dev1000/targets.parquet) (`1000 × 55`, `0` nulls)
- [raw_responses.jsonl](../outputs/qwen3_4b_dev1000/raw_responses.jsonl) (`1,000` records)
- [whitebox_tensors.npz](../outputs/qwen3_4b_dev1000/whitebox_tensors.npz) (`hidden_states (1000, 6, 2560)`, `mlp_outputs (1000, 3, 2560)`, `attn_* (1000, 36, 32)`, all finite)
- [dev_sample_1000.json](../experiments/configs/dev_sample_1000.json) (`500` CommonsenseQA `train` + `500` ARC-Challenge `train`)

**Verified Join & Isolation:**
- Exact 1-to-1 `sample_uid` match and identical row order across all 5 Parquet tables, `raw_responses.jsonl`, and `dev_sample_1000.json` (`1,000` unique `sample_uid`s, `1,000` unique question `id`s).
- Zero overlap with `pilot_sample_40.json` and all `validation`/`test` splits; official evaluation splits remain untouched.

## 2. Classification Target & Class Distribution

- **Target Definition:** `y = targets["is_error"]` (`0 = correct answer`, `1 = incorrect answer`), anchored to one fixed greedy reference answer (`ref_answer`) per question across all feature tiers.
- **Overall (`n = 1,000`):** `826` correct (`y=0`, `82.6%`) / `174` incorrect (`y=1`, `17.4%`).
- **ARC-Challenge (`n = 500`):** `446` correct (`89.2%`) / `54` incorrect (`10.8%`).
- **CommonsenseQA (`n = 500`):** `380` correct (`76.0%`) / `120` incorrect (`24.0%`).

## 3. Computation-Level Target-Leakage Audit

Inspected feature extraction in [experiments/build_kaggle_dev1000.py](../experiments/build_kaggle_dev1000.py) and [experiments/parsing_and_metrics.py](../experiments/parsing_and_metrics.py):
- **Black-box (`bb_*`):** Derived solely from `greedy_text` and `K=10` stochastic decodes (`parse_answer_and_confidence`, `compute_consistency_metrics_with_ref` against `ref_answer`). `gold` is never passed.
- **Grey-box (`gb_*`):** Derived solely from `probe_out.logits[0, -1, :]` and `greedy_out.scores` anchored to `ref_answer` via `compute_ref_anchored_greybox_metrics`. `gold` is never passed.
- **White-box (`wb_*`):** Derived solely from hidden-state norms/cosines, MLP `down_proj` hook activations, and eager attention weights on the forced-prefix probe. `gold` is never passed.
- **Structural:** Derived solely from question/option text and prompt length (`compute_structural_features`).
- **Excluded from Classifier Inputs:** `sample_uid`, `id`, `global_index`, `dataset`, `split`, `gold_answer`, `ref_answer`, `ref_source`, `is_correct`, `is_error`, and all `45` silent-failure target columns `sf_*`.

## 4. Feature Diagnostics: Constant, Saturated, Duplicate, and Domain-Proxy Columns

| Category | Features | Audit Measurement & Modeling Handling |
|---|---|---|
| **Constant (`std == 0`, `nunique == 1`)** | `bb_greedy_parse_ok`, `bb_confidence_parse_ok`, `bb_valid_sample_rate`, `wb_hs_l0_norm` (`1.12`) | Retained in raw artifacts; excluded from classifier matrices (`DropZeroVarianceTransformer` also removes any fold-level constant column). |
| **Near-constant / Saturated (`top_frac >= 0.95`)** | `bb_consistency_ref`, `bb_consistency_majority`, `bb_sample_answer_entropy`, `bb_norm_sample_entropy`, `bb_inv_sample_entropy`, `bb_unique_answer_count` (`99.0%` at mode), `gb_matches_ref` (`98.1% == 1`) | Preserved as informative LLM behavior signals; `QuantileDiscretizer` deduplicates collapsed quantile edges cleanly. |
| **Exact Cross-Group Duplicate** | `wb_probe_seq_len` == `probe_token_len` | Kept in individual `whitebox` / `structural` evaluations; `wb_probe_seq_len` omitted from `combined` to avoid exact duplicate column. |
| **Exact Linear Complements (`|r| = 1.0`)** | `bb_norm_sample_entropy = 1 - bb_inv_sample_entropy`; `gb_normalized_entropy = 1 - gb_neg_norm_entropy` | Excluded `bb_inv_sample_entropy` and `gb_neg_norm_entropy` from multi-feature modeling matrices while keeping both as standalone single-score estimators. |
| **Dataset-Identity Proxy** | `option_count` (`5` on all `500` CSQA items; `3–5` mostly `4` on ARC) | Kept in `structural` (`6` cols); `combined_domain_clean` excludes `option_count` alongside `combined` (`70` vs `71` scalar cols) so cross-domain models cannot rely on option count as a dataset proxy. |

## 5. Low Option-Token Mass & Reference/Argmax Disagreement

- **Low Option-Token Probability Mass (`gb_option_mass_in_vocab < 0.10`):**
  - `19 / 1,000` items (`min = 3.22e-06`, `p5 = 0.2036`, `median = 0.8009`, `mean = 0.7076`).
  - Example: `ARC-Challenge__train__059` (`mass = 0.01848`, `ref=A`, `gold=D`, `err=1`) and `CommonsenseQA__train__355` (`mass = 0.05533`, `ref=E`, `gold=C`, `err=1`).
  - *Implication:* On these items, `Qwen3-4B` allocated most probability mass at `"Answer: "` to a non-letter formatting token (e.g., whitespace/newline), yet renormalization over `A–E` (`option_probs`) still yields valid conditional probabilities. Raw values are preserved unchanged.
- **Reference vs. Probe Argmax Disagreement (`gb_matches_ref == 0`):**
  - `19 / 1,000` items (`16` CommonsenseQA, `3` ARC-Challenge; `98.1%` agreement overall).
  - Observed error rate on disagreements is **`73.68%` (`14/19`)** compared to **`16.31%` (`160/981`)** when forced-prefix argmax and greedy generation agree — confirming `gb_matches_ref` and `gb_ref_prob_margin` (which can be negative when `gb_matches_ref == 0`) carry genuine error signal.
