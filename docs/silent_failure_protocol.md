# Silent Failure Criteria, Unified Reference Protocol, and Anti-Leakage Contract

## 1. Unified Canonical Prompt & Single Fixed Reference Answer

All three access tiers share the **exact same canonical prompt** (`build_unified_mcq_messages(item)`):
- Requests two structured lines:
  - `Answer: <letter in A-E>`
  - `Confidence: <integer 0-100>%`
- **Fixed Reference Answer ($\hat{y}_i$):**
  - Obtained from a single deterministic greedy decode (`do_sample=False`) of the canonical prompt.
  - If greedy parsing succeeds (`bb_greedy_parse_ok == True`), $\hat{y}_i = \text{bb\_greedy\_answer}_i$.
  - Only if greedy parsing fails (`None`), $\hat{y}_i$ falls back to the forced-prefix option argmax (`gb_argmax_answer`).
- **Unified Correctness & Error Targets:**
  - $y_i^* = \text{normalized\_answer\_key}_i$
  - $\text{is\_correct}_i = \mathbb{I}[\hat{y}_i = y_i^*]$
  - $\text{is\_error}_i = 1 - \text{is\_correct}_i = \mathbb{I}[\hat{y}_i \neq y_i^*]$

Every Black-box, Grey-box, and White-box uncertainty estimator is evaluated against this **exact same** error indicator $\text{is\_error}_i$.

## 2. Estimator Confidence Scores $c_i^{(m)} \in [0, 1]$

| Tier | Estimator ID | Definition (Normalized Confidence, higher = more confident) |
|---|---|---|
| Black-box | `bb_verbal_conf` | Parsed greedy verbalized confidence divided by 100 (`[0, 1]`) |
| Black-box | `bb_consistency_ref` | Fraction of $K=10$ stochastic samples matching fixed $\hat{y}_i$ |
| Black-box | `bb_consistency_majority` | Plurality fraction $\max_c \frac{1}{K}\sum_{k=1}^K \mathbb{I}[\hat{y}_{i,k}=c]$ |
| Black-box | `bb_inv_sample_entropy` | $1 - H(\{\hat{y}_{i,k}\}) / \log |C_i|$ |
| Grey-box | `gb_ref_prob` | Option-normalized softmax probability assigned to $\hat{y}_i$: $p(\hat{y}_i \mid x_i)$ |
| Grey-box | `gb_max_prob` | $\max_{c \in C_i} p(c \mid x_i)$ |
| Grey-box | `gb_prob_margin` | $p_{(1)} - p_{(2)}$ over valid options $C_i$ |
| Grey-box | `gb_neg_norm_entropy` | $1 - H(p) / \log |C_i|$ |
| Grey-box | `gb_greedy_ans_tok_prob` | Next-token probability of $\hat{y}_i$ at the exact greedy generation step where $\hat{y}_i$ was emitted |

## 3. Silent Failure Criterion

For estimator $m$ operating at confidence threshold $\tau_m \in (0, 1)$, sample $i$ is a **Silent Failure** iff the model's fixed reference answer is wrong **and** estimator $m$ expresses high confidence ($\ge \tau_m$):

$$\text{SF}_i^{(m)}(\tau_m) = \mathbb{I}\!\left[\hat{y}_i \neq y_i^* \;\wedge\; c_i^{(m)} \ge \tau_m\right]$$

Two operational metrics summarize silent failures:
1. **Overall Silent Failure Rate:** $\frac{1}{N} \sum_{i=1}^N \text{SF}_i^{(m)}(\tau_m)$
2. **Conditional Silent Failure Rate (False-Accept Error Rate):** $\frac{\sum_i \text{SF}_i^{(m)}(\tau_m)}{\sum_i \mathbb{I}[c_i^{(m)} \ge \tau_m]}$ (error rate among predictions accepted as trustworthy at threshold $\tau_m$).

## 4. Threshold-Selection Protocol (Zero Test Leakage)

Thresholds $\tau_m$ are **never** fit on final `validation`/`test` evaluation splits:
1. **A Priori Operational Threshold Grid:** Evaluate fixed confidence cutoffs $\tau \in \{0.50, 0.70, 0.80, 0.90, 0.95\}$ directly without label fitting.
2. **Risk-Controlled Coverage Quantile (Label-Free or Train-CV):** Select $\tau_m$ as the empirical quantile of $c_i^{(m)}$ on the development/training calibration fold achieving target acceptance coverage (e.g., `80%`), then freeze $\tau_m$.
3. **Out-of-Fold Youden / F1 Calibration (Train-Only):** Within `train` cross-validation folds only, select $\tau_m$ maximizing error-detection Youden's $J = \text{TPR} - \text{FPR}$ on $u_i^{(m)} = 1 - c_i^{(m)}$, and freeze $\tau_m$ prior to any final evaluation.

## 5. Anti-Leakage Feature/Target Separation Contract

- **Classifier Feature Tables** (`features_blackbox`, `features_greybox`, `features_whitebox`, `features_structural`) contain **only** `sample_uid`, `dataset`, `split`, and observable input/model-internal signals.
- **Forbidden Columns in Feature Tables:** `gold_answer`, `raw_answer_key`, `normalized_answer_key`, `answerKey`, `gold_prob`, `gold_nll`, `is_correct`, `is_error`, `bb_greedy_correct`, `gb_argmax_correct`, `silent_failure_*`, or any column whose name contains `gold`, `correct`, `error`, `label`, `target`, or `silent_failure`.
- **Target Table** (`targets.parquet` / `targets.csv`) stores `sample_uid`, `dataset`, `split`, `id`, `gold_answer`, `ref_answer`, `is_correct`, `is_error`, and silent-failure labels, joined by `sample_uid` only during label assignment or metric evaluation.
