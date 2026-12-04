# Development Experiment Report: `Qwen/Qwen3-4B-Instruct-2507` (`dev1000`, `n = 1,000`)

## 1. Run Identification & Pinned Configuration

- **Kaggle Kernel:** `mmnosrati/qwen3-4b-uncertainty-dev1000` (version `4`, `KernelWorkerStatus.COMPLETE`)
- **Model & Revision:** `Qwen/Qwen3-4B-Instruct-2507` @ `cdbee75f17c01a7cc42f958dc650907174af0554`
- **Precision & Attention:** `torch.float16` (no quantization), `attn_implementation="eager"`
- **Runtime Environment:** Python `3.13.16`, PyTorch `2.11.0+cu130`, Transformers `5.20.2`, Pandas `2.3.3`, NumPy `2.1.3`
- **Sampling & Separation:** `500` CommonsenseQA `train` + `500` ARC-Challenge `train` (`seed = 42`, [dev_sample_1000.json](../experiments/configs/dev_sample_1000.json)), verified `0` overlap with `pilot_sample_40.json` and all `validation`/`test` splits.
- **Stochastic Sampling:** `K = 10` samples per question (`temperature=0.7`, `top_p=0.8`, `top_k=20`, `max_new_tokens=48`).

## 2. Dual-GPU Execution, Memory, and Throughput

- **Hardware:** `2 × Tesla T4` (`15360 MiB` / `14.56 GB` VRAM each), running two independent shard processes (`500` balanced items per GPU).
- **Model Download (once before sharding):** `42.03 s`
- **Total Wall Time:** `1404.11 s` (`23.40 min`)
- **Per-Shard Telemetry:**
  - **Shard 0 (`GPU 0`):** `500/500` items in `1313.43 s` (`11.29 s` load), `67,566` generated tokens at `54.75 tokens/sec`, `105.5 ms` mean probe pass, `7.49 GB` post-load VRAM, **`8.18 GB` peak allocated / `8.46 GB` peak reserved**.
  - **Shard 1 (`GPU 1`):** `500/500` items in `1287.06 s` (`11.58 s` load), `67,873` generated tokens at `56.13 tokens/sec`, `102.0 ms` mean probe pass, `7.49 GB` post-load VRAM, **`8.05 GB` peak allocated / `8.44 GB` peak reserved**.
- **Quota Guard:** Neither shard triggered the `2400 s` quota guard (`quota_guard_triggered: false`).

## 3. Data Quality, Schema, and Anti-Leakage Verification

All separated outputs in [outputs/qwen3_4b_dev1000/](../outputs/qwen3_4b_dev1000/) passed automated schema, finiteness, and anti-leakage checks:
- [features_blackbox.parquet](../outputs/qwen3_4b_dev1000/features_blackbox.parquet) (`.csv`): `(1000, 19)`, `0` nulls, `0` leaked columns.
- [features_greybox.parquet](../outputs/qwen3_4b_dev1000/features_greybox.parquet) (`.csv`): `(1000, 23)`, `0` nulls, `0` leaked columns.
- [features_whitebox.parquet](../outputs/qwen3_4b_dev1000/features_whitebox.parquet) (`.csv`): `(1000, 33)`, `0` nulls, `0` leaked columns.
- [features_structural.parquet](../outputs/qwen3_4b_dev1000/features_structural.parquet) (`.csv`): `(1000, 9)`, `0` nulls, `0` leaked columns.
- [targets.parquet](../outputs/qwen3_4b_dev1000/targets.parquet) (`.csv`): `(1000, 55)`, `0` nulls (contains `gold_answer`, `ref_answer`, `is_correct`, `is_error`, and `sf_*` silent-failure targets).
- [whitebox_tensors.npz](../outputs/qwen3_4b_dev1000/whitebox_tensors.npz): `hidden_states (1000, 6, 2560)` FP16, `mlp_outputs (1000, 3, 2560)` FP16, `attn_entropy/sink_mass/question_mass/options_mass (1000, 36, 32)` FP16 — all finite.
- [raw_responses.jsonl](../outputs/qwen3_4b_dev1000/raw_responses.jsonl) and sanitized [qwen3-4b-uncertainty-dev1000.log](../outputs/qwen3_4b_dev1000/qwen3-4b-uncertainty-dev1000.log).
- **Parsing & Reference Alignment:** `100.0%` (`1000/1000`) greedy answer and verbal confidence parse rates; forced-prefix probe argmax matched the fixed greedy reference answer on `98.1%` overall (`99.4%` ARC-Challenge, `96.8%` CommonsenseQA).

## 4. Class Distributions & Measured Estimator Results

| Metric | Overall (`n=1000`) | ARC-Challenge (`n=500`) | CommonsenseQA (`n=500`) |
|---|---:|---:|---:|
| Correct / Error Count | `826 / 174` | `446 / 54` | `380 / 120` |
| Accuracy / Error Rate | `0.8260 / 0.1740` | `0.8920 / 0.1080` | `0.7600 / 0.2400` |
| Mean Verbal Confidence | `0.9578` | `0.9705` | `0.9451` |
| Mean Consistency (`K=10` vs ref) | `0.9962` | `0.9974` | `0.9950` |
| Mean Grey-box `ref_prob` | `0.9737` | `0.9864` | `0.9610` |
| Mean Grey-box `prob_margin` | `0.9681` | `0.9810` | `0.9553` |
| AUROC (`bb_verbal_conf`) | `0.6298` | `0.6341` | `0.5738` |
| AUROC (`bb_consistency_ref`) | `0.5218` | `0.5278` | `0.5182` |
| AUROC (`bb_inv_sample_entropy`) | `0.5218` | `0.5278` | `0.5182` |
| AUROC (`gb_ref_prob`) | `0.8399` | `0.8779` | `0.8013` |
| AUROC (`gb_prob_margin`) | `0.8401` | `0.8779` | `0.8021` |
| AUROC (`gb_neg_norm_entropy`) | `0.8386` | `0.8772` | `0.8020` |
| AUROC (`gb_greedy_ans_tok_prob`) | `0.7073` | `0.7032` | `0.7009` |
| ECE (`bb_verbal_conf` / `gb_ref_prob`) | `0.1318 / 0.1540` | `0.0785 / 0.0944` | `0.1851 / 0.2167` |

### Silent Failure Counts (out of `174` Total Errors)
- **Black-box Verbal Confidence:** `174` at $\tau=0.70$, `160` at $\tau=0.90$, **`143` (`82.2%` of errors)** at $\tau=0.95$.
- **Black-box Consistency (`K=10`):** `166` (`95.4%` of errors) at $\tau \in \{0.80, 0.90, 0.95\}$.
- **Grey-box `gb_ref_prob`:** `153` at $\tau=0.70$, `137` at $\tau=0.90$, `133` at $\tau=0.95$.
- **Grey-box `gb_neg_norm_entropy`:** `146` at $\tau=0.70$, `131` at $\tau=0.90$, `114` at $\tau=0.95$.

## 5. Limitations & Readiness for Pattern Recognition Assignments

- **Observed Limitations:**
  1. `bb_verbal_conf` and `K=10` `bb_consistency_ref` exhibit severe overconfidence saturation (`mean = 0.9578` and `0.9962`), limiting black-box discriminability on `CommonsenseQA` (`AUROC = 0.518–0.574`).
  2. Rare forced-prefix edge cases still occur (`min_gb_option_mass_in_vocab = 3.22e-06` on one ARC item, `0.0553` on CSQA), though mean vocab mass is `0.7076`.
  3. Kaggle batch `QUEUED` state only reports the latest pushed version's status and can delay dual-GPU scheduling under peak load.
- **Readiness for Pattern Recognition (SVM / NBC / BBN):**
  - **Ready:** `1,000` clean, leak-free, zero-null samples across 4 separated feature tables (`76` total tabular features + `whitebox_tensors.npz`) and `targets.parquet` (`826` correct / `174` errors; `54` ARC errors, `120` CSQA errors), while all `validation` and `test` splits remain untouched for final evaluation.
