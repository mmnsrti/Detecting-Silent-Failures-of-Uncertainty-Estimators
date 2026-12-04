# Feasibility Pilot Report: `Qwen/Qwen3-4B-Instruct-2507` (FP16) on Kaggle

## 1. Run Identification & Configuration

- **Kaggle Kernel:** `mmnosrati/qwen3-4b-uncertainty-pilot` (version `1`)
- **Status:** `KernelWorkerStatus.COMPLETE`
- **Model:** `Qwen/Qwen3-4B-Instruct-2507` (`4,022,468,096` parameters)
- **Precision & Attention:** `torch.float16` (unquantized; `quantization: null`), `attn_implementation="eager"`
- **Runtime Stack:** Python `3.13.16`, PyTorch `2.11.0+cu130`, Transformers `5.20.2`
- **Dataset Sample:** `40` labeled validation items (`20` CommonsenseQA + `20` ARC-Challenge, `seed = 42`, [pilot_sample_40.json](../experiments/configs/pilot_sample_40.json))
- **Output Artifacts:**
  - [outputs/qwen3_4b_pilot/pilot_summary.json](../outputs/qwen3_4b_pilot/pilot_summary.json)
  - [outputs/qwen3_4b_pilot/pilot_records.jsonl](../outputs/qwen3_4b_pilot/pilot_records.jsonl)
  - [outputs/qwen3_4b_pilot/pilot_records.csv](../outputs/qwen3_4b_pilot/pilot_records.csv) (`40` rows × `64` columns)
  - [outputs/qwen3_4b_pilot/pilot_tensors.npz](../outputs/qwen3_4b_pilot/pilot_tensors.npz) (`4.39 MB`)
  - [outputs/qwen3_4b_pilot/qwen3-4b-uncertainty-pilot.log](../outputs/qwen3_4b_pilot/qwen3-4b-uncertainty-pilot.log) (sanitized)

## 2. Resource Usage & Throughput

- **Hardware:** `2 × Tesla T4` (`14.56 GB` VRAM each; model placed on `cuda:0`)
- **GPU Memory (`cuda:0`):**
  - Baseline `nvidia-smi`: `3 MiB` used / `14909 MiB` free
  - After FP16 model load: `7.49 GB` allocated (`7.50 GB` reserved; `7781 MiB` in `nvidia-smi`)
  - Peak during generation + eager white-box extraction: **`7.65 GB` allocated / `7.82 GB` reserved** (`7841 MiB` in `nvidia-smi`, `7071 MiB` free)
- **Execution Time & Throughput:**
  - Model load time: `51.58 s`
  - Total wall runtime: `124.67 s` (`2.08 min`, well below `30 min` pilot limit)
  - Generation throughput: `28.78 tokens/sec` (`1959` tokens across `68.08 s`)
  - Mean grey+white-box probe forward pass: `0.0694 s` (`69.4 ms` / question)
  - Mean total per-question time: `1.82 s`
  - Total cumulative Kaggle GPU quota used (including smoke test): `0.06h` / `30.00h` (`29.94h` remaining)

## 3. Access-Tier Verification & Validation Checks

| Access Tier | Verified Signals | Validation Outcome |
|---|---|---|
| **Black-box** | Greedy text, parsed answer, verbal confidence (`0–100%`), `K=3` stochastic consistency, sample answer entropy | `blackbox_ok: true` (`40/40` answers & confidences parsed = `100%`) |
| **Grey-box** | Full-vocab next-token logits, option softmax probs, predictive entropy, normalized entropy, probability & logit margins, gold NLL, greedy sequence token logprobs/entropies | `greybox_ok: true` (`space_prefixed` token resolution on `40/40`; mean valid-option vocab mass = `0.9044`, min = `0.0802`, max = `0.9998`) |
| **White-box** | Layer hidden states `(40, 6, 2560)` FP16 + all-layer norms/cosines; MLP gated `(40, 3, 9728)` & output `(40, 3, 2560)` hooks; eager attention entropies & sink/question/options mass `(40, 36, 32)` FP32 | `whitebox_hidden_states_ok: true`, `whitebox_mlp_activations_ok: true`, `whitebox_attentions_ok: true` (all finite) |

**Tokenizer Handling Finding:** `Qwen/Qwen3-4B-Instruct-2507`'s tokenizer does not merge the trailing space in `"Answer: "` with the choice letter, so `resolve_option_token_ids` selected `"space_prefixed"` (`" A"`, `" B"`, ...) on `40/40` items, yielding `90.44%` mean probability mass over the valid option letters out of `151,936` vocabulary tokens.

## 4. Measured Pilot Metrics (`n = 40`, Exploratory Only)

| Metric | Overall (`n=40`) | ARC-Challenge (`n=20`) | CommonsenseQA (`n=20`) |
|---|---:|---:|---:|
| Black-box Greedy Accuracy | `0.825` | `0.850` | `0.800` |
| Black-box Majority Accuracy | `0.825` | `0.850` | `0.800` |
| Grey-box Argmax Accuracy | `0.850` | `0.850` | `0.850` |
| Mean Verbal Confidence | `0.9585` | `0.9645` | `0.9525` |
| Mean Consistency (Majority) | `1.000` | `1.000` | `1.000` |
| Mean Grey-box Max Prob | `0.9714` | `0.9584` | `0.9843` |
| Mean Grey-box Entropy (nats) | `0.0615` | `0.0827` | `0.0403` |
| Mean Grey-box Prob Margin | `0.9432` | `0.9178` | `0.9686` |
| AUROC (Verbal Confidence) | `0.6515` | `0.8039` | `0.5234` |
| AUROC (Majority Consistency) | `0.5000` | `0.5000` | `0.5000` |
| AUROC (Grey-box Max Prob) | `0.8039` | `0.9412` | `0.5294` |
| ECE (Grey-box Max Prob) | `0.1484` | `0.1360` | `0.1609` |

*(Note: `n=20` per dataset with only `3–4` errors per split has high sampling variance and is strictly a feasibility check, not a final benchmark.)*

## 5. Key Feasibility Observations & Next Steps

1. **Headroom for Larger Runs:** At `7.65 GB` peak VRAM and `1.82 s/item`, `Qwen/Qwen3-4B-Instruct-2507` in FP16 with full eager white-box extraction can evaluate `~1,000` questions in `~31 minutes` (or full `validation` splits of `CommonsenseQA` `1,221` + `ARC-Challenge` `299` = `1,520` items in `~47 minutes`), well within Kaggle's `29.94h` remaining weekly GPU quota.
2. **Silent Overconfidence Signal:** On `CommonsenseQA`, all `K=3` stochastic samples agreed `100%` of the time (`AUROC = 0.50`), verbal confidence was `95.25%` (`AUROC = 0.523`), and grey-box `max_prob` averaged `98.43%` (`AUROC = 0.529`, `ECE = 0.161`) despite `15–20%` errors — motivating white-box feature analysis in full experiments.
3. **Observed Edge Case:** Minimum `gb_option_mass_in_vocab` was `0.0802` on one item, showing that while `"Answer: "` captures `>90%` mass on average, rare items still allocate probability mass to non-option continuations (e.g. newline or lowercase tokens) — worth inspecting in full-scale preprocessing.
