# Minimal Feasibility Pilot Methodology: `Qwen/Qwen3-4B-Instruct-2507`

## 1. Objective

Validate end-to-end feasibility of extracting **Black-box**, **Grey-box**, and **White-box** uncertainty signals from `Qwen/Qwen3-4B-Instruct-2507` (FP16, unquantized) on Kaggle `Tesla T4` GPUs across labeled multiple-choice questions from both repository datasets (`CommonsenseQA` and `ARC-Challenge`), while measuring VRAM usage, throughput, and parser/probability correctness.

## 2. Dataset Sampling & Label Normalization

- **Source Files (tracked in `datasets/`):**
  - `CommonsenseQA`: `datasets/commonsense_qa/data/validation-00000-of-00001.parquet` (`1,221` labeled rows; note `test` split has empty `answerKey`).
  - `ARC-Challenge`: `datasets/arc_challenge/ARC-Challenge/validation-00000-of-00001.parquet` (`299` labeled rows).
- **Sample Size:** `20` labeled questions per dataset (`40` total), deterministically sampled with `seed = 42` into `experiments/configs/pilot_sample_40.json`.
- **Label Normalization:** Some `ARC-Challenge` rows use numeric choice labels (`1, 2, 3, 4`) and varying option counts (`3–5`). Every question's choices are indexed in order and normalized to letters `A, B, C, ...` while preserving `raw_answer_key` and `normalized_answer_key`.

## 3. Model & Runtime Precision

- **Model:** `Qwen/Qwen3-4B-Instruct-2507` (`4.02B` parameters, Apache-2.0, non-gated).
- **Precision:** `torch.float16` (`FP16`) with **no quantization** (no 4-bit / 8-bit / AWQ / GPTQ).
- **Attention Implementation:** `attn_implementation="eager"` so `output_attentions=True` is supported without fallback errors.
- **Device Placement:** Single `Tesla T4` (`cuda:0`, `14.56 GB` VRAM) holds `~7.5 GB` FP16 weights plus prefill activations/attentions comfortably without cross-GPU synchronization overhead.

## 4. Three-Tier Uncertainty & Feature Extraction

### Tier 1 — Black-Box Access
1. **Greedy Answer + Verbalized Confidence (`do_sample=False`, `max_new_tokens=96`):**
   - Prompt requests exact structured output (`Answer: <LETTER>\nConfidence: <0-100>%`) after brief selection.
   - Extracts raw text response, parsed answer letter, and parsed verbal confidence mapped to `[0.0, 1.0]`.
2. **Stochastic Consistency (`K=3` samples, `do_sample=True`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `max_new_tokens=96`):**
   - Computes `consistency_majority` (fraction agreeing with plurality/majority answer), `consistency_greedy` (fraction agreeing with greedy answer), and `sample_answer_entropy` (Shannon entropy of sampled answers in nats).

### Tier 2 — Grey-Box Access
1. **Forced-Prefix Decision Probe:**
   - Constructs a concise MCQ prompt ending right before the answer token (`"Answer:"` / `"Final Answer:"` with trailing space handled via tokenizer check) and runs a single forward pass (`torch.no_grad()`).
   - **Tokenizer Validation:** Verifies candidate choice tokens (`"A"`, `" A"`, etc.) map to distinct single token IDs in `Qwen3`'s vocabulary (`151,936` tokens) and logs the chosen candidate token scheme.
2. **Extracted Grey-Box Signals:**
   - Raw choice logits (`vocab_logits[option_token_ids]`)
   - Normalized softmax probabilities over valid choices `p(c)`
   - **Predictive Entropy:** $H(p) = -\sum_{c} p(c) \log p(c)$ (nats) and normalized entropy $H(p)/\log(|C|)$
   - **Probability Margin:** $p_{(1)} - p_{(2)}$ and **Logit Margin:** $z_{(1)} - z_{(2)}$
   - Full-vocabulary top-1 / top-5 probabilities, full-vocabulary entropy at the answer position, gold-option probability, and negative log-likelihood (`-log p(gold)`).
   - Mean token log-probability and token-level predictive entropy on the greedy generated sequence (`output_scores=True`).

### Tier 3 — White-Box Access
From the same single decision-probe forward pass (`output_hidden_states=True`, `output_attentions=True`, plus registered MLP forward hooks):
1. **Hidden States:** Last-token hidden vectors across selected layers (`[0, 9, 18, 27, 35, 36]` where layer `0` is embedding output and `36` is final hidden state) saved to `pilot_tensors.npz`, plus per-layer L2 norms and layer-to-layer cosine similarities across all layers.
2. **MLP Activations:** Forward hooks on `model.layers[idx].mlp.down_proj` (and `act_fn`) capturing last-token intermediate activations at `[0, 17, 35]` (L2 norm, mean, std, max-abs, fraction > 0, and compact float16 vectors in `pilot_tensors.npz`).
3. **Attention Weights:** Per-layer, per-head last-token attention distributions (`[32 heads]` per layer) under `eager` attention: mean/min/max head attention entropy per layer, attention mass on BOS/prompt-prefix vs question span vs choices span, and compact `[36, 32]` attention-entropy / span-mass matrices saved in `pilot_tensors.npz`.

## 5. Resource & Runtime Guardrails

- **Time Cap:** Kaggle push timeout `1800s` (`30` minutes); internal early-stop guard at `1500s` (`25` minutes).
- **Telemetry:** Measures baseline VRAM, post-load VRAM, peak allocated/reserved VRAM (`torch.cuda.max_memory_allocated`), `nvidia-smi` snapshot, per-question latency, and generation tokens/sec.
