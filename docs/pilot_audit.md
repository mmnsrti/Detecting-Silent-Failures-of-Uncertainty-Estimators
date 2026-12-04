# Audit of the 40-Question Feasibility Pilot (`qwen3_4b_pilot`)

## 1. Scope of Audit
Audited the completed 40-question pilot across source code ([prepare_pilot_subset.py](../experiments/prepare_pilot_subset.py), [parsing_and_metrics.py](../experiments/parsing_and_metrics.py), [build_kaggle_pilot.py](../experiments/build_kaggle_pilot.py)), retrieved outputs ([pilot_summary.json](../outputs/qwen3_4b_pilot/pilot_summary.json), [pilot_records.jsonl](../outputs/qwen3_4b_pilot/pilot_records.jsonl), [pilot_records.csv](../outputs/qwen3_4b_pilot/pilot_records.csv), [pilot_tensors.npz](../outputs/qwen3_4b_pilot/pilot_tensors.npz)), methodology ([qwen3_4b_pilot_methodology.md](qwen3_4b_pilot_methodology.md)), and unit tests ([test_pilot_pipeline.py](../experiments/tests/test_pilot_pipeline.py)).

## 2. Verified Strengths
- **Hardware & Precision Integrity:** `Qwen/Qwen3-4B-Instruct-2507` executed unquantized in `torch.float16` with `attn_implementation="eager"`, peaking at `7.65 GB` allocated VRAM (`14.56 GB` Tesla T4) in `124.67 s`.
- **Tokenizer Resolution:** `resolve_option_token_ids` automatically detected `"space_prefixed"` (`" A"`, `" B"`, ...) on `40/40` items, achieving `0.9044` mean probability mass over valid option letters out of `151,936` vocab tokens.
- **Parser & Math Correctness:** `100%` (`40/40`) answer and confidence parse rates; shift-invariant softmax, entropy, margin, and finite white-box tensor extraction verified (`(40, 6, 2560)` hidden states, `(40, 3, 2560)`/`(40, 3, 9728)` MLP hooks, `(40, 36, 32)` attention summaries).

## 3. Identified Issues Requiring Remediation Before Scaling

1. **Inconsistent Reference Answer Across Tiers (`3/40` = `7.5%` Mismatch):**
   - *Observed evidence:* In `pilot_records.jsonl`, Black-box generation used `build_blackbox_messages` while Grey/White-box probing used `build_probe_messages + "Answer: "`. Consequently, `bb_greedy_answer != gb_argmax_answer` on `3/40` items (`CommonsenseQA__validation__00`: `bb=B` vs `gb=E`, `gold=E`; `ARC-Challenge__validation__00`: `bb=A` vs `gb=D`, `gold=A`; `ARC-Challenge__validation__11`: `bb=A` vs `gb=C`, `gold=C`).
   - *Impact:* Black-box AUROC (`0.6515`) and Grey-box AUROC (`0.8039`) were evaluated against different predicted answers (`bb_greedy_correct` vs `gb_argmax_correct`).
   - *Fix:* Use **one unified canonical MCQ prompt** (`build_unified_mcq_messages`) across all tiers and anchor every estimator to **one fixed reference answer** `ref_answer` per question (the deterministic greedy answer from the unified prompt).

2. **Target Leakage in Flat Output Tables:**
   - *Observed evidence:* `pilot_records.csv` mixed classifier-usable uncertainty features with target-derived columns (`gold_answer`, `raw_answer_key`, `gb_gold_prob`, `gb_gold_nll`, `bb_greedy_correct`, `bb_majority_correct`, `gb_argmax_correct`).
   - *Impact:* Downstream SVM/NBC/BBN training on a merged CSV risks accidental inclusion of gold-derived columns.
   - *Fix:* Physically separate `targets` (`gold_answer`, `ref_answer`, `is_correct`, `is_error`, silent failure labels) and `raw_responses.jsonl` from `features_blackbox`, `features_greybox`, `features_whitebox`, and `features_structural`, enforced by automated anti-leakage `pytest` assertions.

3. **Low Option-Token Mass Edge Case (`0.0802` on `ARC-Challenge__validation__14`):**
   - *Observed evidence:* Under `build_probe_messages` (`"Respond with only the letter..."`) + `"Answer: "`, one item captured only `8.02%` vocab probability mass on `A–D`.
   - *Fix:* Unifying the probe prefix with the exact chat format (`Answer: `) where the model already reliably emits `"Answer: <LETTER>"` concentrates vocab mass on candidate letters; additionally, extract greedy-generation token probability/entropy directly at the emitted `ref_answer` step.

4. **Verbal Confidence Saturation:**
   - *Observed evidence:* Across all `40` pilot items, parsed greedy verbal confidences took only 4 values: `[0.90, 0.95, 0.99, 1.00]`, causing severe overconfidence (`mean = 0.9585` vs `0.825` accuracy) and collapsing `K=3` consistency (`mean = 1.000`, `AUROC = 0.500`).
   - *Fix:* Scale stochastic sampling to `K = 10` per question (`temperature=0.7, top_p=0.8, top_k=20`) to increase resolution of consistency & sample-entropy estimators, and keep verbal confidence saturation explicitly documented as a primary empirical phenomenon under study.

5. **Missing Model Revision Pinning & Single-GPU Bottleneck:**
   - *Observed evidence:* `qwen3_4b_pilot.json` specified `"model_id": "Qwen/Qwen3-4B-Instruct-2507"` without a Hugging Face commit SHA, and ran only on `cuda:0` while `cuda:1` (`Tesla T4`, `14.56 GB`) sat idle (`3 MiB` used).
   - *Fix:* Pin exact HF commit SHA `cdbee75f17c01a7cc42f958dc650907174af0554`, pin dependency metadata, and parallelize `500 + 500` items independently across both Tesla T4 GPUs with per-shard checkpointing, resume support, deduplication, and runtime quota guards.

6. **Pilot-to-Test Isolation:**
   - *Observed evidence:* Pilot sampled `40` items from `validation` splits.
   - *Fix:* Sample `500` CSQA + `500` ARC items strictly from `train` splits (disjoint from `validation` and `test` splits and from `pilot_sample_40.json`), leaving all final evaluation sets untouched.
