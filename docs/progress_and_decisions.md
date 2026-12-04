# Progress Log and Architectural Decisions

## Existing Baseline (Preserved)
- Structural text feature extraction, distribution statistics, three normalizations, Pearson correlation + BBN classifier (`notebooks/01–04`), and Linear/RBF SVM classification (`notebooks/05_svm_classification.ipynb`) remain untouched and verified (`test_notebooks_execution.py` passes all 7 tests).

## Decisions for Kaggle LLM Pilot Phase
1. **Primary Execution via Kaggle CLI:** Authenticated Kaggle CLI `2.2.5` (`OAUTH` as `mmnosrati`) is used for automated `push`, `status`, `output`, and `logs` retrieval. Native Antigravity `call_mcp_tool` OAuth via `mcp-remote` is deferred until interactive browser authorization is triggered.
2. **Pinned CUDA 13.0 Container Image:** All Kaggle GPU submissions pin `gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf` with `machine_shape: "NvidiaTeslaT4"` to guarantee `torch 2.11.0+cu130` and avoid silent CPU-image fallback.
3. **Labeled Validation Split Sampling:** `CommonsenseQA` `test` has `0` labeled rows (`answerKey == ""`), so the `20`-question pilot subsets are sampled deterministically (`seed=42`) from the `validation` splits of both `CommonsenseQA` (`1,221` labeled rows) and `ARC-Challenge` (`299` labeled rows).
4. **ARC Choice Label Normalization:** `ARC-Challenge` contains numeric choice labels (`1..4`) and `3–5` options per question; all options are canonically indexed `A..E` while preserving raw labels.
5. **Eager Attention + FP16 Single-GPU Placement:** `Qwen/Qwen3-4B-Instruct-2507` (~`7.5 GB` in FP16) is loaded on `cuda:0` without quantization using `attn_implementation="eager"` so logits, hidden states, MLP hooks, and attention weights are extracted cleanly within `14.56 GB` VRAM.
6. **Self-Contained Reproducible Pilot Notebook:** `experiments/build_kaggle_pilot.py` generates `kaggle/qwen3_4b_pilot/qwen3_4b_pilot.ipynb` by embedding the tested pure-Python parsing/metrics module and `pilot_sample_40.json`, avoiding logic divergence between local tests and Kaggle execution.

## Milestones
- [x] Kaggle CLI & GPU smoke test verified (`2 × Tesla T4`, CUDA `13.0`, `matmul_ok: true`).
- [x] Documentation structure created under `docs/`.
- [x] Deterministic `40`-question pilot dataset + local `pytest` verification.
- [x] `Qwen/Qwen3-4B-Instruct-2507` FP16 pilot execution on Kaggle (`124.67 s`, `7.65 GB` peak VRAM, all 3 access tiers verified).
- [x] Output retrieval, post-run validation, and feasibility report in [docs/qwen3_4b_pilot_report.md](qwen3_4b_pilot_report.md).
- [x] 40-question pilot audit ([docs/pilot_audit.md](pilot_audit.md)) & formal silent-failure / anti-leakage protocol ([docs/silent_failure_protocol.md](silent_failure_protocol.md)).
- [x] Reliable Kaggle job manager ([kaggle/submit_and_fetch.py](../kaggle/submit_and_fetch.py)) with duplicate-run prevention, bounded polling, and log sanitization.
- [x] Dual-GPU `dev1000` experiment (`500` CSQA + `500` ARC `train`, `K=10`, FP16) completed in `1404.1 s` and validated in [docs/qwen3_4b_dev1000_report.md](qwen3_4b_dev1000_report.md).
- [x] Phase 1 audit & anti-leakage pipeline for LLM error detection (`0=correct`, `1=incorrect`): [docs/dev1000_data_audit.md](dev1000_data_audit.md).
- [x] Separate Pattern Recognition notebook series (`notebooks/uncertainty_pr/01–04`) executed and validated against all Lecture 7, cross-domain, and matched-coverage risk-coverage metrics: [docs/uncertainty_pr_report.md](uncertainty_pr_report.md). (Original dataset-source notebooks `notebooks/01–05` preserved untouched.)
- [x] Final Pattern Recognition Assignment Audit completed ([docs/final_pr_audit_report.md](final_pr_audit_report.md), [docs/assignment_compliance_checklist.md](assignment_compliance_checklist.md)): remediated outer-CV modal parameter leakage in fixed-param LOO/Bootstrap/RandSub/LearningCurves (switched to strictly a priori defaults), separated Source-Calibrated vs. Retrospective Matched-Coverage selective evaluation with exact numerators/denominators, added Paired Bootstrap (`B=2,000`) vs. Probability Margin, verified prediction-level recalculation (`Δ < 1e-9`) & zero target-domain leakage, and generated `outputs/uncertainty_pr/reproducibility_manifest.json`.
- [x] Academic Submission Freeze completed: updated [README.md](../README.md) & [requirements.txt](../requirements.txt), enriched markdown methodology/formulas/interpretations/limitations in `notebooks/uncertainty_pr/01–04` without altering code cells or saved outputs, and authored [docs/academic_submission_guide.md](academic_submission_guide.md) & [docs/experiment_index.md](experiment_index.md).
- [x] Final Repository Release Preparation completed: added Apache-2.0 [LICENSE](../LICENSE), [NOTICE](../NOTICE), [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md), [.gitattributes](../.gitattributes), [requirements-lock.txt](../requirements-lock.txt), [REPRODUCIBILITY.md](../REPRODUCIBILITY.md), [CHANGELOG.md](../CHANGELOG.md), and [docs/release_v1.0.0.md](release_v1.0.0.md); preserved notebook docs in `experiments/pr_uncertainty/notebook_docs.py`; rewrote `test_corrupt_file_auto_recovery` as a non-destructive isolated fixture test; added `test_notebook_regeneration.py` and `test_release_hygiene.py`. Repository staged-plan & release notes ready for `v1.0.0-pr-course-submission` (awaiting user approval before commit/tag/push).
- [ ] Final held-out `validation`/`test` evaluation (intentionally deferred until final experimental phase).
