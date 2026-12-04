# Reproducibility Guide (`v1.0.0-pr-course-submission`)

This document specifies the exact software environments, seeds, pinned artifacts, checksums, and verification commands for the frozen Pattern Recognition course project (`dev1000` Track B) and original baseline (`Track A`).

---

## 1. Environments

### A. Local CPU Analysis & Verification Environment (Used for All Frozen PR Results)
- **OS & Python:** Windows (`Python 3.13.1`)
- **Pinned Lock File:** [requirements-lock.txt](requirements-lock.txt) (`pandas==2.3.3`, `numpy==2.3.5`, `matplotlib==3.10.8`, `scipy==1.17.0`, `pyarrow==23.0.1`, `scikit-learn==1.8.0`, `nbformat==5.11.1`, `nbclient==0.11.0`, `pytest==8.4.2`, `huggingface_hub==1.31.0`, `ipykernel==6.29.5`, `jupyter_client==8.6.3`)
- **Note:** Interactive `notebook>=7` is declared in [requirements.txt](requirements.txt) for Jupyter UI users, though headless execution/testing uses `nbformat`, `nbclient`, `ipykernel`, and `jupyter_client` directly (`notebook` was not installed in the verification interpreter).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
```

### B. Upstream Kaggle GPU Feature-Extraction Environment (Informational — Already Completed)
All LLM inference and white-box/grey-box/black-box feature extraction are **already completed and saved** in `outputs/qwen3_4b_dev1000/`. Re-running Kaggle GPU jobs is **not needed** to reproduce or verify any Pattern Recognition assignment results.

- **Hardware:** `2 × NVIDIA Tesla T4` (`1,404.11 s` wall time for `1,000` items × `K = 10` stochastic draws)
- **Runtime (from `outputs/qwen3_4b_dev1000/dev_summary.json`):** `Python 3.13.16`, `torch 2.11.0+cu130`, `transformers 5.20.2`, `pandas 2.3.3`, `numpy 2.1.3`
- **Model & Precision:** `Qwen/Qwen3-4B-Instruct-2507`, pinned revision SHA `cdbee75f17c01a7cc42f958dc650907174af0554`, `torch.float16` (unquantized), `attn_implementation="eager"`

---

## 2. Seeds, Checksums & Manifest

- **Global Random Seed:** `42` (dataset subsampling, stratified holdout `80/20`, 5-fold nested CV, inner 3-fold CV, random subsampling `×20`, bootstrap `B=100`, paired bootstrap `B=2,000`, SVM `random_state=42`).
- **Split Isolation:** Track B uses **only** `train` splits (`500` `CommonsenseQA` + `500` `ARC-Challenge`). The earlier `40`-question pilot (`qwen3_4b_pilot`) sampled `20` items each from `validation` (`seed=42`); all remaining `validation` items (`1,201` CSQA + `279` ARC) and all `test` splits (`1,172` ARC + `1,140` CSQA) remain untouched.
- **Reproducibility Manifest:** [outputs/uncertainty_pr/reproducibility_manifest.json](outputs/uncertainty_pr/reproducibility_manifest.json)
  - `outputs/qwen3_4b_dev1000/targets.parquet` SHA-256:  
    `9f4052209d3ed8817147641c6f80ffa1e44d867f4fddb5e66f4c60889dc2eaed`
  - `outputs/uncertainty_pr/01_data/uncertainty_features_clean.parquet` SHA-256:  
    `389007b66830dac27e192e97e8003b312a857471f54bc4535ee647469e51e099`

---

## 3. Verifying vs. Regenerating Results

### Verify Frozen Results (Recommended — Non-Destructive, Offline)
```powershell
pytest -v experiments/tests/ test_notebooks_execution.py test_download_datasets.py
```
This runs the full test suite (`0` network calls required), including:
- Independent raw-`sklearn` metric recalculation from saved Parquet predictions (`< 1e-9` tolerance),
- Numerator/denominator and zero-target-domain-leakage assertions in `experiments/tests/test_final_audit.py`,
- Isolated temporary-directory dataset recovery test in `test_download_datasets.py`,
- Release-hygiene checks in `experiments/tests/test_release_hygiene.py`,
- Deterministic notebook-generation structural equivalence (without execution) in `experiments/tests/test_notebook_regeneration.py`.

### Re-Executing Notebooks (Optional — Modifies Timestamps / Overwrites Outputs)
Running `python experiments/pr_uncertainty/build_and_run_notebooks.py` regenerates and re-executes `notebooks/uncertainty_pr/01–04.ipynb` (preserving all header and footer methodology/documentation via `experiments/pr_uncertainty/notebook_docs.py`) and overwrites `outputs/uncertainty_pr/**`. Re-running is **not required** to verify frozen results and will update `generated_utc` inside `outputs/uncertainty_pr/reproducibility_manifest.json`.
