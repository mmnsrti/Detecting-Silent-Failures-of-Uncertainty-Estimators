# Kaggle GPU Integration, Runtime Configuration, and Troubleshooting History

## 1. Verified Integration Summary

- **Primary Execution Interface:** Kaggle CLI `2.2.5` (`kagglesdk 0.1.39`) on Python `3.13.1`.
- **Authentication:** OAuth (`kaggle auth login`), credentials stored strictly outside the repository at `~/.kaggle/credentials.json` (never committed to Git).
- **Verified Account:** `mmnosrati`
- **Verified Quota (post-smoke-test):** `GPU: 0.01h used / 29.99h remaining` (`30.00h` weekly quota); `TPU: 0.00h used / 20.00h remaining` (`20.00h` weekly quota).
- **Kaggle MCP Server:** Configured globally in `~/.gemini/config/mcp_config.json` targeting `https://www.kaggle.com/mcp` via `npx.cmd -y mcp-remote https://www.kaggle.com/mcp`. Tool schemas were discovered (`68` tools), and direct HTTP calls with `kaggle auth print-access-token` succeeded (`HTTP 200`, `tools/list`, `get_accelerator_quota`, `get_notebook_info`, `list_notebook_session_output`). Native Antigravity `call_mcp_tool` execution remains paused pending interactive `mcp-remote` OAuth completion; Kaggle CLI is the primary verified execution interface.

## 2. Verified GPU Runtime Configuration

Successful GPU runs on Kaggle via `kaggle kernels push` require:

- `"kernel_type": "notebook"`
- `"enable_gpu": true`
- `"machine_shape": "NvidiaTeslaT4"` (alongside CLI flag `--accelerator NvidiaTeslaT4`)
- `"docker_image_pinning_type": "original"`
- `"docker_image": "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"`
- `"enable_internet": true` when downloading Hugging Face models/weights (e.g., `Qwen/Qwen3-4B-Instruct-2507`); `"enable_internet": false` for offline smoke checks.

Reference configuration and notebook are archived in [kaggle/smoke_test/kernel-metadata.json](../kaggle/smoke_test/kernel-metadata.json) and [kaggle/smoke_test/smoke_test.ipynb](../kaggle/smoke_test/smoke_test.ipynb).

## 3. Verified GPU Smoke Test Results (`mmnosrati/antigravity-gpu-smoke-v2`, v5)

- **Status:** `KernelWorkerStatus.COMPLETE`
- **Container Runtime:** Python `3.13.16` on `Linux-6.18.55+-x86_64-with-glibc2.39`, PyTorch `2.11.0+cu130`
- **Hardware Attached (`nvidia-smi`):**
  - GPU `0`: `Tesla T4`, `15360 MiB` (`14.56 GB` reported by PyTorch), driver `580.178.04`, compute capability `7.5`
  - GPU `1`: `Tesla T4`, `15360 MiB` (`14.56 GB` reported by PyTorch), driver `580.178.04`, compute capability `7.5`
- **Verification Checks:**
  - `torch.cuda.is_available() == True`
  - `torch.cuda.device_count() == 2`
  - `512 × 512` CUDA FP32 matmul + `torch.cuda.synchronize()`: `matmul_ok == True` (`matmul_sum: 22234.865234375`)
- **Archived Outputs:** [outputs/kaggle_smoke_test/smoke_test_result.json](../outputs/kaggle_smoke_test/smoke_test_result.json) and [outputs/kaggle_smoke_test/antigravity-gpu-smoke-v2.log](../outputs/kaggle_smoke_test/antigravity-gpu-smoke-v2.log).

## 4. Troubleshooting History

1. **`antigravity-gpu-smoke-test` v1 (`script`, string `"enable_gpu": "true"`, no `machine_shape`, no `docker_image`):**
   - Server defaulted to CPU image `gcr.io/kaggle-images/python@sha256:7de5e149...` (`torch 2.11.0+cpu`), `nvidia-smi` absent.
2. **`antigravity-gpu-smoke-test` v2–v3 & `antigravity-gpu-smoke-v2` v1 (`enable_gpu: true`, `machine_shape: "NvidiaTeslaT4"`, `--accelerator NvidiaTeslaT4`, no `docker_image`):**
   - Server stored `enable_gpu: true` and `machine_shape: "NvidiaTeslaT4"`, yet auto-assigned the CPU image `gcr.io/kaggle-images/python@sha256:7de5e149...` (`torch 2.11.0+cpu`).
3. **`antigravity-gpu-smoke-v2` v3–v4 (explicit CUDA 13.0 image `gcr.io/kaggle-private-byod/python@sha256:fc720c15...`):**
   - Container booted with `torch 2.11.0+cu130`, confirming image selection was fixed. However, prior to account-level verification on the Kaggle web UI, the host scheduler did not attach NVIDIA GPUs (`nvidia-smi` missing, `0s` GPU quota consumed).
4. **Resolution (`antigravity-gpu-smoke-v2` v5):**
   - After account verification via the Kaggle web interface (where `enable_internet` also became available on new web UI notebooks), pushing v5 with `--accelerator NvidiaTeslaT4` and the pinned CUDA 13.0 image immediately attached `2 × Tesla T4` GPUs and passed all CUDA checks.
5. **Local `pytest` baseline note:**
   - Running `test_download_datasets.py::test_corrupt_file_auto_recovery` locally failed because `cas-server.xethub.hf.co` was unreachable in this local environment; the test intentionally corrupts and deletes `datasets/arc_challenge/ARC-Challenge/validation-00000-of-00001.parquet` before attempting re-download. The file was restored via `git restore`.

## 5. Current Limitations

- **Quota & Session Limits:** Weekly GPU quota is `30.00h` (currently `29.99h` remaining, resets weekly on Saturday `00:00 UTC`); single-run CLI timeout is capped conservatively (`<= 1800s` for pilot runs, Kaggle hard cap `12h`).
- **Eager Attention Requirement:** Extracting white-box attention weights (`output_attentions=True`) in `transformers` requires `attn_implementation="eager"` rather than `sdpa`/`flash_attention_2`, increasing per-forward attention memory slightly (`O(seq_len^2)`).
- **Kaggle `kernels push` Single-Code-File Upload:** `kaggle kernels push` uploads `code_file` rather than arbitrary local data folders, so small pilot subsets must be embedded reproducibly in the generated notebook or mounted via a Kaggle Dataset.
- **Native Antigravity MCP OAuth:** `call_mcp_tool` requires completing `mcp-remote` browser OAuth; Kaggle CLI (`kaggle`) handles all submission, polling, log, and output retrieval autonomously in the meantime.
