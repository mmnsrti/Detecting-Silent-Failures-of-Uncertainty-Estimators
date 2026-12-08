# Third-Party Notices and Content Boundaries

Original code, original notebook code/markdown, tests, and documentation authored in this repository are licensed under the **Apache License, Version 2.0** (`LICENSE`). **Nothing in `LICENSE` relicenses or alters the terms of third-party datasets, model licenses, external software packages, or third-party papers listed below.**

---

## Summary Table

| Component | Upstream Authors / Source | Declared Upstream License | Repository Files Covered | Notes / Redistribution Status |
|---|---|---|---|---|
| **CommonsenseQA** | Talmor et al. (NAACL 2019), `tau/commonsense_qa` | **MIT License** (as declared on Hugging Face dataset card) | `datasets/commonsense_qa/**`, plus CommonsenseQA question/choice text embedded in derived files (see below) | Attribution & MIT notice preserved below. |
| **ARC-Challenge** | Clark et al. (2018), Allen Institute for AI, `allenai/ai2_arc` | **CC BY-SA 4.0** (`https://creativecommons.org/licenses/by-sa/4.0/`) | `datasets/arc_challenge/**`, plus ARC-Challenge question/choice text embedded in derived files (see below) | Derived ARC records remain under **CC BY-SA 4.0** (Attribution + ShareAlike); Apache-2.0 does not apply. |
| **Qwen3-4B-Instruct-2507** | Qwen Team, Alibaba Cloud, `Qwen/Qwen3-4B-Instruct-2507` | **Apache License 2.0** | Model-generated text, logits/probabilities, scalar features, and extracted activation tensors (`outputs/qwen3_4b_pilot/`, `outputs/qwen3_4b_dev1000/`) | Model weights are **NOT** redistributed in this repository; outputs produced at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. |
| **Python Dependencies** | PyPI / SciPy / scikit-learn / Hugging Face ecosystems | Respective open-source licenses (BSD, MIT, Apache-2.0, PSF) | Not vendored; listed in `requirements.txt` and `requirements-lock.txt` | Installed separately via `pip`. |
| **Research Proposal PDF** | Repository owner / course team | Repository-owned (`Apache-2.0` unless otherwise noted) | `Detecting Silent Failures of Uncertainty Estimators.pdf` (tracked in root) | Authored as the course/research proposal; owner confirms no restricted third-party figures before public release. |
| **Course Write-ups (`docs/`, `docs/pr/`)** | Repository owner / course team | Repository-owned (`Apache-2.0` unless otherwise noted) | `docs/*.docx`, `docs/*.pdf`, `docs/pr/*.pdf` | Authored for the Pattern Recognition course; owner confirms public distribution preference. |

### Derived Files Containing Upstream Question/Choice Text
The following repository files embed sampled question/choice text or identifiers from **CommonsenseQA** (MIT) and **ARC-Challenge** (CC BY-SA 4.0):
- `experiments/configs/pilot_sample_40.json`
- `experiments/configs/dev_sample_1000.json`
- `outputs/qwen3_4b_pilot/pilot_records.csv`, `outputs/qwen3_4b_pilot/pilot_records.jsonl`
- `outputs/qwen3_4b_dev1000/raw_responses.jsonl`, `outputs/qwen3_4b_dev1000/dev_checkpoints/shard_0_items.json`, `outputs/qwen3_4b_dev1000/dev_checkpoints/shard_1_items.json`
- `kaggle/qwen3_4b_pilot/qwen3_4b_pilot.ipynb`, `kaggle/qwen3_4b_dev1000/qwen3_4b_dev1000.ipynb`

---

## Upstream Attribution & License Texts

### 1. CommonsenseQA (`tau/commonsense_qa`) — MIT License

- **Citation:** Alon Talmor, Jonathan Herzig, Nicholas Lourie, and Jonathan Berant. *CommonsenseQA: A Question Answering Challenge Targeting Commonsense Knowledge*. NAACL-HLT 2019.
- **License (as declared on the `tau/commonsense_qa` dataset card):** MIT License.

```text
Copyright (c) the CommonsenseQA authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 2. ARC-Challenge (`allenai/ai2_arc`) — CC BY-SA 4.0

- **Citation:** Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. *Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge*. arXiv:1803.05457 (2018), Allen Institute for AI.
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (**CC BY-SA 4.0**), `https://creativecommons.org/licenses/by-sa/4.0/`.
- **Statement of Changes & ShareAlike Notice:** Local copies in `datasets/arc_challenge/**` preserve the upstream Parquet splits. Derived ARC-Challenge records in the files listed above were converted in schema/JSON format, canonically re-indexed (`A..E`), deterministically subsampled (`seed=42`), and annotated with model responses and uncertainty metrics. Any adapted or derived ARC-Challenge material remains licensed under **CC BY-SA 4.0** (not Apache-2.0).

### 3. Qwen3-4B-Instruct-2507 (`Qwen/Qwen3-4B-Instruct-2507`) — Apache License 2.0

- **Author:** Qwen Team, Alibaba Cloud (`https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507`).
- **License:** Apache License 2.0 (`Apache-2.0`).
- **Usage Scope:** Model weights are not redistributed in this repository; outputs under `outputs/qwen3_4b_pilot/` and `outputs/qwen3_4b_dev1000/` contain model-generated text, option probabilities/logits, scalar metrics, and activation tensors extracted at revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
