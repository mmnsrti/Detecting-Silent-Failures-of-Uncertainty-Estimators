"""
Deterministically sample 20 labeled questions from each existing dataset
(CommonsenseQA validation and ARC-Challenge validation) for the Kaggle pilot.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pyarrow.parquet as pq

from parsing_and_metrics import normalize_choices_and_answer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "experiments" / "configs" / "qwen3_4b_pilot.json"
OUTPUT_SAMPLE_PATH = PROJECT_ROOT / "experiments" / "configs" / "pilot_sample_40.json"


def sample_labeled_questions(config_path: Path = CONFIG_PATH, output_path: Path = OUTPUT_SAMPLE_PATH) -> Dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    n_per_ds = int(cfg["n_per_dataset"])
    rng = np.random.default_rng(seed)

    records: List[Dict[str, Any]] = []
    counts_by_dataset: Dict[str, int] = {}

    for ds_name, ds_cfg in cfg["datasets"].items():
        parquet_path = PROJECT_ROOT / ds_cfg["parquet_path"]
        if not parquet_path.is_file():
            raise FileNotFoundError(f"Missing dataset parquet: {parquet_path}")

        df = pq.read_table(str(parquet_path)).to_pandas()
        labeled_df = df[df["answerKey"].astype(str).str.strip() != ""].reset_index(drop=True)
        if len(labeled_df) < n_per_ds:
            raise ValueError(f"{ds_name} has only {len(labeled_df)} labeled rows (< {n_per_ds})")

        chosen_indices = sorted(rng.choice(len(labeled_df), size=n_per_ds, replace=False).tolist())
        counts_by_dataset[ds_name] = len(chosen_indices)

        for local_idx, row_idx in enumerate(chosen_indices):
            row = labeled_df.iloc[int(row_idx)]
            choices = row["choices"]
            norm = normalize_choices_and_answer(
                labels=list(choices["label"]),
                texts=list(choices["text"]),
                raw_answer_key=str(row["answerKey"]),
            )
            records.append(
                {
                    "sample_uid": f"{ds_name}__{ds_cfg['split']}__{local_idx:02d}",
                    "dataset": ds_name,
                    "split": ds_cfg["split"],
                    "source_row_index": int(row_idx),
                    "id": str(row["id"]),
                    "question": str(row["question"]).strip(),
                    "question_concept": str(row.get("question_concept", "")).strip()
                    if "question_concept" in row
                    else "",
                    "canonical_letters": norm["canonical_letters"],
                    "raw_labels": norm["raw_labels"],
                    "choice_texts": norm["choice_texts"],
                    "raw_answer_key": norm["raw_answer_key"],
                    "normalized_answer_key": norm["normalized_answer_key"],
                }
            )

    payload = {
        "experiment_name": cfg["experiment_name"],
        "seed": seed,
        "n_per_dataset": n_per_ds,
        "total_samples": len(records),
        "counts_by_dataset": counts_by_dataset,
        "items": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = sample_labeled_questions()
    print(f"Wrote {out['total_samples']} labeled items to {OUTPUT_SAMPLE_PATH}: {out['counts_by_dataset']}")
