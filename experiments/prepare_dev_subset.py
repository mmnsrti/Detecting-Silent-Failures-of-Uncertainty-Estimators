"""
Deterministically sample 500 labeled CommonsenseQA training items and 500 labeled
ARC-Challenge training items (`seed=42`) for the development experiment.
Verifies zero overlap with `pilot_sample_40.json` and all validation/test splits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import pyarrow.parquet as pq

from parsing_and_metrics import normalize_choices_and_answer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "experiments" / "configs" / "qwen3_4b_dev1000.json"
PILOT_SAMPLE_PATH = PROJECT_ROOT / "experiments" / "configs" / "pilot_sample_40.json"
OUTPUT_SAMPLE_PATH = PROJECT_ROOT / "experiments" / "configs" / "dev_sample_1000.json"

HELD_OUT_PARQUETS = (
    PROJECT_ROOT / "datasets" / "commonsense_qa" / "data" / "validation-00000-of-00001.parquet",
    PROJECT_ROOT / "datasets" / "commonsense_qa" / "data" / "test-00000-of-00001.parquet",
    PROJECT_ROOT / "datasets" / "arc_challenge" / "ARC-Challenge" / "validation-00000-of-00001.parquet",
    PROJECT_ROOT / "datasets" / "arc_challenge" / "ARC-Challenge" / "test-00000-of-00001.parquet",
)


def _load_held_out_ids() -> Set[str]:
    ids: Set[str] = set()
    if PILOT_SAMPLE_PATH.is_file():
        pilot = json.loads(PILOT_SAMPLE_PATH.read_text(encoding="utf-8"))
        ids.update(str(item["id"]) for item in pilot.get("items", []))
    for pq_path in HELD_OUT_PARQUETS:
        if pq_path.is_file():
            tbl = pq.read_table(str(pq_path), columns=["id"]).to_pandas()
            ids.update(tbl["id"].astype(str).tolist())
    return ids


def sample_dev_questions(
    config_path: Path = CONFIG_PATH,
    output_path: Path = OUTPUT_SAMPLE_PATH,
) -> Dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    n_per_ds = int(cfg["n_per_dataset"])
    rng = np.random.default_rng(seed)

    held_out_ids = _load_held_out_ids()
    records: List[Dict[str, Any]] = []
    counts_by_dataset: Dict[str, int] = {}

    for ds_name, ds_cfg in cfg["datasets"].items():
        if ds_cfg["split"] != "train":
            raise ValueError(f"Dev sampling must use train split, got {ds_cfg['split']!r}")
        parquet_path = PROJECT_ROOT / ds_cfg["parquet_path"]
        if not parquet_path.is_file():
            raise FileNotFoundError(f"Missing dataset parquet: {parquet_path}")

        df = pq.read_table(str(parquet_path)).to_pandas()
        labeled_df = df[df["answerKey"].astype(str).str.strip() != ""].reset_index(drop=True)
        # Enforce disjointness from pilot / validation / test IDs
        eligible_df = labeled_df[~labeled_df["id"].astype(str).isin(held_out_ids)].reset_index(drop=True)
        if len(eligible_df) < n_per_ds:
            raise ValueError(f"{ds_name} has only {len(eligible_df)} eligible rows (< {n_per_ds})")

        chosen_indices = sorted(rng.choice(len(eligible_df), size=n_per_ds, replace=False).tolist())
        counts_by_dataset[ds_name] = len(chosen_indices)

        for local_idx, row_idx in enumerate(chosen_indices):
            row = eligible_df.iloc[int(row_idx)]
            choices = row["choices"]
            norm = normalize_choices_and_answer(
                labels=list(choices["label"]),
                texts=list(choices["text"]),
                raw_answer_key=str(row["answerKey"]),
            )
            records.append(
                {
                    "sample_uid": f"{ds_name}__{ds_cfg['split']}__{local_idx:03d}",
                    "dataset": ds_name,
                    "split": ds_cfg["split"],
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

    # Deduplication & disjointness assertions
    uids = [r["sample_uid"] for r in records]
    qids = [r["id"] for r in records]
    assert len(uids) == len(set(uids)) == 2 * n_per_ds
    assert len(qids) == len(set(qids)), "Duplicate question IDs in dev sample"
    assert not (set(qids) & held_out_ids), "Overlap detected with held-out/pilot IDs"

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
    out = sample_dev_questions()
    print(f"Wrote {out['total_samples']} dev items to {OUTPUT_SAMPLE_PATH}: {out['counts_by_dataset']}")
