"""
Data loader, 1-to-1 join auditor, anti-leakage validator, and canonical scalar
feature-group definitions for the dev1000 LLM-error classification experiments.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from parsing_and_metrics import validate_no_target_leakage

DEV1000_DIR = PROJECT_ROOT / "outputs" / "qwen3_4b_dev1000"
DEV_SAMPLE_PATH = PROJECT_ROOT / "experiments" / "configs" / "dev_sample_1000.json"

META_COLS = ("sample_uid", "dataset", "split")

CONSTANT_FEATURES = (
    "bb_greedy_parse_ok",
    "bb_confidence_parse_ok",
    "bb_valid_sample_rate",
    "wb_hs_l0_norm",
)

EXACT_COMPLEMENT_FEATURES = (
    "bb_inv_sample_entropy",
    "gb_neg_norm_entropy",
)

DUPLICATE_IN_COMBINED = ("wb_probe_seq_len",)


class DropZeroVarianceTransformer(BaseEstimator, TransformerMixin):
    """Drop columns with zero variance on the training fold only."""

    def __init__(self, tol: float = 1e-12):
        self.tol = tol

    def fit(self, X: Any, y: Any = None) -> "DropZeroVarianceTransformer":
        arr = np.asarray(X, dtype=np.float64)
        stds = np.std(arr, axis=0)
        self.keep_mask_ = stds > self.tol
        if not np.any(self.keep_mask_):
            # Keep at least column 0 if everything is constant so downstream estimators do not fail on 0 cols
            self.keep_mask_[0] = True
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return arr[:, self.keep_mask_]


def load_and_audit_dev1000(
    root: Path = PROJECT_ROOT,
) -> Dict[str, Any]:
    """
    Load `outputs/qwen3_4b_dev1000/` artifacts, verify 1-to-1 sample_uid alignment,
    enforce zero nulls and zero target leakage, and construct clean scalar feature groups.
    """
    out_dir = root / "outputs" / "qwen3_4b_dev1000"
    sample_path = root / "experiments" / "configs" / "dev_sample_1000.json"

    df_bb = pd.read_parquet(out_dir / "features_blackbox.parquet")
    df_gb = pd.read_parquet(out_dir / "features_greybox.parquet")
    df_wb = pd.read_parquet(out_dir / "features_whitebox.parquet")
    df_st = pd.read_parquet(out_dir / "features_structural.parquet")
    df_tg = pd.read_parquet(out_dir / "targets.parquet")

    raw_records = [
        json.loads(line)
        for line in (out_dir / "raw_responses.jsonl").open("r", encoding="utf-8")
        if line.strip()
    ]
    dev_sample = json.loads(sample_path.read_text(encoding="utf-8"))

    # 1. Verify 1-to-1 alignment and zero nulls
    base_uids = list(df_tg["sample_uid"])
    assert len(base_uids) == 1000 and len(set(base_uids)) == 1000, "Expected 1000 unique sample_uids"
    for name, df in (
        ("features_blackbox", df_bb),
        ("features_greybox", df_gb),
        ("features_whitebox", df_wb),
        ("features_structural", df_st),
        ("targets", df_tg),
    ):
        assert list(df["sample_uid"]) == base_uids, f"UID alignment mismatch in {name}"
        assert int(df.isna().sum().sum()) == 0, f"Unexpected NaNs in {name}"

    assert [r["sample_uid"] for r in raw_records] == base_uids, "UID mismatch in raw_responses.jsonl"
    assert [it["sample_uid"] for it in dev_sample["items"]] == base_uids, "UID mismatch in dev_sample_1000.json"

    # 2. Enforce anti-leakage on all feature tables
    for name, df in (
        ("features_blackbox", df_bb),
        ("features_greybox", df_gb),
        ("features_whitebox", df_wb),
        ("features_structural", df_st),
    ):
        validate_no_target_leakage(list(df.columns), name)

    # 3. Verify target integrity (0 = correct, 1 = incorrect)
    y = df_tg["is_error"].to_numpy(dtype=np.int64)
    assert set(np.unique(y)).issubset({0, 1})
    assert np.array_equal(y, 1 - df_tg["is_correct"].to_numpy(dtype=np.int64))
    domains = df_tg["dataset"].to_numpy()
    uids = df_tg["sample_uid"].to_numpy()

    def _select_numeric(df: pd.DataFrame, exclude: Sequence[str] = ()) -> pd.DataFrame:
        excl = set(META_COLS) | set(exclude)
        cols = [c for c in df.columns if c not in excl]
        return df[cols].copy()

    x_structural = _select_numeric(df_st)
    x_structural_no_optcount = _select_numeric(df_st, exclude=("option_count",))
    x_blackbox = _select_numeric(df_bb, exclude=CONSTANT_FEATURES + EXACT_COMPLEMENT_FEATURES)
    x_greybox = _select_numeric(df_gb, exclude=CONSTANT_FEATURES + EXACT_COMPLEMENT_FEATURES)
    x_whitebox = _select_numeric(df_wb, exclude=CONSTANT_FEATURES)

    x_whitebox_nodupe = _select_numeric(df_wb, exclude=CONSTANT_FEATURES + DUPLICATE_IN_COMBINED)
    x_combined = pd.concat([x_structural, x_blackbox, x_greybox, x_whitebox_nodupe], axis=1)
    x_combined_no_optcount = pd.concat(
        [x_structural_no_optcount, x_blackbox, x_greybox, x_whitebox_nodupe], axis=1
    )

    x_groups = {
        "structural": x_structural,
        "blackbox": x_blackbox,
        "greybox": x_greybox,
        "whitebox": x_whitebox,
        "combined": x_combined,
        "combined_no_optcount": x_combined_no_optcount,
    }

    # Final anti-leakage check on assembled modeling DataFrames
    for gname, gdf in x_groups.items():
        validate_no_target_leakage(list(gdf.columns), f"group_{gname}")

    # Full unpruned scalar table (for statistical/diagnostic inspection only)
    all_raw_scalar = pd.concat(
        [
            df_st[["sample_uid", "dataset", "split"]],
            _select_numeric(df_st),
            _select_numeric(df_bb),
            _select_numeric(df_gb),
            _select_numeric(df_wb, exclude=DUPLICATE_IN_COMBINED),
        ],
        axis=1,
    )

    audit_report = {
        "n_samples": int(len(y)),
        "class_counts": {"correct_0": int((y == 0).sum()), "incorrect_1": int((y == 1).sum())},
        "error_rate": float(y.mean()),
        "by_dataset": {
            ds: {
                "n": int((domains == ds).sum()),
                "correct_0": int(((domains == ds) & (y == 0)).sum()),
                "incorrect_1": int(((domains == ds) & (y == 1)).sum()),
                "error_rate": float(y[domains == ds].mean()),
            }
            for ds in sorted(np.unique(domains).tolist())
        },
        "group_feature_counts": {k: int(v.shape[1]) for k, v in x_groups.items()},
        "excluded_constant_features": list(CONSTANT_FEATURES),
        "excluded_complement_features": list(EXACT_COMPLEMENT_FEATURES),
        "excluded_duplicate_in_combined": list(DUPLICATE_IN_COMBINED),
        "low_option_mass_lt_0_1_count": int((df_gb["gb_option_mass_in_vocab"] < 0.1).sum()),
        "ref_argmax_disagreement_count": int((df_gb["gb_matches_ref"] == 0).sum()),
        "anti_leakage_passed": True,
    }

    return {
        "X_groups": x_groups,
        "all_raw_scalar": all_raw_scalar,
        "raw_tables": {
            "structural": df_st,
            "blackbox": df_bb,
            "greybox": df_gb,
            "whitebox": df_wb,
            "targets": df_tg,
        },
        "raw_responses": raw_records,
        "y": y,
        "domains": domains,
        "uids": uids,
        "audit_report": audit_report,
    }
