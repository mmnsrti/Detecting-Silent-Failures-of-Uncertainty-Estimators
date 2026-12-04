"""
Local pre-flight and post-run validation tests for the 1,000-sample development experiment
(`qwen3_4b_dev1000`), anti-leakage contract, unified reference answer, and checkpointing.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from parsing_and_metrics import (
    build_unified_mcq_messages,
    compute_consistency_metrics_with_ref,
    compute_ref_anchored_greybox_metrics,
    compute_silent_failure_targets,
    compute_structural_features,
    validate_no_target_leakage,
)

CFG_PATH = PROJECT_ROOT / "experiments" / "configs" / "qwen3_4b_dev1000.json"
DEV_SAMPLE_PATH = PROJECT_ROOT / "experiments" / "configs" / "dev_sample_1000.json"
PILOT_SAMPLE_PATH = PROJECT_ROOT / "experiments" / "configs" / "pilot_sample_40.json"


def test_dev_config_pinned_and_safe():
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["model_id"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert len(cfg["model_revision"]) == 40
    assert cfg["dtype"] == "float16"
    assert cfg["quantization"] is None
    assert cfg["n_per_dataset"] == 500
    assert cfg["k_stochastic_samples"] == 10
    assert cfg["datasets"]["CommonsenseQA"]["split"] == "train"
    assert cfg["datasets"]["ARC-Challenge"]["split"] == "train"


def test_dev_sample_1000_disjoint_from_pilot_and_heldout():
    dev = json.loads(DEV_SAMPLE_PATH.read_text(encoding="utf-8"))
    assert dev["total_samples"] == 1000
    assert dev["counts_by_dataset"] == {"CommonsenseQA": 500, "ARC-Challenge": 500}

    dev_ids = {it["id"] for it in dev["items"]}
    dev_uids = {it["sample_uid"] for it in dev["items"]}
    assert len(dev_ids) == 1000
    assert len(dev_uids) == 1000

    pilot = json.loads(PILOT_SAMPLE_PATH.read_text(encoding="utf-8"))
    pilot_ids = {it["id"] for it in pilot["items"]}
    assert not (dev_ids & pilot_ids), "Dev sample overlaps with pilot sample!"

    for pq_rel in (
        "datasets/commonsense_qa/data/validation-00000-of-00001.parquet",
        "datasets/commonsense_qa/data/test-00000-of-00001.parquet",
        "datasets/arc_challenge/ARC-Challenge/validation-00000-of-00001.parquet",
        "datasets/arc_challenge/ARC-Challenge/test-00000-of-00001.parquet",
    ):
        held_ids = set(pq.read_table(str(PROJECT_ROOT / pq_rel), columns=["id"]).to_pandas()["id"].astype(str))
        assert not (dev_ids & held_ids), f"Dev sample overlaps with held-out split {pq_rel}"

    for it in dev["items"]:
        assert it["split"] == "train"
        assert it["normalized_answer_key"] in it["canonical_letters"]


def test_anti_leakage_and_ref_anchored_metrics():
    gb = compute_ref_anchored_greybox_metrics({"A": 4.0, "B": 1.0, "C": 0.0, "D": -1.0}, ref_letter="B")
    validate_no_target_leakage(list(gb.keys()), "features_greybox")
    assert gb["gb_matches_ref"] == 0
    assert gb["ref_prob_margin"] < 0.0
    assert gb["argmax_answer"] == "A"

    with pytest.raises(ValueError, match="Target leakage"):
        validate_no_target_leakage(["sample_uid", "gb_gold_prob"], "bad_table")
    with pytest.raises(ValueError, match="Target leakage"):
        validate_no_target_leakage(["sample_uid", "is_correct"], "bad_table")

    cons = compute_consistency_metrics_with_ref("A", ["A"] * 7 + ["B"] * 3, num_choices=4)
    assert cons["consistency_ref"] == pytest.approx(0.7)
    assert cons["consistency_majority"] == pytest.approx(0.7)
    assert 0.0 < cons["inv_sample_entropy"] < 1.0

    item = {
        "question": "Why does ice float on liquid water?",
        "canonical_letters": ["A", "B", "C", "D"],
        "choice_texts": ["Lower density", "Higher mass", "Magnetic force", "Boiling point"],
    }
    msgs = build_unified_mcq_messages(item)
    assert len(msgs) == 2
    st = compute_structural_features(item, prompt_char_len=200, probe_token_len=55)
    assert st["question_words"] == 7
    assert st["option_count"] == 4
    validate_no_target_leakage(list(st.keys()), "features_structural")


def test_silent_failure_target_computation():
    tg = compute_silent_failure_targets(
        ref_answer="B",
        gold_answer="A",
        estimator_confidences={"bb_verbal_conf": 0.95, "gb_ref_prob": 0.75},
        thresholds=(0.7, 0.9),
    )
    assert tg["is_correct"] == 0
    assert tg["is_error"] == 1
    assert tg["sf_bb_verbal_conf_t70"] == 1
    assert tg["sf_bb_verbal_conf_t90"] == 1
    assert tg["sf_gb_ref_prob_t70"] == 1
    assert tg["sf_gb_ref_prob_t90"] == 0


def test_generated_dev1000_notebook_ast_and_worker_ast():
    nb_path = PROJECT_ROOT / "kaggle" / "qwen3_4b_dev1000" / "qwen3_4b_dev1000.ipynb"
    meta_path = PROJECT_ROOT / "kaggle" / "qwen3_4b_dev1000" / "kernel-metadata.json"
    assert nb_path.is_file() and meta_path.is_file()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    orch_src = "".join(nb["cells"][0]["source"])
    tree = ast.parse(orch_src)

    # Extract WORKER_SOURCE string literal and AST-validate the worker script too
    worker_src = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "WORKER_SOURCE" for t in node.targets
        ):
            worker_src = ast.literal_eval(node.value)
            break
    assert isinstance(worker_src, str) and len(worker_src) > 1000
    ast.parse(worker_src)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert "kaggle-private-byod/python" in meta["docker_image"]
    assert "KGAT_" not in orch_src and "KGAT_" not in worker_src


def test_retrieved_dev1000_outputs_and_anti_leakage():
    import numpy as np
    import pandas as pd

    out_dir = PROJECT_ROOT / "outputs" / "qwen3_4b_dev1000"
    summary_path = out_dir / "dev_summary.json"
    tensors_path = out_dir / "whitebox_tensors.npz"
    raw_path = out_dir / "raw_responses.jsonl"
    log_path = out_dir / "qwen3-4b-uncertainty-dev1000.log"
    targets_path = out_dir / "targets.parquet"

    for p in (summary_path, tensors_path, raw_path, log_path, targets_path):
        assert p.is_file(), f"Missing dev1000 output: {p}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["items_completed"] == 1000
    assert summary["model_revision"] == "cdbee75f17c01a7cc42f958dc650907174af0554"
    assert summary["dtype"] == "torch.float16"
    assert summary["quantization"] is None
    assert summary["n_gpus_used"] == 2
    assert summary["anti_leakage_verified"] is True

    for name in ("features_blackbox", "features_greybox", "features_whitebox", "features_structural"):
        df = pd.read_parquet(out_dir / f"{name}.parquet")
        assert len(df) == 1000
        assert df["sample_uid"].nunique() == 1000
        assert int(df.isna().sum().sum()) == 0
        validate_no_target_leakage(list(df.columns), name)

    tg = pd.read_parquet(targets_path)
    assert len(tg) == 1000
    assert int(tg.isna().sum().sum()) == 0
    assert tg["dataset"].value_counts().to_dict() == {"CommonsenseQA": 500, "ARC-Challenge": 500}

    npz = np.load(tensors_path)
    assert npz["hidden_states"].shape == (1000, 6, 2560)
    assert npz["mlp_outputs"].shape == (1000, 3, 2560)
    assert npz["attn_entropy"].shape == (1000, 36, 32)
    assert np.isfinite(npz["hidden_states"]).all()
    assert np.isfinite(npz["mlp_outputs"]).all()
    assert np.isfinite(npz["attn_entropy"]).all()

    log_txt = log_path.read_text(encoding="utf-8")
    assert "KGAT_" not in log_txt
    assert "Bearer " not in log_txt

