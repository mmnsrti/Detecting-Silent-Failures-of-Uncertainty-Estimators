"""
Unit and integration tests for the Kaggle Qwen3-4B feasibility pilot pipeline.
"""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
sys.path.insert(0, str(PROJECT_ROOT / "kaggle"))

from parsing_and_metrics import (
    build_blackbox_messages,
    build_probe_messages,
    compute_consistency_metrics,
    compute_option_distribution_metrics,
    normalize_choices_and_answer,
    parse_answer_and_confidence,
    resolve_option_token_ids,
)
from prepare_pilot_subset import OUTPUT_SAMPLE_PATH, sample_labeled_questions
from submit_and_fetch import sanitize_text


class MockTokenizer:
    """Minimal mock tokenizer verifying boundary-aware option token resolution."""

    def __init__(self, mode: str = "direct"):
        self.mode = mode
        self._vocab = {
            "prefix": [10, 20, 30],
            "A": 100,
            "B": 101,
            "C": 102,
            "D": 103,
            "E": 104,
            " A": 200,
            " B": 201,
            " C": 202,
            " D": 203,
            " E": 204,
        }

    def encode(self, text: str, add_special_tokens: bool = False):
        if text == "Answer: ":
            return list(self._vocab["prefix"])
        if text.startswith("Answer: "):
            suffix = text[len("Answer: ") :]
            if self.mode == "direct" and suffix in ("A", "B", "C", "D", "E"):
                return list(self._vocab["prefix"]) + [self._vocab[suffix]]
            if self.mode == "space_prefixed" and suffix in (" A", " B", " C", " D", " E"):
                return list(self._vocab["prefix"]) + [self._vocab[suffix]]
            if self.mode == "space_prefixed" and suffix in ("A", "B", "C", "D", "E"):
                # Simulate BPE merging trailing space differently when direct
                return [10, 20, 999, self._vocab[suffix]]
        if text in self._vocab and isinstance(self._vocab[text], int):
            return [self._vocab[text]]
        return [1, 2]


def test_pilot_sample_40_contents():
    payload = sample_labeled_questions()
    assert OUTPUT_SAMPLE_PATH.is_file()
    assert payload["total_samples"] == 40
    assert payload["counts_by_dataset"] == {"CommonsenseQA": 20, "ARC-Challenge": 20}

    for item in payload["items"]:
        assert item["question"]
        assert len(item["canonical_letters"]) == len(item["choice_texts"])
        assert item["normalized_answer_key"] in item["canonical_letters"]
        assert item["raw_answer_key"] != ""


def test_normalize_choices_numeric_and_letter():
    arc = normalize_choices_and_answer(["1", "2", "3", "4"], ["a1", "a2", "a3", "a4"], "3")
    assert arc["canonical_letters"] == ["A", "B", "C", "D"]
    assert arc["normalized_answer_key"] == "C"

    csqa = normalize_choices_and_answer(["A", "B", "C", "D", "E"], ["x"] * 5, "E")
    assert csqa["normalized_answer_key"] == "E"

    with pytest.raises(ValueError):
        normalize_choices_and_answer(["A", "B"], ["x", "y"], "Z")


def test_parse_answer_and_confidence_variants():
    letters = ["A", "B", "C", "D", "E"]

    r1 = parse_answer_and_confidence("Answer: C\nConfidence: 85%", letters)
    assert r1 == {"answer": "C", "confidence": 0.85, "parse_ok": True, "confidence_parse_ok": True}

    r2 = parse_answer_and_confidence("**Final Answer:** (B)\nConfidence: 0.72", letters)
    assert r2["answer"] == "B" and r2["confidence"] == pytest.approx(0.72)

    r3 = parse_answer_and_confidence('{"answer": "D", "confidence": 90}', letters)
    assert r3["answer"] == "D" and r3["confidence"] == pytest.approx(0.90)

    r4 = parse_answer_and_confidence("Answer: 2\nConfidence: 40/100", letters)
    assert r4["answer"] == "B" and r4["confidence"] == pytest.approx(0.40)

    r5 = parse_answer_and_confidence("I cannot determine the answer.", letters)
    assert r5["parse_ok"] is False and r5["answer"] is None


def test_consistency_metrics():
    c1 = compute_consistency_metrics("B", ["B", "B", "C"])
    assert c1["majority_answer"] == "B"
    assert c1["consistency_majority"] == pytest.approx(2 / 3)
    assert c1["consistency_greedy"] == pytest.approx(2 / 3)
    assert c1["unique_answer_count"] == 2
    assert c1["sample_answer_entropy"] > 0.0

    c2 = compute_consistency_metrics("A", [None, None, None])
    assert c2["valid_sample_count"] == 0
    assert c2["consistency_majority"] == 0.0


def test_option_distribution_metrics_math_and_invariance():
    logits = {"A": 2.0, "B": 0.0, "C": 0.0, "D": 0.0}
    shifted = {k: v + 100.0 for k, v in logits.items()}
    m1 = compute_option_distribution_metrics(logits, gold_letter="A")
    m2 = compute_option_distribution_metrics(shifted, gold_letter="A")

    assert sum(m1["option_probs"].values()) == pytest.approx(1.0)
    assert m1["argmax_answer"] == "A"
    assert m1["max_prob"] == pytest.approx(m2["max_prob"])
    assert m1["entropy"] == pytest.approx(m2["entropy"])
    assert m1["prob_margin"] == pytest.approx(m1["option_probs"]["A"] - m1["option_probs"]["B"])
    assert m1["logit_margin"] == pytest.approx(2.0)
    assert m1["gold_nll"] == pytest.approx(-math.log(m1["gold_prob"]))

    # Uniform logits -> maximum entropy and zero margin
    uniform = compute_option_distribution_metrics({"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0}, "B")
    assert uniform["normalized_entropy"] == pytest.approx(1.0)
    assert uniform["prob_margin"] == pytest.approx(0.0)

    # Full vocab check
    full_v = np.full(500, -10.0, dtype=np.float64)
    full_v[100] = 5.0
    full_v[101] = 3.0
    full_v[102] = 1.0
    full_v[103] = 0.0
    mv = compute_option_distribution_metrics(
        {"A": 5.0, "B": 3.0, "C": 1.0, "D": 0.0},
        gold_letter="A",
        full_vocab_logits=full_v,
    )
    assert 0.9 < mv["option_mass_in_vocab"] <= 1.0
    assert mv["full_vocab_entropy"] >= 0.0


def test_resolve_option_token_ids_modes():
    m_direct, v_direct = resolve_option_token_ids(MockTokenizer("direct"), "Answer: ", ["A", "B", "C", "D"])
    assert v_direct == "direct"
    assert m_direct == {"A": 100, "B": 101, "C": 102, "D": 103}

    m_space, v_space = resolve_option_token_ids(
        MockTokenizer("space_prefixed"), "Answer: ", ["A", "B", "C", "D"]
    )
    assert v_space == "space_prefixed"
    assert m_space == {"A": 200, "B": 201, "C": 202, "D": 203}


def test_prompt_builders():
    item = {
        "question": "What orbits Earth?",
        "canonical_letters": ["A", "B", "C"],
        "choice_texts": ["Mars", "Moon", "Venus"],
    }
    bb = build_blackbox_messages(item)
    pr = build_probe_messages(item)
    assert len(bb) == 2 and len(pr) == 2
    assert "A. Mars" in bb[1]["content"]
    assert "Confidence:" in bb[0]["content"]


def test_generated_kaggle_notebook_and_metadata():
    nb_path = PROJECT_ROOT / "kaggle" / "qwen3_4b_pilot" / "qwen3_4b_pilot.ipynb"
    meta_path = PROJECT_ROOT / "kaggle" / "qwen3_4b_pilot" / "kernel-metadata.json"
    assert nb_path.is_file()
    assert meta_path.is_file()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    source = "".join(nb["cells"][0]["source"])
    ast.parse(source)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert "kaggle-private-byod/python" in meta["docker_image"]
    assert "KGAT_" not in source and "KGAT_" not in json.dumps(meta)


def test_log_sanitization():
    raw = "Authorization: Bearer abc.def.ghi token KGAT_123456 url https://www.kaggleusercontent.com/kf/123/secret/out.json"
    cleaned = sanitize_text(raw)
    assert "abc.def.ghi" not in cleaned
    assert "KGAT_123456" not in cleaned
    assert "https://www.kaggleusercontent.com" not in cleaned


def test_retrieved_kaggle_smoke_and_pilot_outputs():
    import pandas as pd

    smoke_json = PROJECT_ROOT / "outputs" / "kaggle_smoke_test" / "smoke_test_result.json"
    assert smoke_json.is_file()
    smoke = json.loads(smoke_json.read_text(encoding="utf-8"))
    assert smoke["cuda_available"] is True
    assert smoke["device_count"] == 2
    assert smoke["matmul_ok"] is True

    pilot_dir = PROJECT_ROOT / "outputs" / "qwen3_4b_pilot"
    summary_path = pilot_dir / "pilot_summary.json"
    records_csv = pilot_dir / "pilot_records.csv"
    records_jsonl = pilot_dir / "pilot_records.jsonl"
    tensors_path = pilot_dir / "pilot_tensors.npz"
    log_path = pilot_dir / "qwen3-4b-uncertainty-pilot.log"

    for p in (summary_path, records_csv, records_jsonl, tensors_path, log_path):
        assert p.is_file(), f"Missing pilot output: {p}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["dtype"] == "torch.float16"
    assert summary["quantization"] is None
    assert summary["throughput"]["items_completed"] == 40
    assert summary["throughput"]["total_wall_seconds"] < 1800
    assert all(
        summary["access_verification"][k] is True
        for k in (
            "blackbox_ok",
            "greybox_ok",
            "whitebox_hidden_states_ok",
            "whitebox_mlp_activations_ok",
            "whitebox_attentions_ok",
        )
    )

    df = pd.read_csv(records_csv)
    assert len(df) == 40
    assert df["dataset"].value_counts().to_dict() == {"CommonsenseQA": 20, "ARC-Challenge": 20}

    npz = np.load(tensors_path)
    assert npz["hidden_states"].shape == (40, 6, 2560)
    assert npz["mlp_outputs"].shape == (40, 3, 2560)
    assert npz["mlp_gated_activations"].shape == (40, 3, 9728)
    assert npz["attn_entropy"].shape == (40, 36, 32)
    assert np.isfinite(npz["hidden_states"]).all()
    assert np.isfinite(npz["mlp_outputs"]).all()
    assert np.isfinite(npz["attn_entropy"]).all()

    log_txt = log_path.read_text(encoding="utf-8")
    assert "KGAT_" not in log_txt
    assert "Bearer " not in log_txt

