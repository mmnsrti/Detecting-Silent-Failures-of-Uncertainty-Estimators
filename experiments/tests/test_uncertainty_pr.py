"""
Automated unit and integration tests for the Pattern Recognition uncertainty
classification pipeline (`experiments/pr_uncertainty/` and `notebooks/uncertainty_pr/`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from parsing_and_metrics import validate_no_target_leakage
from pr_uncertainty.data_loader import load_and_audit_dev1000
from pr_uncertainty.evaluation import compute_binary_metrics, evaluate_risk_coverage, get_continuous_score
from pr_uncertainty.models import (
    DiscreteNaiveBayes,
    MajorityClassifier,
    QuantileDiscretizer,
    TANBayesianNetwork,
    build_linear_svm,
    build_rbf_svm,
)


def test_load_and_audit_dev1000_integrity_and_no_leakage():
    bundle = load_and_audit_dev1000(PROJECT_ROOT)
    audit = bundle["audit_report"]
    assert audit["n_samples"] == 1000
    assert audit["class_counts"] == {"correct_0": 826, "incorrect_1": 174}
    assert audit["anti_leakage_passed"] is True

    for gname, gdf in bundle["X_groups"].items():
        assert len(gdf) == 1000
        assert int(gdf.isna().sum().sum()) == 0
        validate_no_target_leakage(list(gdf.columns), gname)
        assert "dataset" not in gdf.columns
        assert "sample_uid" not in gdf.columns

    assert "option_count" in bundle["X_groups"]["combined"].columns
    assert "option_count" not in bundle["X_groups"]["combined_no_optcount"].columns


def test_quantile_discretizer_handles_saturated_features():
    rng = np.random.default_rng(42)
    X_tr = np.column_stack([
        np.concatenate([np.ones(95), np.array([0.5, 0.6, 0.7, 0.8, 0.9])]),
        rng.normal(size=100),
    ])
    disc = QuantileDiscretizer(n_bins=4).fit(X_tr)
    X_d = disc.transform(X_tr)
    assert X_d.shape == (100, 2)
    assert X_d[:, 0].min() >= 0


def test_nbc_tan_and_svm_continuous_scores():
    bundle = load_and_audit_dev1000(PROJECT_ROOT)
    X = bundle["X_groups"]["greybox"]
    y = bundle["y"]
    X_tr, y_tr = X.iloc[:800], y[:800]
    X_te, y_te = X.iloc[800:], y[800:]

    maj = MajorityClassifier().fit(X_tr, y_tr)
    assert np.all(get_continuous_score(maj, X_te) == 0.0)

    nbc = DiscreteNaiveBayes(n_bins=4, alpha=1.0).fit(X_tr, y_tr)
    p_nbc = nbc.predict_proba(X_te)
    assert p_nbc.shape == (200, 2)
    assert np.allclose(p_nbc.sum(axis=1), 1.0)

    tan = TANBayesianNetwork(n_bins=4, alpha=1.0).fit(X_tr, y_tr)
    edges = tan.get_edges()
    assert len(edges) == len(tan.active_feature_names_) - 1
    p_tan = tan.predict_proba(X_te)
    assert np.allclose(p_tan.sum(axis=1), 1.0)

    lsvm = build_linear_svm(C=1.0).fit(X_tr, y_tr)
    rsvm = build_rbf_svm(C=1.0, gamma="scale").fit(X_tr, y_tr)
    s_l = get_continuous_score(lsvm, X_te)
    s_r = get_continuous_score(rsvm, X_te)
    assert s_l.shape == (200,) and s_r.shape == (200,)
    m = compute_binary_metrics(y_te, rsvm.predict(X_te), s_r)
    assert 0.5 < m["auroc"] <= 1.0


def test_risk_coverage_metric_identities():
    y_tr = np.array([0, 0, 0, 0, 1, 1, 0, 0, 0, 1])
    s_tr = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9, 0.15, 0.25, 0.35, 0.7])
    y_te = np.array([0, 0, 0, 1, 1])
    s_te = np.array([0.1, 0.2, 0.6, 0.3, 0.9])

    df_rc, aurc = evaluate_risk_coverage(y_tr, s_tr, y_te, s_te, coverages=(0.6, 1.0))
    assert 0.0 <= aurc <= 1.0
    row_full = df_rc[df_rc["target_coverage"] == 1.0].iloc[0]
    assert row_full["actual_coverage"] == pytest.approx(1.0)
    assert row_full["missed_error_rate"] == pytest.approx(1.0)
    assert row_full["silent_failure_rate"] == pytest.approx(0.4)
    assert row_full["selective_risk"] == pytest.approx(0.4)


def test_executed_notebooks_and_outputs_exist():
    nb_dir = PROJECT_ROOT / "notebooks" / "uncertainty_pr"
    for fname in (
        "01_prepare_uncertainty_features.ipynb",
        "02_statistics_and_normalization.ipynb",
        "03_uncertainty_classification.ipynb",
        "04_model_evaluation_and_comparison.ipynb",
    ):
        p = nb_dir / fname
        assert p.is_file(), f"Missing notebook {p}"
        nb = json.loads(p.read_text(encoding="utf-8"))
        has_outputs = any(c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")
        assert has_outputs, f"Notebook has no executed outputs: {p}"

    out_base = PROJECT_ROOT / "outputs" / "uncertainty_pr"
    expected = [
        out_base / "01_data" / "uncertainty_features_clean.parquet",
        out_base / "01_data" / "feature_catalog.csv",
        out_base / "02_stats_norm" / "descriptive_statistics.csv",
        out_base / "02_stats_norm" / "correct_vs_incorrect_stats.csv",
        out_base / "02_stats_norm" / "normalization_comparison.csv",
        out_base / "02_stats_norm" / "correct_vs_incorrect_distributions.png",
        out_base / "03_classification" / "pearson_target_correlations.csv",
        out_base / "03_classification" / "feature_group_comparison_cv.csv",
        out_base / "03_classification" / "tan_structure_edges.csv",
        out_base / "03_classification" / "tan_structure.png",
        out_base / "04_evaluation" / "holdout_metrics.csv",
        out_base / "04_evaluation" / "kfold_cv_metrics.csv",
        out_base / "04_evaluation" / "random_subsampling_metrics.csv",
        out_base / "04_evaluation" / "bootstrap_metrics.csv",
        out_base / "04_evaluation" / "loo_metrics.csv",
        out_base / "04_evaluation" / "learning_curves.csv",
        out_base / "04_evaluation" / "cross_domain_metrics.csv",
        out_base / "04_evaluation" / "matched_coverage_silent_failures.csv",
        out_base / "04_evaluation" / "roc_curves_holdout.png",
        out_base / "04_evaluation" / "risk_coverage_curves.png",
    ]
    for fp in expected:
        assert fp.is_file() and fp.stat().st_size > 0, f"Missing/empty output: {fp}"
