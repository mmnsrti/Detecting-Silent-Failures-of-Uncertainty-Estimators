"""
Independent verification suite for the Final Pattern Recognition Audit.
Recomputes all reported classification and selective-failure metrics directly
from saved prediction files and checks anti-leakage guarantees.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from pr_uncertainty.data_loader import load_and_audit_dev1000
from pr_uncertainty.evaluation import evaluate_cross_domain
from pr_uncertainty.models import DiscreteNaiveBayes, TANBayesianNetwork, build_rbf_svm

OUT_PR = PROJECT_ROOT / "outputs" / "uncertainty_pr"
OUT_03 = OUT_PR / "03_classification"
OUT_04 = OUT_PR / "04_evaluation"


def _independent_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    acc = float(accuracy_score(y_true, y_pred))
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": acc,
        "error_rate": 1.0 - acc,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "fpr": float(fp / (tn + fp)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc": float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
    }


def test_independent_recalculation_holdout_oof_loo_and_cross_domain():
    # 1. Holdout (n=200)
    ho_preds = pd.read_parquet(OUT_04 / "holdout_predictions.parquet")
    ho_csv = pd.read_csv(OUT_04 / "holdout_metrics.csv").set_index("model")
    y_ho = ho_preds["y_is_error"].to_numpy(dtype=np.int64)
    assert len(ho_preds) == 200
    for model, row in ho_csv.iterrows():
        calc = _independent_metrics(
            y_ho,
            ho_preds[f"{model}__pred"].to_numpy(dtype=np.int64),
            ho_preds[f"{model}__score"].to_numpy(dtype=np.float64),
        )
        for k, val in calc.items():
            assert row[k] == pytest.approx(val, abs=1e-9), f"Holdout mismatch {model}.{k}"

    # 2. Primary 5-Fold Nested CV Pooled OOF (n=1000)
    oof_p = pd.read_parquet(OUT_04 / "oof_primary_predictions.parquet")
    cv_csv = pd.read_csv(OUT_04 / "kfold_cv_metrics.csv").set_index("model")
    y_oof = oof_p["y_is_error"].to_numpy(dtype=np.int64)
    assert len(oof_p) == 1000
    for model, row in cv_csv.iterrows():
        calc = _independent_metrics(
            y_oof,
            oof_p[f"{model}__pred"].to_numpy(dtype=np.int64),
            oof_p[f"{model}__score"].to_numpy(dtype=np.float64),
        )
        assert row["pooled_auroc"] == pytest.approx(calc["auroc"], abs=1e-9)
        assert row["pooled_ap"] == pytest.approx(calc["average_precision"], abs=1e-9)
        assert row["pooled_balanced_accuracy"] == pytest.approx(calc["balanced_accuracy"], abs=1e-9)
        assert row["pooled_f1"] == pytest.approx(calc["f1"], abs=1e-9)

    # 3. Feature-Group Comparison Pooled OOF (NB03, 24 group x model pairs)
    oof_fg = pd.read_parquet(OUT_03 / "oof_predictions.parquet")
    fg_csv = pd.read_csv(OUT_03 / "feature_group_comparison_cv.csv")
    y_fg = oof_fg["y_is_error"].to_numpy(dtype=np.int64)
    assert len(fg_csv) == 24
    for _, row in fg_csv.iterrows():
        prefix = f"{row['feature_group']}__{row['model']}"
        calc = _independent_metrics(
            y_fg,
            oof_fg[f"{prefix}__pred"].to_numpy(dtype=np.int64),
            oof_fg[f"{prefix}__score"].to_numpy(dtype=np.float64),
        )
        assert row["pooled_auroc"] == pytest.approx(calc["auroc"], abs=1e-9)
        assert row["pooled_ap"] == pytest.approx(calc["average_precision"], abs=1e-9)
        assert row["pooled_balanced_accuracy"] == pytest.approx(calc["balanced_accuracy"], abs=1e-9)
        assert row["pooled_f1"] == pytest.approx(calc["f1"], abs=1e-9)

    # 4. Exact LOO (n=1000)
    loo_preds = pd.read_parquet(OUT_04 / "loo_predictions.parquet")
    loo_csv = pd.read_csv(OUT_04 / "loo_metrics.csv").set_index("model")
    y_loo = loo_preds["y_is_error"].to_numpy(dtype=np.int64)
    for model, row in loo_csv.iterrows():
        calc = _independent_metrics(
            y_loo,
            loo_preds[f"{model}__pred"].to_numpy(dtype=np.int64),
            loo_preds[f"{model}__score"].to_numpy(dtype=np.float64),
        )
        for k, val in calc.items():
            assert row[k] == pytest.approx(val, abs=1e-9), f"LOO mismatch {model}.{k}"

    # 5. Cross-Domain (22 combinations across combined_no_optcount and greybox)
    cd_preds = pd.read_parquet(OUT_04 / "cross_domain_predictions.parquet")
    cd_csv = pd.read_csv(OUT_04 / "cross_domain_metrics.csv")
    for _, row in cd_csv.iterrows():
        sub = cd_preds[
            (cd_preds["direction"] == row["direction"])
            & (cd_preds["feature_set"] == row["feature_set"])
            & (cd_preds["model"] == row["model"])
        ]
        assert len(sub) == int(row["n"])
        calc = _independent_metrics(
            sub["y_true"].to_numpy(dtype=np.int64),
            sub["y_pred"].to_numpy(dtype=np.int64),
            sub["y_score"].to_numpy(dtype=np.float64),
        )
        for k, val in calc.items():
            assert row[k] == pytest.approx(val, abs=1e-9), f"Cross-domain mismatch {row['direction']}.{row['model']}.{k}"


def test_selective_evaluation_exact_numerators_and_denominators():
    files = [
        OUT_04 / "source_calibrated_selective_eval.csv",
        OUT_04 / "retrospective_matched_coverage_holdout.csv",
        OUT_04 / "retrospective_matched_coverage_oof.csv",
    ]
    for path in files:
        df = pd.read_csv(path)
        assert len(df) == 42  # 6 models x 7 coverages
        for _, r in df.iterrows():
            assert r["n_accepted"] == r["accepted_errors_fn"] + r["accepted_correct_tn"]
            assert r["n_rejected"] == r["rejected_errors_tp"] + r["rejected_correct_fp"]
            assert r["n_total"] == r["n_accepted"] + r["n_rejected"]
            assert r["n_errors_total"] == r["accepted_errors_fn"] + r["rejected_errors_tp"]
            assert r["n_correct_total"] == r["accepted_correct_tn"] + r["rejected_correct_fp"]
            assert r["actual_coverage"] == pytest.approx(r["n_accepted"] / r["n_total"], abs=1e-12)
            assert r["selective_risk"] == pytest.approx(r["accepted_errors_fn"] / r["n_accepted"], abs=1e-12)
            assert r["missed_error_rate"] == pytest.approx(r["accepted_errors_fn"] / r["n_errors_total"], abs=1e-12)
            assert r["silent_failure_rate"] == pytest.approx(r["accepted_errors_fn"] / r["n_total"], abs=1e-12)

    # Confirm retrospective matched coverage genuinely matches k across models
    for path in (
        OUT_04 / "retrospective_matched_coverage_holdout.csv",
        OUT_04 / "retrospective_matched_coverage_oof.csv",
    ):
        df = pd.read_csv(path)
        for cov, grp in df.groupby("target_coverage"):
            assert grp["actual_coverage"].nunique() == 1, f"Matched coverage mismatch at {cov} in {path.name}"


def test_cross_domain_uses_zero_target_domain_information():
    bundle = load_and_audit_dev1000(PROJECT_ROOT)
    X_gb = bundle["X_groups"]["greybox"].copy()
    y = bundle["y"].copy()
    domains = bundle["domains"].copy()

    arc_idx = np.where(domains == "ARC-Challenge")[0]
    probe_idx = arc_idx[:50]
    corrupt_idx = arc_idx[50:]

    # Corrupt features and labels on ARC rows [50:500], leaving CSQA and first 50 ARC rows untouched
    rng = np.random.default_rng(123)
    X_corrupt = X_gb.astype(np.float64).copy()
    X_corrupt.iloc[corrupt_idx] = rng.normal(loc=500.0, scale=100.0, size=(len(corrupt_idx), X_gb.shape[1]))
    y_corrupt = y.copy()
    y_corrupt[corrupt_idx] = 1 - y_corrupt[corrupt_idx]

    specs = {
        "DiscreteNBC": (lambda p: DiscreteNaiveBayes(**p), [{"n_bins": b, "uniform_prior": True} for b in (3, 4)]),
        "TAN_BBN": (lambda p: TANBayesianNetwork(**p), [{"n_bins": b, "uniform_prior": True} for b in (3, 4)]),
        "RBF_SVM": (lambda p: build_rbf_svm(**p), [{"C": c, "gamma": "scale"} for c in (0.1, 1.0)]),
    }

    m_orig, p_orig = evaluate_cross_domain(specs, X_gb, y, domains, seed=42, return_predictions=True)
    m_corr, p_corr = evaluate_cross_domain(specs, X_corrupt, y_corrupt, domains, seed=42, return_predictions=True)

    # Source=CommonsenseQA -> Target=ARC-Challenge must pick identical best_params and emit bitwise-identical predictions on untouched probe_idx
    m_orig_ca = m_orig[m_orig["direction"] == "CommonsenseQA->ARC-Challenge"].set_index("model")
    m_corr_ca = m_corr[m_corr["direction"] == "CommonsenseQA->ARC-Challenge"].set_index("model")
    for model in specs:
        assert m_orig_ca.loc[model, "best_params"] == m_corr_ca.loc[model, "best_params"]
        sub_o = p_orig[(p_orig["direction"] == "CommonsenseQA->ARC-Challenge") & (p_orig["model"] == model) & (p_orig["sample_index"].isin(probe_idx))]
        sub_c = p_corr[(p_corr["direction"] == "CommonsenseQA->ARC-Challenge") & (p_corr["model"] == model) & (p_corr["sample_index"].isin(probe_idx))]
        assert np.array_equal(sub_o["y_pred"].to_numpy(), sub_c["y_pred"].to_numpy())
        assert np.allclose(sub_o["y_score"].to_numpy(), sub_c["y_score"].to_numpy(), atol=0.0, rtol=0.0)


def test_nb04_zero_hyperparam_leakage_and_manifest_integrity():
    nb04 = json.loads((PROJECT_ROOT / "notebooks" / "uncertainty_pr" / "04_model_evaluation_and_comparison.ipynb").read_text(encoding="utf-8"))
    code_src = "\n".join("".join(c.get("source", [])) for c in nb04["cells"] if c["cell_type"] == "code")
    assert "modal_param" not in code_src
    assert 'fold_params' not in code_src
    assert "APRIORI_DEFAULT_PARAMS" in code_src

    manifest = json.loads((OUT_PR / "reproducibility_manifest.json").read_text(encoding="utf-8"))
    assert manifest["stage"] == "development_audit_dev1000_train_splits_only"
    assert manifest["validation_and_test_splits_status"] == "UNTOUCHED_AND_ISOLATED"
    assert manifest["llm_inference_executed_here"] is False
    assert manifest["llm_source_experiment"]["model_revision_sha"] == "cdbee75f17c01a7cc42f958dc650907174af0554"

    h_clean = hashlib.sha256((OUT_PR / "01_data" / "uncertainty_features_clean.parquet").read_bytes()).hexdigest()
    assert manifest["input_hashes_sha256"]["uncertainty_features_clean_parquet"] == h_clean

    # Audit diagnostic artifacts exist and are valid
    for fp in (
        OUT_03 / "tan_cpt_sparsity.csv",
        OUT_03 / "difficult_subgroups_audit.csv",
        OUT_04 / "paired_bootstrap_vs_margin.csv",
        OUT_04 / "paired_bootstrap_vs_margin.png",
    ):
        assert fp.is_file() and fp.stat().st_size > 0, f"Missing audit artifact: {fp}"

    # Verify original course notebooks 01..05 are unmodified in git
    res = subprocess.run(["git", "diff", "--name-only"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    changed = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    for orig in (
        "notebooks/01_prepare_numeric_features.ipynb",
        "notebooks/02_statistics_and_distributions.ipynb",
        "notebooks/03_three_normalizations.ipynb",
        "notebooks/04_pearson_bbn_classification_corrected.ipynb",
        "notebooks/04_pearson_bbn_classification_rewritten.ipynb",
        "notebooks/05_svm_classification.ipynb",
    ):
        assert orig not in changed, f"Original notebook modified unexpectedly: {orig}"
