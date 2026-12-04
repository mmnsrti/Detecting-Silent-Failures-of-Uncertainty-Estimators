"""
Lecture 7 evaluation suite, nested CV hyperparameter selection, cross-domain evaluation,
and training-calibrated risk-coverage / silent-failure analysis.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, StratifiedShuffleSplit


def get_continuous_score(estimator: Any, X: Any) -> np.ndarray:
    """Extract continuous positive-class (error=1) decision score for ROC/AUROC."""
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X), dtype=np.float64)
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X), dtype=np.float64)[:, 1]
    return np.asarray(estimator.predict(X), dtype=np.float64)


def compute_binary_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Sequence[float],
) -> Dict[str, Any]:
    """Compute all Lecture 7 and class-imbalance metrics for y in {0=correct, 1=incorrect}."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)

    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    total = max(1, tn + fp + fn + tp)

    acc = float((tp + tn) / total)
    err = float(1.0 - acc)
    prec = float(precision_score(y_t, y_p, zero_division=0))
    sens = float(recall_score(y_t, y_p, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    bal_acc = float(0.5 * (sens + spec))
    f1 = float(f1_score(y_t, y_p, zero_division=0))

    has_both = len(np.unique(y_t)) == 2
    auroc = float(roc_auc_score(y_t, y_s)) if has_both else float("nan")
    ap = float(average_precision_score(y_t, y_s)) if (y_t.sum() > 0) else float("nan")

    return {
        "n": int(len(y_t)),
        "pos_count": int(y_t.sum()),
        "neg_count": int((y_t == 0).sum()),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": acc,
        "error_rate": err,
        "precision": prec,
        "sensitivity_recall": sens,
        "specificity": spec,
        "fpr": fpr,
        "balanced_accuracy": bal_acc,
        "f1": f1,
        "auroc": auroc,
        "average_precision": ap,
    }


def fit_nested_estimator(
    builder_fn: Callable[[Dict[str, Any]], Any],
    param_grid: Sequence[Dict[str, Any]],
    X_train: Any,
    y_train: np.ndarray,
    inner_splits: int = 3,
    seed: int = 42,
) -> Tuple[Any, Dict[str, Any], np.ndarray]:
    """
    Tune hyperparameters via inner StratifiedKFold maximizing AUROC (tie-break: balanced_accuracy),
    returning `(refit_estimator, best_params, oof_train_scores)`.
    """
    if len(param_grid) <= 1:
        params = dict(param_grid[0]) if param_grid else {}
        # Produce OOF scores on training data for leak-free threshold calibration
        skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
        oof_scores = np.zeros(len(y_train), dtype=np.float64)
        for tr_i, va_i in skf.split(X_train, y_train):
            est = builder_fn(params)
            X_tr_i = X_train.iloc[tr_i] if isinstance(X_train, pd.DataFrame) else X_train[tr_i]
            X_va_i = X_train.iloc[va_i] if isinstance(X_train, pd.DataFrame) else X_train[va_i]
            est.fit(X_tr_i, y_train[tr_i])
            oof_scores[va_i] = get_continuous_score(est, X_va_i)
        full_est = builder_fn(params).fit(X_train, y_train)
        return full_est, params, oof_scores

    skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    best_tuple = (-1.0, -1.0)
    best_params = dict(param_grid[0])
    best_oof = np.zeros(len(y_train), dtype=np.float64)

    for cand in param_grid:
        oof_scores = np.zeros(len(y_train), dtype=np.float64)
        oof_preds = np.zeros(len(y_train), dtype=np.int64)
        for tr_i, va_i in skf.split(X_train, y_train):
            est = builder_fn(cand)
            X_tr_i = X_train.iloc[tr_i] if isinstance(X_train, pd.DataFrame) else X_train[tr_i]
            X_va_i = X_train.iloc[va_i] if isinstance(X_train, pd.DataFrame) else X_train[va_i]
            est.fit(X_tr_i, y_train[tr_i])
            oof_scores[va_i] = get_continuous_score(est, X_va_i)
            oof_preds[va_i] = est.predict(X_va_i)
        auc = float(roc_auc_score(y_train, oof_scores)) if len(np.unique(y_train)) == 2 else 0.5
        bacc = float(balanced_accuracy_score(y_train, oof_preds))
        score_key = (auc, bacc)
        if score_key > best_tuple:
            best_tuple = score_key
            best_params = dict(cand)
            best_oof = oof_scores

    full_est = builder_fn(best_params).fit(X_train, y_train)
    return full_est, best_params, best_oof


def _slice_X(X: Any, idx: np.ndarray) -> Any:
    return X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]


def evaluate_holdout(
    model_specs: Dict[str, Tuple[Callable[[Dict[str, Any]], Any], List[Dict[str, Any]]]],
    X: Any,
    y: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
) -> Dict[str, Any]:
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(sss.split(X, y))
    X_tr, X_te = _slice_X(X, tr_idx), _slice_X(X, te_idx)
    y_tr, y_te = y[tr_idx], y[te_idx]

    results = {}
    curves = {}
    for name, (builder, grid) in model_specs.items():
        est, best_p, tr_oof = fit_nested_estimator(builder, grid, X_tr, y_tr, inner_splits=3, seed=seed)
        y_pred = est.predict(X_te)
        y_score = get_continuous_score(est, X_te)
        m = compute_binary_metrics(y_te, y_pred, y_score)
        m["best_params"] = best_p
        results[name] = m
        fpr_c, tpr_c, _ = roc_curve(y_te, y_score)
        curves[name] = {
            "fpr": fpr_c.tolist(),
            "tpr": tpr_c.tolist(),
            "y_te": y_te,
            "y_tr": y_tr,
            "score_te": y_score,
            "score_tr_oof": tr_oof,
            "y_pred_te": y_pred,
            "estimator": est,
        }
    return {"metrics": results, "details": curves, "train_idx": tr_idx, "test_idx": te_idx}


def evaluate_kfold_cv(
    model_specs: Dict[str, Tuple[Callable[[Dict[str, Any]], Any], List[Dict[str, Any]]]],
    X: Any,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(skf.split(X, y))

    summary: Dict[str, Dict[str, Any]] = {}
    oof_store: Dict[str, Dict[str, np.ndarray]] = {}
    chosen_params: Dict[str, List[Dict[str, Any]]] = {}

    for name, (builder, grid) in model_specs.items():
        fold_metrics = []
        oof_pred = np.zeros(len(y), dtype=np.int64)
        oof_score = np.zeros(len(y), dtype=np.float64)
        fold_params = []

        for f_idx, (tr_idx, te_idx) in enumerate(splits):
            X_tr, X_te = _slice_X(X, tr_idx), _slice_X(X, te_idx)
            y_tr, y_te = y[tr_idx], y[te_idx]
            est, best_p, _ = fit_nested_estimator(builder, grid, X_tr, y_tr, inner_splits=3, seed=seed + f_idx)
            pred = est.predict(X_te)
            score = get_continuous_score(est, X_te)
            oof_pred[te_idx] = pred
            oof_score[te_idx] = score
            fold_params.append(best_p)
            fold_metrics.append(compute_binary_metrics(y_te, pred, score))

        agg: Dict[str, Any] = {}
        for metric_key in (
            "accuracy",
            "error_rate",
            "precision",
            "sensitivity_recall",
            "specificity",
            "fpr",
            "balanced_accuracy",
            "f1",
            "auroc",
            "average_precision",
        ):
            vals = np.array([fm[metric_key] for fm in fold_metrics], dtype=np.float64)
            mean_v = float(np.nanmean(vals))
            std_v = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
            t_crit = float(stats.t.ppf(0.975, df=max(1, len(vals) - 1)))
            half = t_crit * std_v / math.sqrt(max(1, len(vals)))
            agg[f"{metric_key}_mean"] = mean_v
            agg[f"{metric_key}_std"] = std_v
            agg[f"{metric_key}_ci95_lo"] = mean_v - half
            agg[f"{metric_key}_ci95_hi"] = mean_v + half

        # Also pooled OOF metrics
        pooled = compute_binary_metrics(y, oof_pred, oof_score)
        agg["pooled_auroc"] = pooled["auroc"]
        agg["pooled_ap"] = pooled["average_precision"]
        agg["pooled_balanced_accuracy"] = pooled["balanced_accuracy"]
        agg["pooled_f1"] = pooled["f1"]

        summary[name] = agg
        oof_store[name] = {"oof_pred": oof_pred, "oof_score": oof_score}
        chosen_params[name] = fold_params

    return {"summary": summary, "oof": oof_store, "fold_params": chosen_params}


def evaluate_random_subsampling(
    fixed_builders: Dict[str, Callable[[], Any]],
    X: Any,
    y: np.ndarray,
    n_repeats: int = 20,
    test_size: float = 0.2,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    sss = StratifiedShuffleSplit(n_splits=n_repeats, test_size=test_size, random_state=seed)
    splits = list(sss.split(X, y))
    out: Dict[str, Dict[str, float]] = {}

    for name, builder in fixed_builders.items():
        rows = []
        for tr_idx, te_idx in splits:
            est = builder().fit(_slice_X(X, tr_idx), y[tr_idx])
            X_te = _slice_X(X, te_idx)
            rows.append(compute_binary_metrics(y[te_idx], est.predict(X_te), get_continuous_score(est, X_te)))
        agg: Dict[str, float] = {}
        for k in ("accuracy", "balanced_accuracy", "f1", "auroc", "average_precision", "sensitivity_recall", "specificity"):
            vals = np.array([r[k] for r in rows], dtype=np.float64)
            agg[f"{k}_mean"] = float(np.nanmean(vals))
            agg[f"{k}_std"] = float(np.nanstd(vals, ddof=1))
        out[name] = agg
    return out


def evaluate_loo_fixed(
    fixed_builders: Dict[str, Callable[[], Any]],
    X: Any,
    y: np.ndarray,
    return_predictions: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Exact Leave-One-Out CV on n=1000 using strictly a priori default hyperparameters
    (zero held-out hyperparameter selection leakage).
    """
    loo = LeaveOneOut()
    splits = list(loo.split(X))
    out: Dict[str, Dict[str, Any]] = {}
    pred_store: Dict[str, Dict[str, np.ndarray]] = {}
    for name, builder in fixed_builders.items():
        preds = np.zeros(len(y), dtype=np.int64)
        scores = np.zeros(len(y), dtype=np.float64)
        for tr_idx, te_idx in splits:
            est = builder().fit(_slice_X(X, tr_idx), y[tr_idx])
            X_te = _slice_X(X, te_idx)
            preds[te_idx[0]] = int(est.predict(X_te)[0])
            scores[te_idx[0]] = float(get_continuous_score(est, X_te)[0])
        m = compute_binary_metrics(y, preds, scores)
        m["note"] = "A priori default hyperparameters (zero held-out hyperparameter selection leakage)."
        out[name] = m
        pred_store[name] = {"pred": preds, "score": scores}
    if return_predictions:
        return {"metrics": out, "predictions": pred_store}
    return out


def evaluate_bootstrap(
    fixed_builders: Dict[str, Callable[[], Any]],
    X: Any,
    y: np.ndarray,
    n_bootstraps: int = 100,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Out-of-bag (.632 style test on OOB) bootstrap resamples for 95% confidence intervals."""
    rng = np.random.default_rng(seed)
    n = len(y)
    boot_indices = []
    for _ in range(n_bootstraps):
        tr = rng.integers(0, n, size=n)
        oob_mask = np.ones(n, dtype=bool)
        oob_mask[tr] = False
        te = np.where(oob_mask)[0]
        if len(te) > 0 and len(np.unique(y[te])) == 2 and len(np.unique(y[tr])) == 2:
            boot_indices.append((tr, te))

    out: Dict[str, Dict[str, float]] = {}
    for name, builder in fixed_builders.items():
        rows = []
        for tr, te in boot_indices:
            est = builder().fit(_slice_X(X, tr), y[tr])
            X_te = _slice_X(X, te)
            rows.append(compute_binary_metrics(y[te], est.predict(X_te), get_continuous_score(est, X_te)))
        agg: Dict[str, float] = {"n_valid_bootstraps": float(len(rows))}
        for k in ("accuracy", "balanced_accuracy", "f1", "auroc", "average_precision"):
            vals = np.array([r[k] for r in rows], dtype=np.float64)
            agg[f"{k}_mean"] = float(np.nanmean(vals))
            agg[f"{k}_ci95_lo"] = float(np.nanpercentile(vals, 2.5))
            agg[f"{k}_ci95_hi"] = float(np.nanpercentile(vals, 97.5))
        out[name] = agg
    return out


def compute_learning_curve(
    fixed_builders: Dict[str, Callable[[], Any]],
    X: Any,
    y: np.ndarray,
    train_fracs: Sequence[float] = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0),
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(skf.split(X, y))
    rng = np.random.default_rng(seed)
    rows = []

    for frac in train_fracs:
        for name, builder in fixed_builders.items():
            tr_aucs, val_aucs, tr_baccs, val_baccs = [], [], [], []
            n_tr_used = 0
            for tr_idx, te_idx in splits:
                if frac < 1.0:
                    sub_n = max(20, int(round(len(tr_idx) * frac)))
                    # Stratified subsample inside training fold
                    sss = StratifiedShuffleSplit(n_splits=1, train_size=sub_n, random_state=int(rng.integers(0, 100000)))
                    sub_pos, _ = next(sss.split(_slice_X(X, tr_idx), y[tr_idx]))
                    use_tr = tr_idx[sub_pos]
                else:
                    use_tr = tr_idx
                n_tr_used = len(use_tr)
                X_tr, y_tr = _slice_X(X, use_tr), y[use_tr]
                X_te, y_te = _slice_X(X, te_idx), y[te_idx]
                est = builder().fit(X_tr, y_tr)
                m_tr = compute_binary_metrics(y_tr, est.predict(X_tr), get_continuous_score(est, X_tr))
                m_va = compute_binary_metrics(y_te, est.predict(X_te), get_continuous_score(est, X_te))
                tr_aucs.append(m_tr["auroc"])
                val_aucs.append(m_va["auroc"])
                tr_baccs.append(m_tr["balanced_accuracy"])
                val_baccs.append(m_va["balanced_accuracy"])

            rows.append(
                {
                    "model": name,
                    "train_fraction": float(frac),
                    "train_samples": int(n_tr_used),
                    "train_auroc_mean": float(np.nanmean(tr_aucs)),
                    "val_auroc_mean": float(np.nanmean(val_aucs)),
                    "val_auroc_std": float(np.nanstd(val_aucs, ddof=1)),
                    "train_bacc_mean": float(np.nanmean(tr_baccs)),
                    "val_bacc_mean": float(np.nanmean(val_baccs)),
                    "val_bacc_std": float(np.nanstd(val_baccs, ddof=1)),
                }
            )
    return pd.DataFrame(rows)


def evaluate_cross_domain(
    model_specs: Dict[str, Tuple[Callable[[Dict[str, Any]], Any], List[Dict[str, Any]]]],
    X: Any,
    y: np.ndarray,
    domains: np.ndarray,
    seed: int = 42,
    return_predictions: bool = False,
) -> Any:
    """Evaluate CSQA -> ARC and ARC -> CSQA with zero target-domain fitting, tuning, or calibration."""
    rows = []
    pred_rows = []
    directions = [
        ("CommonsenseQA->ARC-Challenge", "CommonsenseQA", "ARC-Challenge"),
        ("ARC-Challenge->CommonsenseQA", "ARC-Challenge", "CommonsenseQA"),
    ]
    for label, src, tgt in directions:
        src_idx = np.where(domains == src)[0]
        tgt_idx = np.where(domains == tgt)[0]
        X_src, y_src = _slice_X(X, src_idx), y[src_idx]
        X_tgt, y_tgt = _slice_X(X, tgt_idx), y[tgt_idx]

        for name, (builder, grid) in model_specs.items():
            est, best_p, _ = fit_nested_estimator(builder, grid, X_src, y_src, inner_splits=3, seed=seed)
            y_pred_tgt = est.predict(X_tgt)
            y_score_tgt = get_continuous_score(est, X_tgt)
            m = compute_binary_metrics(y_tgt, y_pred_tgt, y_score_tgt)
            m["direction"] = label
            m["source_domain"] = src
            m["target_domain"] = tgt
            m["model"] = name
            m["best_params"] = str(best_p)
            rows.append(m)
            if return_predictions:
                for pos, orig_idx in enumerate(tgt_idx):
                    pred_rows.append(
                        {
                            "direction": label,
                            "source_domain": src,
                            "target_domain": tgt,
                            "sample_index": int(orig_idx),
                            "model": name,
                            "y_true": int(y_tgt[pos]),
                            "y_pred": int(y_pred_tgt[pos]),
                            "y_score": float(y_score_tgt[pos]),
                        }
                    )
    df_metrics = pd.DataFrame(rows)
    if return_predictions:
        return df_metrics, pd.DataFrame(pred_rows)
    return df_metrics


def _compute_tie_averaged_aurc(y_te: np.ndarray, s_te: np.ndarray) -> float:
    """Compute AURC where tied scores share expected error rate uniformly across the tie block."""
    n = len(y_te)
    if n == 0:
        return 0.0
    order = np.argsort(s_te, kind="mergesort")
    s_sorted = s_te[order]
    y_sorted = y_te[order].astype(np.float64)

    # Average y within contiguous tied score blocks so ordering within ties is neutral
    y_tie_adj = y_sorted.copy()
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            y_tie_adj[i:j] = float(np.mean(y_sorted[i:j]))
        i = j

    cum_err = np.cumsum(y_tie_adj)
    ks = np.arange(1, n + 1, dtype=np.float64)
    cov_curve = ks / n
    risk_curve = cum_err / ks
    return float(np.trapezoid(risk_curve, cov_curve)) if hasattr(np, "trapezoid") else float(np.trapz(risk_curve, cov_curve))


def evaluate_source_calibrated_selective(
    y_train: np.ndarray,
    risk_score_train: np.ndarray,
    y_test: np.ndarray,
    risk_score_test: np.ndarray,
    coverages: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
) -> Tuple[pd.DataFrame, float]:
    """
    Calibrate acceptance risk-score cutoffs strictly on training scores (lower score = accepted),
    then evaluate on held-out test scores with actual observed coverage and exact numerators/denominators:
    - actual_coverage = n_accepted / n_total = (TN + FN) / N
    - selective_risk = FN / n_accepted = FN / (TN + FN)
    - missed_error_rate = FN / n_errors_total = FN / (TP + FN)
    - silent_failure_rate = FN / n_total = FN / N
    """
    y_te = np.asarray(y_test, dtype=np.int64)
    s_te = np.asarray(risk_score_test, dtype=np.float64)
    s_tr = np.asarray(risk_score_train, dtype=np.float64)

    n_te = len(y_te)
    total_err = int((y_te == 1).sum())
    total_corr = int((y_te == 0).sum())
    rows = []

    for cov in coverages:
        tau = float("inf") if cov >= 1.0 else float(np.quantile(s_tr, cov))
        accepted = s_te <= tau
        rejected = ~accepted

        n_acc = int(accepted.sum())
        n_rej = int(rejected.sum())
        fn = int(((y_te == 1) & accepted).sum())
        tn = int(((y_te == 0) & accepted).sum())
        tp = int(((y_te == 1) & rejected).sum())
        fp = int(((y_te == 0) & rejected).sum())

        rows.append(
            {
                "target_coverage": float(cov),
                "train_calibrated_risk_threshold": tau,
                "n_total": n_te,
                "n_errors_total": total_err,
                "n_correct_total": total_corr,
                "n_accepted": n_acc,
                "n_rejected": n_rej,
                "accepted_count": n_acc,
                "accepted_errors_fn": fn,
                "accepted_correct_tn": tn,
                "rejected_errors_tp": tp,
                "rejected_correct_fp": fp,
                "actual_coverage": float(n_acc / max(1, n_te)),
                "selective_risk": float(fn / n_acc) if n_acc > 0 else 0.0,
                "missed_error_rate": float(fn / total_err) if total_err > 0 else 0.0,
                "silent_failure_rate": float(fn / max(1, n_te)),
                "coverage_frac": f"{n_acc}/{n_te}",
                "selective_risk_frac": f"{fn}/{n_acc}" if n_acc > 0 else "0/0",
                "missed_error_frac": f"{fn}/{total_err}" if total_err > 0 else "0/0",
                "silent_failure_frac": f"{fn}/{n_te}",
            }
        )

    aurc = _compute_tie_averaged_aurc(y_te, s_te)
    return pd.DataFrame(rows), aurc


def evaluate_retrospective_matched_coverage(
    y_test: np.ndarray,
    risk_score_test: np.ndarray,
    coverages: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
) -> Tuple[pd.DataFrame, float]:
    """
    Retrospective matched-coverage comparison at exact top-k accepted count k = round(cov * N).
    Reports exact deterministic mergesort integer numerators/denominators alongside tie-averaged
    expectations whenever boundary ties occur (e.g., saturated verbal confidence scores).
    """
    y_te = np.asarray(y_test, dtype=np.int64)
    s_te = np.asarray(risk_score_test, dtype=np.float64)
    n_te = len(y_te)
    total_err = int((y_te == 1).sum())
    total_corr = int((y_te == 0).sum())

    order = np.argsort(s_te, kind="mergesort")
    s_sorted = s_te[order]
    rows = []

    for cov in coverages:
        k = max(1, min(n_te, int(round(cov * n_te))))
        acc_idx = order[:k]
        accepted = np.zeros(n_te, dtype=bool)
        accepted[acc_idx] = True
        rejected = ~accepted

        n_acc = int(accepted.sum())
        n_rej = int(rejected.sum())
        fn = int(((y_te == 1) & accepted).sum())
        tn = int(((y_te == 0) & accepted).sum())
        tp = int(((y_te == 1) & rejected).sum())
        fp = int(((y_te == 0) & rejected).sum())

        cutoff = float(s_sorted[k - 1])
        strict_mask = s_te < cutoff
        tie_mask = s_te == cutoff
        strictly_below = int(strict_mask.sum())
        tie_count = int(tie_mask.sum())
        tie_slots = k - strictly_below
        strict_fn = int(((y_te == 1) & strict_mask).sum())
        tie_err_rate = float(np.mean(y_te[tie_mask])) if tie_count > 0 else 0.0
        fn_expected = float(strict_fn + tie_slots * tie_err_rate)

        rows.append(
            {
                "target_coverage": float(cov),
                "matched_k": k,
                "cutoff_score": cutoff,
                "tie_count_at_boundary": tie_count,
                "strictly_below_count": strictly_below,
                "tie_slots_taken": int(tie_slots),
                "n_total": n_te,
                "n_errors_total": total_err,
                "n_correct_total": total_corr,
                "n_accepted": n_acc,
                "n_rejected": n_rej,
                "accepted_errors_fn": fn,
                "accepted_correct_tn": tn,
                "rejected_errors_tp": tp,
                "rejected_correct_fp": fp,
                "actual_coverage": float(n_acc / max(1, n_te)),
                "selective_risk": float(fn / n_acc) if n_acc > 0 else 0.0,
                "missed_error_rate": float(fn / total_err) if total_err > 0 else 0.0,
                "silent_failure_rate": float(fn / max(1, n_te)),
                "accepted_errors_fn_expected": fn_expected,
                "selective_risk_tie_avg": float(fn_expected / n_acc) if n_acc > 0 else 0.0,
                "missed_error_rate_tie_avg": float(fn_expected / total_err) if total_err > 0 else 0.0,
                "silent_failure_rate_tie_avg": float(fn_expected / max(1, n_te)),
                "coverage_frac": f"{n_acc}/{n_te}",
                "selective_risk_frac": f"{fn}/{n_acc}" if n_acc > 0 else "0/0",
                "missed_error_frac": f"{fn}/{total_err}" if total_err > 0 else "0/0",
                "silent_failure_frac": f"{fn}/{n_te}",
            }
        )

    aurc = _compute_tie_averaged_aurc(y_te, s_te)
    return pd.DataFrame(rows), aurc


def evaluate_risk_coverage(
    y_train: np.ndarray,
    risk_score_train: np.ndarray,
    y_test: np.ndarray,
    risk_score_test: np.ndarray,
    coverages: Sequence[float] = (0.5, 0.7, 0.8, 0.9, 0.95, 1.0),
) -> Tuple[pd.DataFrame, float]:
    """Backward-compatible wrapper delegating to `evaluate_source_calibrated_selective`."""
    return evaluate_source_calibrated_selective(
        y_train, risk_score_train, y_test, risk_score_test, coverages=coverages
    )


def _selective_risk_at_coverage_tie_avg(y_true: np.ndarray, score: np.ndarray, coverage: float = 0.80) -> float:
    n = len(y_true)
    k = max(1, min(n, int(round(coverage * n))))
    order = np.argsort(score, kind="mergesort")
    cutoff = float(score[order[k - 1]])
    strict_mask = score < cutoff
    tie_mask = score == cutoff
    strict_fn = float(((y_true == 1) & strict_mask).sum())
    tie_slots = k - int(strict_mask.sum())
    tie_err_rate = float(np.mean(y_true[tie_mask])) if np.any(tie_mask) else 0.0
    return float((strict_fn + tie_slots * tie_err_rate) / k)


def paired_bootstrap_comparison(
    y_true: Sequence[int],
    score_model: Sequence[float],
    score_baseline: Sequence[float],
    n_bootstraps: int = 2000,
    seed: int = 42,
    coverage_target: float = 0.80,
) -> Dict[str, Any]:
    """
    Paired bootstrap test on identical held-out predictions comparing `score_model` vs `score_baseline`.
    Computes observed differences, 95% percentile CIs, and two-sided bootstrap p-values for:
    - delta_auroc (model - baseline; > 0 favors model)
    - delta_ap (model - baseline; > 0 favors model)
    - delta_aurc (model - baseline; < 0 favors model)
    - delta_selective_risk_at_cov (model - baseline; < 0 favors model)
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    s_m = np.asarray(score_model, dtype=np.float64)
    s_b = np.asarray(score_baseline, dtype=np.float64)
    n = len(y_t)

    obs = {
        "model_auroc": float(roc_auc_score(y_t, s_m)),
        "baseline_auroc": float(roc_auc_score(y_t, s_b)),
        "delta_auroc": float(roc_auc_score(y_t, s_m) - roc_auc_score(y_t, s_b)),
        "model_ap": float(average_precision_score(y_t, s_m)),
        "baseline_ap": float(average_precision_score(y_t, s_b)),
        "delta_ap": float(average_precision_score(y_t, s_m) - average_precision_score(y_t, s_b)),
        "model_aurc": _compute_tie_averaged_aurc(y_t, s_m),
        "baseline_aurc": _compute_tie_averaged_aurc(y_t, s_b),
        "delta_aurc": float(_compute_tie_averaged_aurc(y_t, s_m) - _compute_tie_averaged_aurc(y_t, s_b)),
        "model_sr80": _selective_risk_at_coverage_tie_avg(y_t, s_m, coverage_target),
        "baseline_sr80": _selective_risk_at_coverage_tie_avg(y_t, s_b, coverage_target),
        "delta_sr80": float(
            _selective_risk_at_coverage_tie_avg(y_t, s_m, coverage_target)
            - _selective_risk_at_coverage_tie_avg(y_t, s_b, coverage_target)
        ),
    }

    rng = np.random.default_rng(seed)
    d_auc, d_ap, d_aurc, d_sr80 = [], [], [], []
    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        yb = y_t[idx]
        if len(np.unique(yb)) < 2:
            continue
        smb = s_m[idx]
        sbb = s_b[idx]
        d_auc.append(float(roc_auc_score(yb, smb) - roc_auc_score(yb, sbb)))
        d_ap.append(float(average_precision_score(yb, smb) - average_precision_score(yb, sbb)))
        d_aurc.append(float(_compute_tie_averaged_aurc(yb, smb) - _compute_tie_averaged_aurc(yb, sbb)))
        d_sr80.append(
            float(
                _selective_risk_at_coverage_tie_avg(yb, smb, coverage_target)
                - _selective_risk_at_coverage_tie_avg(yb, sbb, coverage_target)
            )
        )

    out: Dict[str, Any] = {
        "n_samples": int(n),
        "n_pos": int(y_t.sum()),
        "n_bootstraps_requested": int(n_bootstraps),
        "n_bootstraps_valid": int(len(d_auc)),
    }
    out.update(obs)

    for key, arr_list in (
        ("delta_auroc", d_auc),
        ("delta_ap", d_ap),
        ("delta_aurc", d_aurc),
        ("delta_sr80", d_sr80),
    ):
        arr = np.asarray(arr_list, dtype=np.float64)
        out[f"{key}_ci95_lo"] = float(np.percentile(arr, 2.5))
        out[f"{key}_ci95_hi"] = float(np.percentile(arr, 97.5))
        p_le = float(np.mean(arr <= 0.0))
        p_ge = float(np.mean(arr >= 0.0))
        out[f"{key}_p_two_sided"] = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return out


def audit_tan_sparsity(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    feature_set_name: str,
    n_bins_list: Sequence[int] = (3, 4),
    alpha: float = 1.0,
    uniform_prior: bool = True,
) -> pd.DataFrame:
    """Measure pre-smoothing zero-count CPT cells for `TANBayesianNetwork` across `n_bins`."""
    from pr_uncertainty.models import TANBayesianNetwork

    y_arr = np.asarray(y_train, dtype=np.int64)
    rows = []
    for nb in n_bins_list:
        tan = TANBayesianNetwork(n_bins=int(nb), alpha=alpha, uniform_prior=uniform_prior).fit(X_train, y_arr)
        X_d = tan.discretizer_.transform(tan.dropper_.transform(X_train))
        cards = tan.discretizer_.cardinalities_

        total_all = zero_all = total_y1 = zero_y1 = 0
        y1_counts = []
        for j in range(X_d.shape[1]):
            pa = tan.parents_.get(j)
            cj = cards[j]
            if pa is None:
                for c in (0, 1):
                    cnt = np.bincount(X_d[y_arr == c, j], minlength=cj)
                    total_all += int(cnt.size)
                    zero_all += int((cnt == 0).sum())
                    if c == 1:
                        total_y1 += int(cnt.size)
                        zero_y1 += int((cnt == 0).sum())
                        y1_counts.extend(cnt.tolist())
            else:
                cp = cards[pa]
                for c in (0, 1):
                    mask_y = y_arr == c
                    for pv in range(cp):
                        cnt = np.bincount(X_d[mask_y & (X_d[:, pa] == pv), j], minlength=cj)
                        total_all += int(cnt.size)
                        zero_all += int((cnt == 0).sum())
                        if c == 1:
                            total_y1 += int(cnt.size)
                            zero_y1 += int((cnt == 0).sum())
                            y1_counts.extend(cnt.tolist())

        rows.append(
            {
                "feature_set": feature_set_name,
                "n_bins": int(nb),
                "n_train": int(len(y_arr)),
                "n_train_y1": int((y_arr == 1).sum()),
                "n_active_features": int(X_d.shape[1]),
                "root_feature": tan.active_feature_names_[tan.root_idx_],
                "total_cpt_cells": int(total_all),
                "zero_cells_all": int(zero_all),
                "zero_frac_all": float(zero_all / max(1, total_all)),
                "total_cells_y1": int(total_y1),
                "zero_cells_y1": int(zero_y1),
                "zero_frac_y1": float(zero_y1 / max(1, total_y1)),
                "median_cell_count_y1": float(np.median(y1_counts)) if y1_counts else 0.0,
                "max_cell_count_y1": int(np.max(y1_counts)) if y1_counts else 0,
            }
        )
    return pd.DataFrame(rows)


def audit_difficult_subgroups(
    oof_df: pd.DataFrame,
    gb_df: pd.DataFrame,
    y: np.ndarray,
    model_prefixes: Sequence[str],
) -> pd.DataFrame:
    """
    Evaluate classifier sensitivity on difficult edge subgroups (`gb_option_mass_in_vocab < 0.10`
    and `gb_matches_ref == 0`) alongside full-sample and sensitivity AUROC checks.
    """
    y_arr = np.asarray(y, dtype=np.int64)
    low_mass = gb_df["gb_option_mass_in_vocab"].to_numpy(dtype=np.float64) < 0.10
    disagree = gb_df["gb_matches_ref"].to_numpy(dtype=np.int64) == 0

    rows = []
    for prefix in model_prefixes:
        score = oof_df[f"{prefix}__score"].to_numpy(dtype=np.float64)
        pred = oof_df[f"{prefix}__pred"].to_numpy(dtype=np.int64)

        full_auc = float(roc_auc_score(y_arr, score))
        excl_low_auc = float(roc_auc_score(y_arr[~low_mass], score[~low_mass]))
        excl_dis_auc = float(roc_auc_score(y_arr[~disagree], score[~disagree]))

        for sg_name, mask in (
            ("low_option_mass_lt_0.10", low_mass),
            ("ref_argmax_disagreement", disagree),
        ):
            n_sub = int(mask.sum())
            y_sub = y_arr[mask]
            p_sub = pred[mask]
            s_sub = score[mask]
            n_err = int((y_sub == 1).sum())
            tp_sub = int(((y_sub == 1) & (p_sub == 1)).sum())
            rows.append(
                {
                    "model_id": prefix,
                    "subgroup": sg_name,
                    "n_subgroup": n_sub,
                    "n_errors": n_err,
                    "subgroup_error_rate": float(n_err / max(1, n_sub)),
                    "subgroup_tp": tp_sub,
                    "subgroup_recall": float(tp_sub / max(1, n_err)),
                    "subgroup_accuracy": float(np.mean(y_sub == p_sub)),
                    "subgroup_auroc": float(roc_auc_score(y_sub, s_sub)) if len(np.unique(y_sub)) == 2 else float("nan"),
                    "full_auroc_n1000": full_auc,
                    "auroc_excluding_subgroup": excl_low_auc if sg_name == "low_option_mass_lt_0.10" else excl_dis_auc,
                }
            )
    return pd.DataFrame(rows)
