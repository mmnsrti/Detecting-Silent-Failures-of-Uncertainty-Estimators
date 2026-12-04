"""
Pattern Recognition classifiers and single-estimator baselines for LLM error detection:
- MajorityClassifier
- SingleScoreEstimator (uncertainty baselines)
- QuantileDiscretizer (leak-free, handles saturated/tied distributions)
- DiscreteNaiveBayes (adapted from NB04)
- TANBayesianNetwork (Tree-Augmented Naive Bayes via CMI + MST, adapted from NB04)
- LinearSVM and RBFSVM pipelines (adapted from NB05)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pr_uncertainty.data_loader import DropZeroVarianceTransformer


class MajorityClassifier(BaseEstimator, ClassifierMixin):
    """Majority-class baseline classifier returning constant class and prior score."""

    def fit(self, X: Any, y: Sequence[int]) -> "MajorityClassifier":
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.array([0, 1], dtype=np.int64)
        self.majority_class_ = int(np.bincount(y_arr, minlength=2).argmax())
        self.pos_prior_ = float(np.mean(y_arr))
        return self

    def predict(self, X: Any) -> np.ndarray:
        n = len(X)
        return np.full(n, self.majority_class_, dtype=np.int64)

    def decision_function(self, X: Any) -> np.ndarray:
        return np.zeros(len(X), dtype=np.float64)

    def predict_proba(self, X: Any) -> np.ndarray:
        n = len(X)
        p1 = np.full(n, self.pos_prior_, dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])


class SingleScoreEstimator(BaseEstimator, ClassifierMixin):
    """
    Single scalar uncertainty estimator wrapped as a binary error classifier.
    If `negate=True`, `score = 1 - value` (confidence -> risk).
    Decision threshold is calibrated strictly on the training fold maximizing balanced accuracy.
    """

    def __init__(self, col_name: str, negate: bool = True):
        self.col_name = col_name
        self.negate = negate

    def _extract_risk(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            vals = X[self.col_name].to_numpy(dtype=np.float64)
        else:
            vals = np.asarray(X, dtype=np.float64)[:, 0]
        return (1.0 - vals) if self.negate else vals

    def fit(self, X: Any, y: Sequence[int]) -> "SingleScoreEstimator":
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.array([0, 1], dtype=np.int64)
        scores = self._extract_risk(X)

        # Calibrate Youden-optimal threshold on training fold only
        uniq = np.unique(scores)
        if len(uniq) <= 1:
            self.threshold_ = float(uniq[0] + 1e-6) if len(uniq) == 1 else 0.5
            return self
        mids = 0.5 * (uniq[:-1] + uniq[1:])
        cands = np.concatenate([[uniq[0] - 1e-9], mids, [uniq[-1] + 1e-9]])
        best_j = -1.0
        best_tau = float(cands[0])
        pos = max(1, int((y_arr == 1).sum()))
        neg = max(1, int((y_arr == 0).sum()))
        for tau in cands:
            pred = (scores >= tau).astype(np.int64)
            tpr = float(((pred == 1) & (y_arr == 1)).sum() / pos)
            fpr = float(((pred == 1) & (y_arr == 0)).sum() / neg)
            j = tpr - fpr
            if j > best_j:
                best_j = j
                best_tau = float(tau)
        self.threshold_ = best_tau
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        return self._extract_risk(X)

    def predict(self, X: Any) -> np.ndarray:
        scores = self._extract_risk(X)
        return (scores >= self.threshold_).astype(np.int64)


class QuantileDiscretizer(BaseEstimator, TransformerMixin):
    """
    Fit per-feature quantile bin edges strictly on training folds.
    Deduplicates collapsed edges when distributions are tied/saturated.
    """

    def __init__(self, n_bins: int = 4):
        self.n_bins = n_bins

    def fit(self, X: Any, y: Any = None) -> "QuantileDiscretizer":
        arr = np.asarray(X, dtype=np.float64)
        n_features = arr.shape[1]
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)
        self.edges_: List[np.ndarray] = []
        self.cardinalities_: List[int] = []
        for j in range(n_features):
            col = arr[:, j]
            q_edges = np.quantile(col, qs)
            # Internal cut points only (strictly unique)
            inner = np.unique(q_edges[1:-1])
            # Exclude min/max endpoints if equal to inner to avoid empty outer bins
            if len(inner) > 0:
                self.edges_.append(inner)
                self.cardinalities_.append(len(inner) + 1)
            else:
                self.edges_.append(np.array([], dtype=np.float64))
                self.cardinalities_.append(1)
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        out = np.zeros(arr.shape, dtype=np.int64)
        for j, inner in enumerate(self.edges_):
            if len(inner) > 0:
                out[:, j] = np.digitize(arr[:, j], inner, right=False)
        return out


class DiscreteNaiveBayes(BaseEstimator, ClassifierMixin):
    """Discrete Naive Bayes with inside-fold quantile discretization and Laplace smoothing."""

    def __init__(self, n_bins: int = 4, alpha: float = 1.0, uniform_prior: bool = False):
        self.n_bins = n_bins
        self.alpha = alpha
        self.uniform_prior = uniform_prior

    def fit(self, X: Any, y: Sequence[int]) -> "DiscreteNaiveBayes":
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.array([0, 1], dtype=np.int64)
        self.dropper_ = DropZeroVarianceTransformer().fit(X)
        X_nz = self.dropper_.transform(X)
        self.discretizer_ = QuantileDiscretizer(n_bins=self.n_bins).fit(X_nz)
        X_d = self.discretizer_.transform(X_nz)

        n = len(y_arr)
        if self.uniform_prior:
            self.log_priors_ = np.log(np.array([0.5, 0.5], dtype=np.float64))
        else:
            counts_y = np.bincount(y_arr, minlength=2).astype(np.float64)
            self.log_priors_ = np.log((counts_y + self.alpha) / (n + 2.0 * self.alpha))

        self.log_cond_probs_: List[np.ndarray] = []
        for j, card in enumerate(self.discretizer_.cardinalities_):
            probs = np.zeros((2, card), dtype=np.float64)
            for c in (0, 1):
                mask = y_arr == c
                counts = np.bincount(X_d[mask, j], minlength=card).astype(np.float64)
                probs[c] = (counts + self.alpha) / (counts.sum() + card * self.alpha)
            self.log_cond_probs_.append(np.log(probs))
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        X_nz = self.dropper_.transform(X)
        X_d = self.discretizer_.transform(X_nz)
        n = X_d.shape[0]
        log_post = np.tile(self.log_priors_, (n, 1))
        for j, lcp in enumerate(self.log_cond_probs_):
            bins = np.clip(X_d[:, j], 0, lcp.shape[1] - 1)
            log_post[:, 0] += lcp[0, bins]
            log_post[:, 1] += lcp[1, bins]
        # Stable log-sum-exp normalization
        m = np.max(log_post, axis=1, keepdims=True)
        exp_vals = np.exp(log_post - m)
        return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs[:, 1] >= 0.5).astype(np.int64)


def _mutual_information_xy(x: np.ndarray, y: np.ndarray, card_x: int) -> float:
    n = len(y)
    if n == 0 or card_x <= 1:
        return 0.0
    joint = np.zeros((2, card_x), dtype=np.float64)
    for c in (0, 1):
        mask = y == c
        joint[c] = np.bincount(x[mask], minlength=card_x)
    joint /= n
    px = joint.sum(axis=0, keepdims=True)
    py = joint.sum(axis=1, keepdims=True)
    denom = py * px
    mask = (joint > 0) & (denom > 0)
    return float(np.sum(joint[mask] * np.log(joint[mask] / denom[mask])))


def _conditional_mutual_information(
    xi: np.ndarray,
    xj: np.ndarray,
    y: np.ndarray,
    card_i: int,
    card_j: int,
) -> float:
    n = len(y)
    if n == 0 or card_i <= 1 or card_j <= 1:
        return 0.0
    cmi = 0.0
    for c in (0, 1):
        mask = y == c
        nc = int(mask.sum())
        if nc == 0:
            continue
        py = nc / n
        counts = np.zeros((card_i, card_j), dtype=np.float64)
        np.add.at(counts, (xi[mask], xj[mask]), 1.0)
        pxy = counts / nc
        px_y = pxy.sum(axis=1, keepdims=True)
        pz_y = pxy.sum(axis=0, keepdims=True)
        denom = px_y * pz_y
        nz = (pxy > 0) & (denom > 0)
        cmi += py * float(np.sum(pxy[nz] * np.log(pxy[nz] / denom[nz])))
    return max(0.0, float(cmi))


class TANBayesianNetwork(BaseEstimator, ClassifierMixin):
    """
    Tree-Augmented Naive Bayes (TAN) classifier adapted from Notebook 04:
    1. Drops zero-variance features and discretizes on training fold only.
    2. Computes pairwise Conditional Mutual Information I(X_i; X_j | Y).
    3. Builds Maximum Spanning Tree (Prim/Kruskal), directed outward from highest-MI root.
    4. Estimates Laplace-smoothed CPTs P(X_i | pa(X_i), Y).
    """

    def __init__(
        self,
        n_bins: int = 4,
        alpha: float = 1.0,
        uniform_prior: bool = False,
        feature_names: Optional[Sequence[str]] = None,
    ):
        self.n_bins = n_bins
        self.alpha = alpha
        self.uniform_prior = uniform_prior
        self.feature_names = feature_names

    def fit(self, X: Any, y: Sequence[int]) -> "TANBayesianNetwork":
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.array([0, 1], dtype=np.int64)
        if isinstance(X, pd.DataFrame) and self.feature_names is None:
            raw_names = list(X.columns)
        elif self.feature_names is not None:
            raw_names = list(self.feature_names)
        else:
            raw_names = [f"f_{i}" for i in range(np.asarray(X).shape[1])]

        self.dropper_ = DropZeroVarianceTransformer().fit(X)
        self.active_feature_names_ = [nm for nm, keep in zip(raw_names, self.dropper_.keep_mask_) if keep]
        X_nz = self.dropper_.transform(X)
        self.discretizer_ = QuantileDiscretizer(n_bins=self.n_bins).fit(X_nz)
        X_d = self.discretizer_.transform(X_nz)

        n, d = X_d.shape
        cards = self.discretizer_.cardinalities_

        if self.uniform_prior:
            self.log_priors_ = np.log(np.array([0.5, 0.5], dtype=np.float64))
        else:
            counts_y = np.bincount(y_arr, minlength=2).astype(np.float64)
            self.log_priors_ = np.log((counts_y + self.alpha) / (n + 2.0 * self.alpha))

        # Root = feature with highest I(X_i; Y)
        mi_scores = [_mutual_information_xy(X_d[:, i], y_arr, cards[i]) for i in range(d)]
        self.root_idx_ = int(np.argmax(mi_scores))

        # Kruskal's Maximum Spanning Tree on CMI matrix
        edges = []
        for i in range(d):
            for j in range(i + 1, d):
                w = _conditional_mutual_information(X_d[:, i], X_d[:, j], y_arr, cards[i], cards[j])
                edges.append((w, i, j))
        edges.sort(key=lambda t: t[0], reverse=True)

        parent_uf = list(range(d))

        def find(u: int) -> int:
            while parent_uf[u] != u:
                parent_uf[u] = parent_uf[parent_uf[u]]
                u = parent_uf[u]
            return u

        adj: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(d)}
        for w, i, j in edges:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent_uf[ri] = rj
                adj[i].append((j, w))
                adj[j].append((i, w))

        # Direct edges outward from root via BFS
        self.parents_: Dict[int, Optional[int]] = {self.root_idx_: None}
        self.directed_edges_: List[Tuple[int, int, float]] = []
        queue = [self.root_idx_]
        while queue:
            u = queue.pop(0)
            for v, w in adj[u]:
                if v not in self.parents_:
                    self.parents_[v] = u
                    self.directed_edges_.append((u, v, w))
                    queue.append(v)

        # Estimate CPTs with Laplace smoothing
        self.cpts_: Dict[int, np.ndarray] = {}
        for j in range(d):
            pa = self.parents_.get(j)
            cj = cards[j]
            if pa is None:
                tbl = np.zeros((2, cj), dtype=np.float64)
                for c in (0, 1):
                    counts = np.bincount(X_d[y_arr == c, j], minlength=cj).astype(np.float64)
                    tbl[c] = (counts + self.alpha) / (counts.sum() + cj * self.alpha)
                self.cpts_[j] = np.log(tbl)
            else:
                cp = cards[pa]
                tbl = np.zeros((2, cp, cj), dtype=np.float64)
                for c in (0, 1):
                    mask_y = y_arr == c
                    for pv in range(cp):
                        mask = mask_y & (X_d[:, pa] == pv)
                        counts = np.bincount(X_d[mask, j], minlength=cj).astype(np.float64)
                        tbl[c, pv] = (counts + self.alpha) / (counts.sum() + cj * self.alpha)
                self.cpts_[j] = np.log(tbl)
        return self

    def get_edges(self) -> List[Tuple[str, str, float]]:
        return [
            (self.active_feature_names_[u], self.active_feature_names_[v], float(w))
            for u, v, w in self.directed_edges_
        ]

    def predict_proba(self, X: Any) -> np.ndarray:
        X_nz = self.dropper_.transform(X)
        X_d = self.discretizer_.transform(X_nz)
        n, d = X_d.shape
        log_post = np.tile(self.log_priors_, (n, 1))
        for j in range(d):
            pa = self.parents_.get(j)
            cpt = self.cpts_[j]
            bj = np.clip(X_d[:, j], 0, cpt.shape[-1] - 1)
            if pa is None:
                log_post[:, 0] += cpt[0, bj]
                log_post[:, 1] += cpt[1, bj]
            else:
                bp = np.clip(X_d[:, pa], 0, cpt.shape[1] - 1)
                log_post[:, 0] += cpt[0, bp, bj]
                log_post[:, 1] += cpt[1, bp, bj]
        m = np.max(log_post, axis=1, keepdims=True)
        exp_vals = np.exp(log_post - m)
        return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs[:, 1] >= 0.5).astype(np.int64)


def build_linear_svm(C: float = 1.0) -> Pipeline:
    """Build leak-free Linear SVM pipeline with fold-internal zero-variance drop & scaling."""
    return Pipeline(
        [
            ("drop_const", DropZeroVarianceTransformer()),
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="linear", C=C, class_weight="balanced", random_state=42)),
        ]
    )


def build_rbf_svm(C: float = 1.0, gamma: Any = "scale") -> Pipeline:
    """Build leak-free RBF SVM pipeline with fold-internal zero-variance drop & scaling."""
    return Pipeline(
        [
            ("drop_const", DropZeroVarianceTransformer()),
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced", random_state=42)),
        ]
    )
