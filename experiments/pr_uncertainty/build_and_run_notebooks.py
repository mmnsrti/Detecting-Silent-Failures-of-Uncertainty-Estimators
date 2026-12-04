"""
Generate and execute the 4 Pattern Recognition notebooks for LLM error detection
under `notebooks/uncertainty_pr/`, saving all outputs to `outputs/uncertainty_pr/`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import nbformat
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from pr_uncertainty.notebook_docs import FOOTER_MD, HEADER_MD

NB_OUT_DIR = PROJECT_ROOT / "notebooks" / "uncertainty_pr"


def _md(text: str):
    return nbformat.v4.new_markdown_cell(text.strip() + "\n")


def _code(code: str):
    return nbformat.v4.new_code_cell(code.strip() + "\n")


def make_notebook(cells: list) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook(cells=cells)
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb["metadata"]["language_info"] = {"name": "python", "version": "3.13"}
    return nb


ROOT_DETECT_SNIPPET = """
import json, math, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display

warnings.filterwarnings("ignore", category=FutureWarning)

def find_project_root() -> Path:
    for cand in [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent]:
        if (cand / "outputs" / "qwen3_4b_dev1000").is_dir() and (cand / "experiments" / "pr_uncertainty").is_dir():
            return cand.resolve()
    raise FileNotFoundError("Could not locate project root containing outputs/qwen3_4b_dev1000/")

ROOT = find_project_root()
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

print(f"Project ROOT: {ROOT}")
"""


def build_nb01() -> nbformat.NotebookNode:
    return make_notebook([
        _md(HEADER_MD["01_prepare_uncertainty_features.ipynb"]),
        _code(ROOT_DETECT_SNIPPET + """
from pr_uncertainty.data_loader import (
    load_and_audit_dev1000,
    CONSTANT_FEATURES,
    EXACT_COMPLEMENT_FEATURES,
    DUPLICATE_IN_COMBINED,
)

OUT_DIR = ROOT / "outputs" / "uncertainty_pr" / "01_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
bundle = load_and_audit_dev1000(ROOT)
audit = bundle["audit_report"]
print(json.dumps(audit, indent=2))
"""),
        _md("## 1. Class Distribution & Sample Isolation"),
        _code("""
tg = bundle["raw_tables"]["targets"]
gb = bundle["raw_tables"]["greybox"]
class_tbl = (
    tg.groupby("dataset")
    .agg(
        total=("is_error", "size"),
        correct_0=("is_correct", "sum"),
        incorrect_1=("is_error", "sum"),
        error_rate=("is_error", "mean"),
    )
    .reset_index()
)
display(class_tbl)
class_tbl.to_csv(OUT_DIR / "class_distribution.csv", index=False)
"""),
        _md("## 2. Low Option-Token Mass & Reference/Argmax Disagreement Investigation"),
        _code("""
raw_resps = bundle["raw_responses"]
low_mass_mask = gb["gb_option_mass_in_vocab"] < 0.10
disagree_mask = gb["gb_matches_ref"] == 0

diag_summary = {
    "low_mass_lt_0_1_count": int(low_mass_mask.sum()),
    "low_mass_error_rate": float(tg.loc[low_mass_mask, "is_error"].mean()),
    "normal_mass_error_rate": float(tg.loc[~low_mass_mask, "is_error"].mean()),
    "option_mass_min": float(gb["gb_option_mass_in_vocab"].min()),
    "option_mass_p05": float(gb["gb_option_mass_in_vocab"].quantile(0.05)),
    "option_mass_median": float(gb["gb_option_mass_in_vocab"].median()),
    "disagree_count": int(disagree_mask.sum()),
    "disagree_by_dataset": tg.loc[disagree_mask, "dataset"].value_counts().to_dict(),
    "disagree_error_rate": float(tg.loc[disagree_mask, "is_error"].mean()),
    "agree_error_rate": float(tg.loc[~disagree_mask, "is_error"].mean()),
}
print(json.dumps(diag_summary, indent=2))
(OUT_DIR / "low_mass_and_disagreement_audit.json").write_text(
    json.dumps(diag_summary, indent=2), encoding="utf-8"
)
"""),
        _md("## 3. Feature Catalog & Clean Anti-Leakage Export"),
        _code("""
raw_scalar = bundle["all_raw_scalar"]
X_comb = bundle["X_groups"]["combined"]
y = bundle["y"]

group_lookup = {}
for g in ("structural", "blackbox", "greybox", "whitebox"):
    for c in bundle["X_groups"][g].columns:
        group_lookup[c] = g

catalog_rows = []
for col in [c for c in raw_scalar.columns if c not in ("sample_uid", "dataset", "split")]:
    s = raw_scalar[col]
    top_frac = float(s.value_counts(normalize=True).iloc[0])
    catalog_rows.append({
        "feature": col,
        "group": group_lookup.get(col, "excluded"),
        "included_in_combined": col in X_comb.columns,
        "dtype": str(s.dtype),
        "nunique": int(s.nunique()),
        "min": float(s.min()),
        "max": float(s.max()),
        "mean": float(s.mean()),
        "std": float(s.std()),
        "top_value_fraction": top_frac,
        "is_constant": int(s.nunique() <= 1),
        "is_near_constant_95": int(top_frac >= 0.95 and s.nunique() > 1),
    })

catalog_df = pd.DataFrame(catalog_rows)
catalog_df.to_csv(OUT_DIR / "feature_catalog.csv", index=False)
display(catalog_df.head(15))

clean_df = pd.concat(
    [
        tg[["sample_uid", "dataset", "split"]],
        X_comb,
        pd.Series(y, name="y_is_error"),
    ],
    axis=1,
)
clean_df.to_parquet(OUT_DIR / "uncertainty_features_clean.parquet", index=False)
clean_df.to_csv(OUT_DIR / "uncertainty_features_clean.csv", index=False)
(OUT_DIR / "data_audit_summary.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(f"Saved clean dataset: {clean_df.shape} -> {OUT_DIR}")
"""),
        _md(FOOTER_MD["01_prepare_uncertainty_features.ipynb"]),
    ])


def build_nb02() -> nbformat.NotebookNode:
    return make_notebook([
        _md(HEADER_MD["02_statistics_and_normalization.ipynb"]),
        _code(ROOT_DETECT_SNIPPET + """
from scipy import stats
from sklearn.model_selection import StratifiedShuffleSplit
from pr_uncertainty.data_loader import load_and_audit_dev1000

OUT_DIR = ROOT / "outputs" / "uncertainty_pr" / "02_stats_norm"
OUT_DIR.mkdir(parents=True, exist_ok=True)
bundle = load_and_audit_dev1000(ROOT)
X_comb = bundle["X_groups"]["combined"]
raw_scalar = bundle["all_raw_scalar"]
y = bundle["y"]
domains = bundle["domains"]
print(f"Loaded {len(y)} samples, {X_comb.shape[1]} combined scalar features.")
"""),
        _md("## 1. Descriptive Statistics, Quartiles, and Empirical Rule"),
        _code("""
num_cols = [c for c in raw_scalar.columns if c not in ("sample_uid", "dataset", "split")]
desc_rows = []
emp_rows = []
for col in num_cols:
    vals = raw_scalar[col].to_numpy(dtype=np.float64)
    mean_v, med_v = float(np.mean(vals)), float(np.median(vals))
    var_v = float(np.var(vals, ddof=1))
    std_v = float(np.std(vals, ddof=1))
    q1, q2, q3 = np.quantile(vals, [0.25, 0.50, 0.75])
    min_v, max_v = float(np.min(vals)), float(np.max(vals))
    desc_rows.append({
        "feature": col,
        "min": min_v,
        "Q1": float(q1),
        "median_Q2": float(med_v),
        "Q3": float(q3),
        "max_Q4_upper": max_v,
        "range": max_v - min_v,
        "mean": mean_v,
        "variance": var_v,
        "std": std_v,
        "iqr": float(q3 - q1),
    })
    if std_v > 0:
        for k, theo in ((1, 0.6827), (2, 0.9545), (3, 0.9973)):
            frac = float(np.mean(np.abs(vals - mean_v) <= k * std_v))
            emp_rows.append({
                "feature": col,
                "k_sigma": k,
                "empirical_fraction": frac,
                "normal_theoretical": theo,
                "diff_from_normal": frac - theo,
            })

desc_df = pd.DataFrame(desc_rows)
emp_df = pd.DataFrame(emp_rows)
desc_df.to_csv(OUT_DIR / "descriptive_statistics.csv", index=False)
emp_df.to_csv(OUT_DIR / "empirical_rule_vs_normal.csv", index=False)
display(desc_df.head(12))
"""),
        _md("## 2. Correct (`y=0`) vs. Incorrect (`y=1`) Distribution Comparison"),
        _code("""
comp_rows = []
for col in X_comb.columns:
    v0 = X_comb.loc[y == 0, col].to_numpy(dtype=np.float64)
    v1 = X_comb.loc[y == 1, col].to_numpy(dtype=np.float64)
    m0, s0 = float(np.mean(v0)), float(np.std(v0, ddof=1))
    m1, s1 = float(np.mean(v1)), float(np.std(v1, ddof=1))
    pooled_s = math.sqrt(((len(v0) - 1) * s0**2 + (len(v1) - 1) * s1**2) / max(1, len(v0) + len(v1) - 2))
    cohens_d = float((m1 - m0) / pooled_s) if pooled_s > 1e-12 else 0.0
    try:
        u_stat, p_val = stats.mannwhitneyu(v0, v1, alternative="two-sided")
    except Exception:
        u_stat, p_val = float("nan"), float("nan")
    comp_rows.append({
        "feature": col,
        "mean_correct_0": m0,
        "std_correct_0": s0,
        "mean_incorrect_1": m1,
        "std_incorrect_1": s1,
        "cohens_d_err_minus_corr": cohens_d,
        "abs_cohens_d": abs(cohens_d),
        "mannwhitney_p": float(p_val),
    })

comp_df = pd.DataFrame(comp_rows).sort_values("abs_cohens_d", ascending=False)
comp_df.to_csv(OUT_DIR / "correct_vs_incorrect_stats.csv", index=False)
display(comp_df.head(12))

# Plot top 6 separating features + 2 black-box baselines
plot_feats = [
    "gb_prob_margin", "gb_ref_prob", "gb_normalized_entropy",
    "gb_greedy_ans_tok_entropy", "bb_verbal_conf", "bb_consistency_ref",
    "wb_hs_last_adj_cosine", "wb_attn_last_entropy",
]
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
for ax, feat in zip(axes.ravel(), plot_feats):
    v0 = X_comb.loc[y == 0, feat].to_numpy(dtype=np.float64)
    v1 = X_comb.loc[y == 1, feat].to_numpy(dtype=np.float64)
    lo, hi = float(min(v0.min(), v1.min())), float(max(v0.max(), v1.max()))
    if hi - lo < 1e-9:
        hi = lo + 1e-3
    bins = np.linspace(lo, hi, 20)
    ax.hist(v0, bins=bins, density=True, alpha=0.5, label="Correct (y=0)", color="#2b6cb0")
    ax.hist(v1, bins=bins, density=True, alpha=0.55, label="Incorrect (y=1)", color="#c53030")
    xs = np.linspace(lo, hi, 150)
    if np.std(v0) > 1e-8:
        ax.plot(xs, stats.norm.pdf(xs, np.mean(v0), np.std(v0)), "--", color="#1a365d", lw=1.2)
    if np.std(v1) > 1e-8:
        ax.plot(xs, stats.norm.pdf(xs, np.mean(v1), np.std(v1)), "--", color="#742a2a", lw=1.2)
    ax.set_title(feat, fontsize=9.5)
    ax.grid(alpha=0.25)
axes[0, 0].legend(fontsize=8)
fig.suptitle("Correct (y=0) vs Incorrect (y=1) Feature Distributions + Normal Overlays", fontsize=12)
fig.tight_layout()
fig.savefig(OUT_DIR / "correct_vs_incorrect_distributions.png", dpi=150)
plt.close(fig)
"""),
        _md("## 3. Three Normalizations (Train-Fit Only) & Feature Redundancy Diagnostics"),
        _code("""
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr_idx, te_idx = next(sss.split(X_comb, y))
X_tr, X_te = X_comb.iloc[tr_idx], X_comb.iloc[te_idx]

norm_rows = []
for col in X_comb.columns:
    tr_v = X_tr[col].to_numpy(dtype=np.float64)
    te_v = X_te[col].to_numpy(dtype=np.float64)
    tr_min, tr_max = float(tr_v.min()), float(tr_v.max())
    tr_mean, tr_std = float(tr_v.mean()), float(tr_v.std(ddof=0))
    max_abs = float(np.max(np.abs(tr_v)))
    j_dec = int(math.ceil(math.log10(max_abs))) if max_abs >= 1.0 else 0
    if max_abs > 0 and max_abs / (10 ** j_dec) >= 1.0:
        j_dec += 1

    mm_te = (te_v - tr_min) / max(1e-12, tr_max - tr_min)
    zs_te = (te_v - tr_mean) / max(1e-12, tr_std)
    ds_te = te_v / (10.0 ** j_dec)
    norm_rows.append({
        "feature": col,
        "train_min": tr_min,
        "train_max": tr_max,
        "train_mean": tr_mean,
        "train_std": tr_std,
        "decimal_j": j_dec,
        "test_minmax_min": float(mm_te.min()),
        "test_minmax_max": float(mm_te.max()),
        "test_zscore_mean": float(zs_te.mean()),
        "test_zscore_std": float(zs_te.std()),
        "test_decimal_max_abs": float(np.max(np.abs(ds_te))),
    })

norm_df = pd.DataFrame(norm_rows)
norm_df.to_csv(OUT_DIR / "normalization_comparison.csv", index=False)

# Diagnostics: constant, near-constant, saturated, redundant (|r| >= 0.98 on train)
corr_tr = X_tr.corr(method="pearson").abs()
redundant_pairs = []
cols = list(X_comb.columns)
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        r_val = float(corr_tr.iloc[i, j])
        if r_val >= 0.98:
            redundant_pairs.append({"feature_a": cols[i], "feature_b": cols[j], "abs_r_train": r_val})
red_df = pd.DataFrame(redundant_pairs).sort_values("abs_r_train", ascending=False) if redundant_pairs else pd.DataFrame(columns=["feature_a", "feature_b", "abs_r_train"])
red_df.to_csv(OUT_DIR / "redundant_pairs_train.csv", index=False)
print(f"Found {len(red_df)} highly redundant pairs (|r| >= 0.98) on training split.")
display(red_df.head(15))

# Plot normalization boxplots for top 4 features
sel = ["gb_prob_margin", "gb_ref_prob", "bb_verbal_conf", "wb_attn_last_entropy"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
tr_mm = (X_tr[sel] - X_tr[sel].min()) / (X_tr[sel].max() - X_tr[sel].min())
tr_zs = (X_tr[sel] - X_tr[sel].mean()) / X_tr[sel].std(ddof=0)
j_vals = [norm_df.set_index("feature").loc[c, "decimal_j"] for c in sel]
tr_ds = pd.DataFrame({c: X_tr[c] / (10.0 ** j) for c, j in zip(sel, j_vals)})
for ax, df_p, ttl in zip(axes, [tr_mm, tr_zs, tr_ds], ["Min-Max (Train)", "Z-Score (Train)", "Decimal Scaling (Train)"]):
    df_p.boxplot(ax=ax, rot=20)
    ax.set_title(ttl)
    ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT_DIR / "normalization_comparison.png", dpi=150)
plt.close(fig)
"""),
        _md(FOOTER_MD["02_statistics_and_normalization.ipynb"]),
    ])


def build_nb03() -> nbformat.NotebookNode:
    return make_notebook([
        _md(HEADER_MD["03_uncertainty_classification.ipynb"]),
        _code(ROOT_DETECT_SNIPPET + """
from sklearn.model_selection import StratifiedShuffleSplit
from pr_uncertainty.data_loader import load_and_audit_dev1000
from pr_uncertainty.models import (
    MajorityClassifier,
    SingleScoreEstimator,
    DiscreteNaiveBayes,
    TANBayesianNetwork,
    build_linear_svm,
    build_rbf_svm,
)
from pr_uncertainty.evaluation import (
    evaluate_kfold_cv,
    audit_tan_sparsity,
    audit_difficult_subgroups,
)

OUT_DIR = ROOT / "outputs" / "uncertainty_pr" / "03_classification"
OUT_DIR.mkdir(parents=True, exist_ok=True)
bundle = load_and_audit_dev1000(ROOT)
y = bundle["y"]
X_groups = bundle["X_groups"]
"""),
        _md("## 1. Training-Split Pearson Correlation Analysis"),
        _code("""
X_comb = X_groups["combined"]
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr_idx, _ = next(sss.split(X_comb, y))
X_tr = X_comb.iloc[tr_idx]
y_tr = y[tr_idx]

corr_mat = X_tr.corr(method="pearson")
corr_mat.to_csv(OUT_DIR / "pearson_train_matrix.csv")

target_corr = pd.DataFrame({
    "feature": X_tr.columns,
    "pearson_r_with_error": [float(np.corrcoef(X_tr[c], y_tr)[0, 1]) for c in X_tr.columns],
})
target_corr["abs_r"] = target_corr["pearson_r_with_error"].abs()
target_corr = target_corr.sort_values("abs_r", ascending=False)
target_corr.to_csv(OUT_DIR / "pearson_target_correlations.csv", index=False)
display(target_corr.head(15))

top_feats = target_corr["feature"].head(16).tolist()
sub_corr = corr_mat.loc[top_feats, top_feats]
fig, ax = plt.subplots(figsize=(10, 8.5))
im = ax.imshow(sub_corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
ax.set_xticks(range(len(top_feats)))
ax.set_yticks(range(len(top_feats)))
ax.set_xticklabels(top_feats, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(top_feats, fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Training-Split Pearson Correlation (Top 16 Features by |r| with Error)")
fig.tight_layout()
fig.savefig(OUT_DIR / "pearson_heatmap_train.png", dpi=150)
plt.close(fig)
"""),
        _md("## 2. Simple Single-Estimator & Majority Baselines (5-Fold Stratified CV)"),
        _code("""
raw_all = bundle["all_raw_scalar"]
simple_specs = {
    "MajorityBaseline": (lambda p: MajorityClassifier(), [{}]),
    "Simple_bb_verbal_conf": (lambda p: SingleScoreEstimator("bb_verbal_conf", negate=True), [{}]),
    "Simple_bb_consistency_ref": (lambda p: SingleScoreEstimator("bb_consistency_ref", negate=True), [{}]),
    "Simple_gb_ref_prob": (lambda p: SingleScoreEstimator("gb_ref_prob", negate=True), [{}]),
    "Simple_gb_prob_margin": (lambda p: SingleScoreEstimator("gb_prob_margin", negate=True), [{}]),
    "Simple_gb_norm_entropy": (lambda p: SingleScoreEstimator("gb_normalized_entropy", negate=False), [{}]),
}
simple_cv = evaluate_kfold_cv(simple_specs, raw_all, y, n_splits=5, seed=42)
simple_df = pd.DataFrame.from_dict(simple_cv["summary"], orient="index").reset_index().rename(columns={"index": "model"})
simple_df.to_csv(OUT_DIR / "simple_estimators_cv.csv", index=False)
display(simple_df[["model", "auroc_mean", "auroc_std", "balanced_accuracy_mean", "f1_mean", "average_precision_mean"]])
"""),
        _md("## 3. Feature-Group Comparison Across NBC, TAN, Linear SVM, and RBF SVM (5-Fold Nested CV)"),
        _code("""
nbc_grid = [{"n_bins": b, "alpha": a, "uniform_prior": u} for b in (3, 4) for a in (0.5, 1.0) for u in (False, True)]
tan_grid = [{"n_bins": b, "alpha": 1.0, "uniform_prior": u} for b in (3, 4) for u in (False, True)]
lsvm_grid = [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]
rsvm_grid = [{"C": c, "gamma": g} for c in (0.1, 1.0, 10.0) for g in ("scale", 0.01, 0.1)]

group_rows = []
oof_dict = {"sample_uid": bundle["uids"], "dataset": bundle["domains"], "y_is_error": y}

for gname in ("structural", "blackbox", "greybox", "whitebox", "combined", "combined_no_optcount"):
    Xg = X_groups[gname]
    specs = {
        "DiscreteNBC": (lambda p: DiscreteNaiveBayes(**p), nbc_grid),
        "TAN_BBN": (lambda p: TANBayesianNetwork(**p), tan_grid),
        "LinearSVM": (lambda p: build_linear_svm(**p), lsvm_grid),
        "RBF_SVM": (lambda p: build_rbf_svm(**p), rsvm_grid),
    }
    res = evaluate_kfold_cv(specs, Xg, y, n_splits=5, seed=42)
    for mname, stats_d in res["summary"].items():
        row = {"feature_group": gname, "n_features": int(Xg.shape[1]), "model": mname}
        row.update(stats_d)
        group_rows.append(row)
        oof_dict[f"{gname}__{mname}__score"] = res["oof"][mname]["oof_score"]
        oof_dict[f"{gname}__{mname}__pred"] = res["oof"][mname]["oof_pred"]

group_df = pd.DataFrame(group_rows)
group_df.to_csv(OUT_DIR / "feature_group_comparison_cv.csv", index=False)
pd.DataFrame(oof_dict).to_parquet(OUT_DIR / "oof_predictions.parquet", index=False)
display(group_df[["feature_group", "model", "auroc_mean", "auroc_std", "balanced_accuracy_mean", "f1_mean", "average_precision_mean"]])

# Bar plot: AUROC across feature groups & models
piv = group_df.pivot(index="feature_group", columns="model", values="auroc_mean").loc[
    ["structural", "blackbox", "greybox", "whitebox", "combined", "combined_no_optcount"]
]
ax = piv.plot(kind="bar", figsize=(11, 5.2), ylim=(0.45, 0.95), rot=15)
ax.axhline(0.5, ls="--", color="gray", lw=1.0, label="Random (0.5)")
ax.set_ylabel("5-Fold Nested CV AUROC")
ax.set_title("LLM Error Detection AUROC Across Feature Groups & Classifiers")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "feature_group_comparison.png", dpi=150)
plt.close()
"""),
        _md("## 4. TAN Bayesian Network Structure on Training Split (`greybox`)"),
        _code("""
X_gb_tr = X_groups["greybox"].iloc[tr_idx]
tan_viz = TANBayesianNetwork(n_bins=4, alpha=1.0, uniform_prior=True).fit(X_gb_tr, y_tr)
edges = tan_viz.get_edges()
edges_df = pd.DataFrame(edges, columns=["parent", "child", "cmi_weight"]).sort_values("cmi_weight", ascending=False)
edges_df.to_csv(OUT_DIR / "tan_structure_edges.csv", index=False)
display(edges_df.head(12))

# Circular layout plot of TAN MST edges
nodes = tan_viz.active_feature_names_
angles = np.linspace(0, 2 * np.pi, len(nodes), endpoint=False)
pos = {nm: (np.cos(a), np.sin(a)) for nm, a in zip(nodes, angles)}
fig, ax = plt.subplots(figsize=(10, 10))
for u, v, w in edges:
    x1, y1 = pos[u]
    x2, y2 = pos[v]
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.0 + 3.0 * w, color="#2b6cb0", alpha=0.8))
for nm, (px, py) in pos.items():
    is_root = nm == nodes[tan_viz.root_idx_]
    ax.scatter([px], [py], s=260 if is_root else 140, color="#c53030" if is_root else "#2d3748", zorder=3)
    ax.text(px * 1.15, py * 1.15, nm, fontsize=7.5, ha="center", va="center")
ax.set_xlim(-1.4, 1.4)
ax.set_ylim(-1.4, 1.4)
ax.axis("off")
ax.set_title(f"TAN Maximum Spanning Tree on Grey-Box Training Features (Root: {nodes[tan_viz.root_idx_]})")
fig.tight_layout()
fig.savefig(OUT_DIR / "tan_structure.png", dpi=150)
plt.close(fig)
"""),
        _md("## 5. TAN CPT Sparsity & Difficult Subgroup Diagnostics (All 1,000 Samples Retained)"),
        _code("""
sparsity_gb = audit_tan_sparsity(X_groups["greybox"].iloc[tr_idx], y_tr, "greybox", n_bins_list=(3, 4))
sparsity_comb = audit_tan_sparsity(X_groups["combined"].iloc[tr_idx], y_tr, "combined", n_bins_list=(3, 4))
sparsity_df = pd.concat([sparsity_gb, sparsity_comb], ignore_index=True)
sparsity_df.to_csv(OUT_DIR / "tan_cpt_sparsity.csv", index=False)
print("=== TAN CPT Pre-Smoothing Zero-Cell Sparsity ===")
display(sparsity_df)

oof_df = pd.DataFrame(oof_dict)
subgroup_models = [
    "combined__RBF_SVM",
    "combined__LinearSVM",
    "combined__DiscreteNBC",
    "combined__TAN_BBN",
    "greybox__RBF_SVM",
    "greybox__DiscreteNBC",
    "greybox__TAN_BBN",
]
sub_audit_df = audit_difficult_subgroups(oof_df, bundle["raw_tables"]["greybox"], y, subgroup_models)
sub_audit_df.to_csv(OUT_DIR / "difficult_subgroups_audit.csv", index=False)
print("=== Subgroup Sensitivity Audit (Retaining All 1,000 Samples) ===")
display(sub_audit_df)
"""),
        _md(FOOTER_MD["03_uncertainty_classification.ipynb"]),
    ])


def build_nb04() -> nbformat.NotebookNode:
    return make_notebook([
        _md(HEADER_MD["04_model_evaluation_and_comparison.ipynb"]),
        _code(ROOT_DETECT_SNIPPET + """
import hashlib
from datetime import datetime, timezone
import scipy
import sklearn
import pyarrow
from sklearn.metrics import roc_curve
from pr_uncertainty.data_loader import load_and_audit_dev1000
from pr_uncertainty.models import (
    MajorityClassifier,
    SingleScoreEstimator,
    DiscreteNaiveBayes,
    TANBayesianNetwork,
    build_linear_svm,
    build_rbf_svm,
)
from pr_uncertainty.evaluation import (
    evaluate_holdout,
    evaluate_kfold_cv,
    evaluate_random_subsampling,
    evaluate_loo_fixed,
    evaluate_bootstrap,
    compute_learning_curve,
    evaluate_cross_domain,
    evaluate_source_calibrated_selective,
    evaluate_retrospective_matched_coverage,
    paired_bootstrap_comparison,
    _compute_tie_averaged_aurc,
)

OUT_DIR = ROOT / "outputs" / "uncertainty_pr" / "04_evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
bundle = load_and_audit_dev1000(ROOT)
y = bundle["y"]
uids = np.asarray(bundle["uids"])
domains = bundle["domains"]
X_comb = bundle["X_groups"]["combined"]
X_clean = bundle["X_groups"]["combined_no_optcount"]
X_gb = bundle["X_groups"]["greybox"]

# Inner-CV tuning grids (used STRICTLY inside training folds for Holdout, 5-Fold Nested CV, and Cross-Domain)
nbc_grid = [{"n_bins": b, "alpha": a, "uniform_prior": u} for b in (3, 4) for a in (0.5, 1.0) for u in (False, True)]
tan_grid = [{"n_bins": b, "alpha": 1.0, "uniform_prior": u} for b in (3, 4) for u in (False, True)]
lsvm_grid = [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]
rsvm_grid = [{"C": c, "gamma": g} for c in (0.1, 1.0, 10.0) for g in ("scale", 0.01, 0.1)]

PRIMARY_SPECS = {
    "MajorityBaseline": (lambda p: MajorityClassifier(), [{}]),
    "Simple_bb_verbal_conf": (lambda p: SingleScoreEstimator("bb_verbal_conf", negate=True), [{}]),
    "Simple_gb_prob_margin": (lambda p: SingleScoreEstimator("gb_prob_margin", negate=True), [{}]),
    "DiscreteNBC": (lambda p: DiscreteNaiveBayes(**p), nbc_grid),
    "TAN_BBN": (lambda p: TANBayesianNetwork(**p), tan_grid),
    "LinearSVM": (lambda p: build_linear_svm(**p), lsvm_grid),
    "RBF_SVM": (lambda p: build_rbf_svm(**p), rsvm_grid),
}

# Strictly a priori default hyperparameters for non-nested fixed-hyperparameter protocols
# (Random Subsampling, Bootstrap, Leave-One-Out, and Learning Curves) -> ZERO held-out tuning leakage.
APRIORI_DEFAULT_PARAMS = {
    "DiscreteNBC": {"n_bins": 4, "alpha": 1.0, "uniform_prior": True},
    "TAN_BBN": {"n_bins": 4, "alpha": 1.0, "uniform_prior": True},
    "LinearSVM": {"C": 1.0},
    "RBF_SVM": {"C": 1.0, "gamma": "scale"},
}
"""),
        _md("## 1. Holdout (80/20 Stratified), Confusion Matrices, ROC Curves, and Saved Predictions"),
        _code("""
holdout = evaluate_holdout(PRIMARY_SPECS, X_comb, y, test_size=0.2, seed=42)
holdout_df = pd.DataFrame.from_dict(holdout["metrics"], orient="index").reset_index().rename(columns={"index": "model"})
holdout_df.to_csv(OUT_DIR / "holdout_metrics.csv", index=False)
display(holdout_df[["model", "accuracy", "error_rate", "precision", "sensitivity_recall", "specificity", "fpr", "balanced_accuracy", "f1", "auroc", "average_precision"]])

te_idx = holdout["test_idx"]
ho_pred_dict = {
    "sample_idx": te_idx,
    "sample_uid": uids[te_idx],
    "dataset": domains[te_idx],
    "y_is_error": y[te_idx],
}
for mname, d in holdout["details"].items():
    ho_pred_dict[f"{mname}__pred"] = d["y_pred_te"]
    ho_pred_dict[f"{mname}__score"] = d["score_te"]
pd.DataFrame(ho_pred_dict).to_parquet(OUT_DIR / "holdout_predictions.parquet", index=False)

# ROC curve figure
fig, ax = plt.subplots(figsize=(8, 6.5))
for mname, d in holdout["details"].items():
    auc_v = holdout["metrics"][mname]["auroc"]
    ax.plot(d["fpr"], d["tpr"], lw=2.0, label=f"{mname} (AUROC={auc_v:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
ax.set_xlabel("False Positive Rate (FPR)")
ax.set_ylabel("True Positive Rate (Sensitivity)")
ax.set_title("Holdout (80/20) ROC Curves — Detecting Incorrect LLM Answers (y=1)")
ax.legend(fontsize=8.5, loc="lower right")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT_DIR / "roc_curves_holdout.png", dpi=150)
plt.close(fig)

# Confusion matrices on holdout
plot_models = ["Simple_gb_prob_margin", "DiscreteNBC", "TAN_BBN", "LinearSVM", "RBF_SVM"]
fig, axes = plt.subplots(1, len(plot_models), figsize=(17, 3.6))
for ax, mname in zip(axes, plot_models):
    row = holdout["metrics"][mname]
    cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
    ax.imshow(cm, cmap="Blues")
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=11, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["True 0", "True 1"], fontsize=8)
    ax.set_title(f"{mname}\\nBAcc={row['balanced_accuracy']:.3f}", fontsize=9)
fig.suptitle("Holdout Confusion Matrices (0=Correct, 1=Incorrect)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT_DIR / "confusion_matrices_holdout.png", dpi=150)
plt.close(fig)
"""),
        _md("""
## 2. 5-Fold Nested CV, Random Subsampling (×20), Bootstrap (B=100), and A Priori Fixed-Param LOO

`5-Fold Nested CV` performs inner-fold hyperparameter selection strictly inside each outer training fold (`oof_primary_predictions.parquet`).
`Random Subsampling`, `Bootstrap`, `Leave-One-Out`, and `Learning Curves` use strictly **a priori default hyperparameters** (`APRIORI_DEFAULT_PARAMS`) so no held-out information influences model configuration.
"""),
        _code("""
cv5 = evaluate_kfold_cv(PRIMARY_SPECS, X_comb, y, n_splits=5, seed=42)
cv5_df = pd.DataFrame.from_dict(cv5["summary"], orient="index").reset_index().rename(columns={"index": "model"})
cv5_df.to_csv(OUT_DIR / "kfold_cv_metrics.csv", index=False)

oof_primary_dict = {"sample_uid": uids, "dataset": domains, "y_is_error": y}
for mname, oof in cv5["oof"].items():
    oof_primary_dict[f"{mname}__pred"] = oof["oof_pred"]
    oof_primary_dict[f"{mname}__score"] = oof["oof_score"]
oof_primary_df = pd.DataFrame(oof_primary_dict)
oof_primary_df.to_parquet(OUT_DIR / "oof_primary_predictions.parquet", index=False)

# Pooled OOF ROC curves
fig, ax = plt.subplots(figsize=(8, 6.5))
for mname, oof in cv5["oof"].items():
    fpr_c, tpr_c, _ = roc_curve(y, oof["oof_score"])
    auc_v = cv5["summary"][mname]["pooled_auroc"]
    ax.plot(fpr_c, tpr_c, lw=2.0, label=f"{mname} (OOF AUROC={auc_v:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
ax.set_xlabel("False Positive Rate (FPR)")
ax.set_ylabel("True Positive Rate (Sensitivity)")
ax.set_title("5-Fold Nested CV Pooled Out-of-Fold ROC Curves")
ax.legend(fontsize=8.5, loc="lower right")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT_DIR / "roc_curves_oof.png", dpi=150)
plt.close(fig)

print("Using strictly a priori default params (zero held-out tuning):", APRIORI_DEFAULT_PARAMS)
FIXED_BUILDERS = {
    "MajorityBaseline": lambda: MajorityClassifier(),
    "Simple_bb_verbal_conf": lambda: SingleScoreEstimator("bb_verbal_conf", negate=True),
    "Simple_gb_prob_margin": lambda: SingleScoreEstimator("gb_prob_margin", negate=True),
    "DiscreteNBC": lambda: DiscreteNaiveBayes(**APRIORI_DEFAULT_PARAMS["DiscreteNBC"]),
    "TAN_BBN": lambda: TANBayesianNetwork(**APRIORI_DEFAULT_PARAMS["TAN_BBN"]),
    "LinearSVM": lambda: build_linear_svm(**APRIORI_DEFAULT_PARAMS["LinearSVM"]),
    "RBF_SVM": lambda: build_rbf_svm(**APRIORI_DEFAULT_PARAMS["RBF_SVM"]),
}

rand_sub = evaluate_random_subsampling(FIXED_BUILDERS, X_comb, y, n_repeats=20, test_size=0.2, seed=42)
rand_df = pd.DataFrame.from_dict(rand_sub, orient="index").reset_index().rename(columns={"index": "model"})
rand_df.to_csv(OUT_DIR / "random_subsampling_metrics.csv", index=False)

boot = evaluate_bootstrap(FIXED_BUILDERS, X_comb, y, n_bootstraps=100, seed=42)
boot_df = pd.DataFrame.from_dict(boot, orient="index").reset_index().rename(columns={"index": "model"})
boot_df.to_csv(OUT_DIR / "bootstrap_metrics.csv", index=False)

loo_bundle = evaluate_loo_fixed(FIXED_BUILDERS, X_comb, y, return_predictions=True)
loo_res = loo_bundle["metrics"]
loo_df = pd.DataFrame.from_dict(loo_res, orient="index").reset_index().rename(columns={"index": "model"})
loo_df.to_csv(OUT_DIR / "loo_metrics.csv", index=False)

loo_pred_dict = {"sample_uid": uids, "dataset": domains, "y_is_error": y}
for mname, d in loo_bundle["predictions"].items():
    loo_pred_dict[f"{mname}__pred"] = d["pred"]
    loo_pred_dict[f"{mname}__score"] = d["score"]
pd.DataFrame(loo_pred_dict).to_parquet(OUT_DIR / "loo_predictions.parquet", index=False)

print("=== 5-Fold Nested CV Summary ===")
display(cv5_df[["model", "auroc_mean", "auroc_ci95_lo", "auroc_ci95_hi", "balanced_accuracy_mean", "f1_mean", "average_precision_mean"]])
print("=== Bootstrap (B=100, A Priori Params) 95% CIs ===")
display(boot_df[["model", "auroc_mean", "auroc_ci95_lo", "auroc_ci95_hi", "balanced_accuracy_mean"]])
print("=== Exact LOO (A Priori Params, Zero Leakage) ===")
display(loo_df[["model", "auroc", "balanced_accuracy", "f1", "sensitivity_recall", "specificity"]])
"""),
        _md("## 3. Learning Curves (A Priori Default Params)"),
        _code("""
lc_df = compute_learning_curve(
    {k: FIXED_BUILDERS[k] for k in ("Simple_gb_prob_margin", "DiscreteNBC", "TAN_BBN", "LinearSVM", "RBF_SVM")},
    X_comb,
    y,
    train_fracs=(0.1, 0.2, 0.4, 0.6, 0.8, 1.0),
    n_splits=5,
    seed=42,
)
lc_df.to_csv(OUT_DIR / "learning_curves.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for mname, sub in lc_df.groupby("model"):
    axes[0].plot(sub["train_samples"], sub["val_auroc_mean"], marker="o", label=mname)
    axes[1].plot(sub["train_samples"], sub["val_bacc_mean"], marker="s", label=mname)
axes[0].set_title("Learning Curve — Validation AUROC"); axes[0].set_xlabel("Training Samples"); axes[0].set_ylabel("AUROC")
axes[1].set_title("Learning Curve — Validation Balanced Accuracy"); axes[1].set_xlabel("Training Samples"); axes[1].set_ylabel("Balanced Acc")
for ax in axes:
    ax.grid(alpha=0.25); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT_DIR / "learning_curves.png", dpi=150)
plt.close(fig)
"""),
        _md("## 4. Cross-Domain Generalization (`CommonsenseQA ↔ ARC-Challenge`, Zero Target Adaptation)"),
        _code("""
# Exclude option_count proxy (combined_no_optcount) and evaluate greybox too; strictly zero target-domain fitting/tuning
cd_clean, cd_clean_preds = evaluate_cross_domain(PRIMARY_SPECS, X_clean, y, domains, seed=42, return_predictions=True)
cd_clean["feature_set"] = "combined_no_optcount"
cd_clean_preds["feature_set"] = "combined_no_optcount"

cd_gb, cd_gb_preds = evaluate_cross_domain(
    {k: PRIMARY_SPECS[k] for k in ("DiscreteNBC", "TAN_BBN", "LinearSVM", "RBF_SVM")},
    X_gb,
    y,
    domains,
    seed=42,
    return_predictions=True,
)
cd_gb["feature_set"] = "greybox"
cd_gb_preds["feature_set"] = "greybox"

cd_df = pd.concat([cd_clean, cd_gb], ignore_index=True)
cd_df.to_csv(OUT_DIR / "cross_domain_metrics.csv", index=False)

cd_preds_all = pd.concat([cd_clean_preds, cd_gb_preds], ignore_index=True)
cd_preds_all["sample_uid"] = uids[cd_preds_all["sample_index"].to_numpy(dtype=np.int64)]
cd_preds_all.to_parquet(OUT_DIR / "cross_domain_predictions.parquet", index=False)

display(cd_df[["direction", "feature_set", "model", "auroc", "balanced_accuracy", "f1", "average_precision"]])

piv_cd = cd_clean.pivot(index="model", columns="direction", values="auroc")
ax = piv_cd.plot(kind="bar", figsize=(10, 4.8), ylim=(0.45, 0.95), rot=20)
ax.axhline(0.5, ls="--", color="gray", lw=1.0)
ax.set_ylabel("Target-Domain AUROC")
ax.set_title("Cross-Domain Generalization AUROC (combined_no_optcount, Zero Target Adaptation)")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "cross_domain_comparison.png", dpi=150)
plt.close()
"""),
        _md("""
## 5. Selective Evaluation: Source-Calibrated vs. Retrospective Matched Coverage

Two distinct selective-classification evaluations are reported separately:
1. **`source_calibrated_selective_eval.csv`** (also saved as `matched_coverage_silent_failures.csv` for backward compatibility): decision threshold is calibrated strictly on training-fold OOF quantiles, yielding actual observed test coverage (which can deviate from nominal target due to discrete score ties such as `bb_verbal_conf` or score distribution shift).
2. **`retrospective_matched_coverage_holdout.csv` & `retrospective_matched_coverage_oof.csv`**: top-$k$ selection at exact matched coverage ($k = \\text{round}(\\text{cov} \\cdot N)$) with exact integer numerators/denominators AND boundary tie-averaging.
"""),
        _code("""
cov_grid = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)
sc_rows, retro_ho_rows, retro_oof_rows, aurc_rows = [], [], [], []

for mname, d in holdout["details"].items():
    if mname == "MajorityBaseline":
        continue
    df_sc, aurc_ho = evaluate_source_calibrated_selective(
        d["y_tr"], d["score_tr_oof"], d["y_te"], d["score_te"], coverages=cov_grid
    )
    df_sc["model"] = mname
    df_sc["aurc"] = aurc_ho
    sc_rows.append(df_sc)

    df_rho, _ = evaluate_retrospective_matched_coverage(d["y_te"], d["score_te"], coverages=cov_grid)
    df_rho["model"] = mname
    df_rho["aurc"] = aurc_ho
    retro_ho_rows.append(df_rho)

    oof_score_m = oof_primary_df[f"{mname}__score"].to_numpy(dtype=np.float64)
    aurc_oof = _compute_tie_averaged_aurc(y, oof_score_m)
    df_roof, _ = evaluate_retrospective_matched_coverage(y, oof_score_m, coverages=cov_grid)
    df_roof["model"] = mname
    df_roof["aurc"] = aurc_oof
    retro_oof_rows.append(df_roof)

    aurc_rows.append({"model": mname, "holdout_aurc": aurc_ho, "oof_aurc": aurc_oof})

sc_all = pd.concat(sc_rows, ignore_index=True)
retro_ho_all = pd.concat(retro_ho_rows, ignore_index=True)
retro_oof_all = pd.concat(retro_oof_rows, ignore_index=True)

sc_all.to_csv(OUT_DIR / "source_calibrated_selective_eval.csv", index=False)
sc_all.to_csv(OUT_DIR / "matched_coverage_silent_failures.csv", index=False)
retro_ho_all.to_csv(OUT_DIR / "retrospective_matched_coverage_holdout.csv", index=False)
retro_oof_all.to_csv(OUT_DIR / "retrospective_matched_coverage_oof.csv", index=False)
pd.DataFrame(aurc_rows).sort_values("oof_aurc").to_csv(OUT_DIR / "risk_coverage_aurc.csv", index=False)

# Plot side-by-side Holdout (n=200) and OOF (n=1000) Risk-Coverage curves
fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
for mname, d in holdout["details"].items():
    if mname == "MajorityBaseline":
        continue
    aurc_ho = _compute_tie_averaged_aurc(d["y_te"], d["score_te"])
    order = np.argsort(d["score_te"], kind="mergesort")
    ys = d["y_te"][order]
    ks = np.arange(1, len(ys) + 1, dtype=np.float64)
    axes[0].plot(ks / len(ys), np.cumsum(ys) / ks, lw=2.0, label=f"{mname} (AURC={aurc_ho:.4f})")

    s_oof = oof_primary_df[f"{mname}__score"].to_numpy(dtype=np.float64)
    aurc_oof = _compute_tie_averaged_aurc(y, s_oof)
    order_o = np.argsort(s_oof, kind="mergesort")
    ys_o = y[order_o]
    ks_o = np.arange(1, len(ys_o) + 1, dtype=np.float64)
    axes[1].plot(ks_o / len(ys_o), np.cumsum(ys_o) / ks_o, lw=2.0, label=f"{mname} (AURC={aurc_oof:.4f})")

for ax, ttl in zip(axes, ["Holdout (n=200) Risk-Coverage", "5-Fold Nested CV OOF (n=1000) Risk-Coverage"]):
    ax.set_xlabel("Coverage (Fraction of Accepted Predictions)")
    ax.set_ylabel("Selective Risk (Error Rate Among Accepted)")
    ax.set_title(ttl)
    ax.set_xlim(0.2, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT_DIR / "risk_coverage_curves.png", dpi=150)
plt.close(fig)

print("=== 5A. Source-Calibrated Evaluation at Nominal Target Coverage = 0.80 (Holdout n=200) ===")
display(sc_all[sc_all["target_coverage"] == 0.80][
    ["model", "coverage_frac", "actual_coverage", "selective_risk_frac", "selective_risk", "missed_error_frac", "missed_error_rate", "silent_failure_frac"]
].sort_values("selective_risk"))

print("=== 5B. Retrospective Genuinely Matched Coverage = 0.80 (OOF n=1000) ===")
display(retro_oof_all[retro_oof_all["target_coverage"] == 0.80][
    ["model", "coverage_frac", "tie_count_at_boundary", "selective_risk_tie_avg", "missed_error_rate_tie_avg", "silent_failure_rate_tie_avg"]
].sort_values("selective_risk_tie_avg"))
"""),
        _md("""
## 6. Paired Bootstrap Comparisons vs. Probability Margin (`Simple_gb_prob_margin`)

Compares every trained model and `Simple_bb_verbal_conf` against `Simple_gb_prob_margin` on identical held-out predictions (`B=2000`, `seed=42`) across BOTH 5-Fold Nested CV OOF (`n=1000`) and Holdout (`n=200`).
**CI Limitations:** OOF CIs treat the 1,000 pooled out-of-fold predictions as identically distributed despite cross-fold training overlap; Holdout CIs reflect only `n_pos=35` error cases (`n=200`), limiting statistical power.
"""),
        _code("""
pb_rows = []
comp_models = ["Simple_bb_verbal_conf", "DiscreteNBC", "TAN_BBN", "LinearSVM", "RBF_SVM"]
base_name = "Simple_gb_prob_margin"

oof_base = oof_primary_df[f"{base_name}__score"].to_numpy(dtype=np.float64)
y_ho = holdout["details"][base_name]["y_te"]
ho_base = holdout["details"][base_name]["score_te"]

for mname in comp_models:
    res_oof = paired_bootstrap_comparison(
        y, oof_primary_df[f"{mname}__score"].to_numpy(dtype=np.float64), oof_base, n_bootstraps=2000, seed=42
    )
    res_oof.update({"evaluation_set": "5fold_nested_cv_oof_n1000", "model": mname, "baseline": base_name})
    pb_rows.append(res_oof)

    res_ho = paired_bootstrap_comparison(
        y_ho, holdout["details"][mname]["score_te"], ho_base, n_bootstraps=2000, seed=42
    )
    res_ho.update({"evaluation_set": "holdout_n200", "model": mname, "baseline": base_name})
    pb_rows.append(res_ho)

pb_df = pd.DataFrame(pb_rows)
pb_df.to_csv(OUT_DIR / "paired_bootstrap_vs_margin.csv", index=False)
display(pb_df[[
    "evaluation_set", "model", "delta_auroc", "delta_auroc_ci95_lo", "delta_auroc_ci95_hi", "delta_auroc_p_two_sided",
    "delta_aurc", "delta_aurc_ci95_lo", "delta_aurc_ci95_hi", "delta_sr80", "delta_sr80_p_two_sided",
]])

# Forest plot of ΔAUROC (OOF n=1000 and Holdout n=200)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
for ax, ev, ttl in zip(
    axes,
    ("5fold_nested_cv_oof_n1000", "holdout_n200"),
    ("Paired Bootstrap ΔAUROC vs Margin (OOF n=1000)", "Paired Bootstrap ΔAUROC vs Margin (Holdout n=200)"),
):
    sub = pb_df[pb_df["evaluation_set"] == ev].reset_index(drop=True)
    y_pos = np.arange(len(sub))
    x_val = sub["delta_auroc"].to_numpy()
    err_lo = x_val - sub["delta_auroc_ci95_lo"].to_numpy()
    err_hi = sub["delta_auroc_ci95_hi"].to_numpy() - x_val
    ax.errorbar(x_val, y_pos, xerr=[err_lo, err_hi], fmt="o", color="#2b6cb0", ecolor="#2d3748", capsize=4, lw=1.8)
    ax.axvline(0.0, ls="--", color="#c53030", lw=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["model"])
    ax.set_xlabel("ΔAUROC = Model − Simple_gb_prob_margin")
    ax.set_title(ttl)
    ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT_DIR / "paired_bootstrap_vs_margin.png", dpi=150)
plt.close(fig)
"""),
        _md("## 7. Reproducibility Manifest"),
        _code("""
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

dev_summary = json.loads((ROOT / "outputs" / "qwen3_4b_dev1000" / "dev_summary.json").read_text(encoding="utf-8"))
manifest = {
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "stage": "development_audit_dev1000_train_splits_only",
    "validation_and_test_splits_status": "UNTOUCHED_AND_ISOLATED",
    "llm_inference_executed_here": False,
    "llm_source_experiment": {
        "experiment_name": dev_summary.get("experiment_name"),
        "model_id": dev_summary.get("model_id"),
        "model_revision_sha": dev_summary.get("model_revision"),
        "dtype": dev_summary.get("dtype"),
        "quantization": dev_summary.get("quantization"),
        "attn_implementation": dev_summary.get("attn_implementation"),
        "n_samples": int(len(y)),
        "class_distribution": {"correct_0": int((y == 0).sum()), "incorrect_1": int((y == 1).sum())},
        "domain_counts": {str(k): int(v) for k, v in pd.Series(domains).value_counts().items()},
    },
    "environment": {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "pyarrow": pyarrow.__version__,
    },
    "random_seed": 42,
    "feature_counts": {g: int(df_g.shape[1]) for g, df_g in bundle["X_groups"].items()},
    "hyperparameter_policies": {
        "holdout_5fold_crossdomain": "inner_3fold_stratified_cv_on_training_fold_only",
        "random_subsampling_bootstrap_loo_learning_curve": {
            "policy": "a_priori_defaults_zero_heldout_tuning",
            "params": APRIORI_DEFAULT_PARAMS,
        },
    },
    "input_hashes_sha256": {
        "dev1000_targets_parquet": sha256_file(ROOT / "outputs" / "qwen3_4b_dev1000" / "targets.parquet"),
        "uncertainty_features_clean_parquet": sha256_file(
            ROOT / "outputs" / "uncertainty_pr" / "01_data" / "uncertainty_features_clean.parquet"
        ),
    },
}
manifest_path = ROOT / "outputs" / "uncertainty_pr" / "reproducibility_manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"Saved manifest -> {manifest_path}")
print(json.dumps(manifest, indent=2))
"""),
        _md(FOOTER_MD["04_model_evaluation_and_comparison.ipynb"]),
    ])


def save_and_execute(nb: nbformat.NotebookNode, path: Path, timeout: int = 600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, path)
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}})
    print(f"Executing {path.name}...")
    client.execute()
    nbformat.write(nb, path)
    print(f"Completed {path.name}.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    builders: List[Tuple[str, callable]] = [
        ("01_prepare_uncertainty_features.ipynb", build_nb01),
        ("02_statistics_and_normalization.ipynb", build_nb02),
        ("03_uncertainty_classification.ipynb", build_nb03),
        ("04_model_evaluation_and_comparison.ipynb", build_nb04),
    ]
    for fname, fn in builders:
        if args.only and fname not in args.only:
            continue
        nb = fn()
        save_and_execute(nb, NB_OUT_DIR / fname, timeout=600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
