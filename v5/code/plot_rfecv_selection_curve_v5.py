#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fig5: RFECV feature-selection curve + 43-feature importance ranking (V5).

Data:
  model_v5/calib_level_selection/merged6_roi_first_float/k1_r02/features_float.csv
  182 training images, GY-5 panel, batch-corrected, 43 features.

RFECV:
  StandardScaler + ElasticNet(alpha=0.1, l1_ratio=0.8, max_iter=50,000)
  Stratified 5-fold CV, R² scoring, min_features_to_select=5, seed=42.

Output (full A results directory):
  Fig5_rfecv_selection_curve.png / .pdf
  Fig5_rfecv_selection_curve_data.csv
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import gridspec
from matplotlib.patches import Patch
from sklearn.feature_selection import RFECV
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CUR = os.path.dirname(os.path.abspath(__file__))
os.chdir(CUR)
sys.path.insert(0, CUR)

import plot_style as ps  # noqa: E402

ps.setup_jtm()
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8,
                     "legend.fontsize": 8})

FULLA = os.path.join(
    "model_v5", "calib_level_selection", "merged6_stage2",
    "weight_combo_eval", "full_pipeline_roi_first_float_fullA")
FEATURES = os.path.join(
    "model_v5", "calib_level_selection", "merged6_roi_first_float",
    "k1_r02", "features_float.csv")
OUT_PNG = os.path.join(FULLA, "Fig5_rfecv_selection_curve.png")
OUT_PDF = os.path.join(FULLA, "Fig5_rfecv_selection_curve.pdf")
OUT_CSV = os.path.join(FULLA, "Fig5_rfecv_selection_curve_data.csv")

RANDOM_SEED = 42
MIN_FEATURES = 5
CONC_BINS = [-np.inf, 50, 150, 400, 700, np.inf]
C_CURVE = "#307e34"
C_OPT = "#e35006"
C_DISC = "#c9c9c9"


def main():
    df = pd.read_csv(FEATURES, sep="\t")
    split = pd.read_csv("splitdata_formodel.txt", sep="\t")
    train_batches = set(split.query("splitData=='train_set'")["BatchID-lab"])
    tr = df[df.BatchID.isin(train_batches)].reset_index(drop=True)

    meta = ["SampleName", "BatchID", "Concentration"]
    feature_names = [c for c in tr.columns if c not in meta]
    n_total = len(feature_names)
    X = tr[feature_names].values.astype(float)
    y = tr["Concentration"].values.astype(float)
    bins = pd.cut(y, bins=CONC_BINS, labels=False)
    cv = list(StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)
              .split(X, bins))

    est = Pipeline([
        ("sc", StandardScaler()),
        ("m", ElasticNet(alpha=0.1, l1_ratio=0.8, max_iter=50000)),
    ])
    sel = RFECV(estimator=est, cv=cv, scoring="r2",
                min_features_to_select=MIN_FEATURES, step=1,
                n_jobs=12, importance_getter="named_steps.m.coef_")
    sel.fit(X, y)
    opt_n = int(sel.n_features_)
    scores_mean = sel.cv_results_["mean_test_score"]
    scores_std = sel.cv_results_["std_test_score"]
    n_feats = np.arange(MIN_FEATURES, n_total + 1)
    opt_idx = opt_n - MIN_FEATURES
    opt_score = float(scores_mean[opt_idx])

    pd.DataFrame({
        "n_features": n_feats,
        "cv_r2_mean": scores_mean,
        "cv_r2_std": scores_std,
        "selected": n_feats == opt_n,
    }).to_csv(OUT_CSV, index=False)
    print(f"train: {len(tr)} images, {n_total} features")
    print(f"selected: {opt_n} features; peak CV R²={opt_score:.4f}")

    fig = plt.figure(figsize=(ps.DOUBLE_COL_IN[0] - 0.095, 8.76))
    gs = gridspec.GridSpec(2, 1, height_ratios=[0.70, 2.15], hspace=0.24)
    ax = fig.add_subplot(gs[0])
    axR = fig.add_subplot(gs[1])

    x_rev = n_feats[::-1]
    m_rev = scores_mean[::-1]
    s_rev = scores_std[::-1]
    ax.fill_between(x_rev, m_rev - s_rev, m_rev + s_rev,
                    alpha=0.2, color=C_CURVE, label="±1 std (5-fold CV)")
    ax.plot(x_rev, m_rev, "o-", color=C_CURVE, linewidth=1.2,
            markersize=3.5, label="CV R² (mean)")
    ax.axvline(opt_n, color=C_OPT, linestyle="--", linewidth=1.0,
               alpha=0.75, label=f"Optimal: {opt_n} features")
    ax.plot(opt_n, opt_score, "D", color=C_OPT, markersize=8, zorder=5,
            markeredgecolor="white", markeredgewidth=1.0)
    ax.annotate(f"{opt_n} features\nR² = {opt_score:.4f}",
                xy=(opt_n, opt_score),
                xytext=(opt_n + 6, opt_score + 0.012),
                fontsize=8, fontweight="bold", color=C_OPT,
                arrowprops=dict(arrowstyle="->", color=C_OPT, lw=0.8))

    ylo = m_rev.min() - s_rev.max() - 0.018
    yhi = m_rev.max() + s_rev.max() + 0.008
    ax.set_ylim(ylo, yhi)
    ax.set_xlim(MIN_FEATURES - 0.5, n_total + 0.5)
    ax.invert_xaxis()
    ax.xaxis.set_major_locator(mticker.MultipleLocator(5))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(1))
    ax.set_xlabel("Number of features selected")
    ax.set_ylabel("5-fold CV R² (ElasticNet)")
    ax.set_title("RFECV Feature Selection Process\n"
                 f"({len(tr)} images, {n_total} features)",
                 fontsize=9, fontweight="bold", linespacing=1.4)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.95,
              labelspacing=0.35, borderpad=0.35, handlelength=1.3)
    ax.grid(True, alpha=0.3)

    scaler = StandardScaler()
    enet_all = ElasticNet(alpha=0.1, l1_ratio=0.8, max_iter=50000)
    enet_all.fit(scaler.fit_transform(X), y)
    coef_all = np.abs(enet_all.coef_)
    order = np.argsort(-coef_all)

    ys = np.arange(n_total)[::-1]
    colors, labels, weights = [], [], []
    bar_max = coef_all.max()
    for i, fi in enumerate(order):
        retained = bool(sel.support_[fi])
        colors.append("#d62728" if retained else C_DISC)
        labels.append(feature_names[fi])
        weights.append(coef_all[fi])
    axR.barh(ys, weights, height=0.7, color=colors, alpha=0.9,
             edgecolor="none")
    axR.set_yticks(ys)
    axR.set_yticklabels(labels, fontsize=8, fontfamily="monospace")
    for tick, fi in zip(axR.get_yticklabels(), order):
        tick.set_fontweight("bold" if sel.support_[fi] else "normal")
        tick.set_color("#333333" if sel.support_[fi] else "#999999")
    axR.tick_params(axis="y", length=0)
    axR.set_xlim(0, bar_max * 1.10)
    axR.set_xlabel("Absolute ElasticNet coefficient")
    axR.set_title(f"Feature Importance Ranking ({n_total} features)",
                  fontsize=9, fontweight="bold")
    axR.grid(axis="x", alpha=0.3)
    n_ret = int(sel.support_.sum())
    axR.legend(handles=[
        Patch(facecolor="#d62728", label=f"Retained (n = {n_ret})"),
        Patch(facecolor=C_DISC, label=f"Eliminated (n = {n_total - n_ret})"),
    ], loc="lower right", fontsize=8, framealpha=0.9)

    gs.tight_layout(fig, pad=0.55)

    fig.canvas.draw()
    inv = fig.dpi_scale_trans.inverted()
    fw, fh = fig.get_size_inches()
    for a_axes, letter in ((ax, "a"), (axR, "b")):
        bb = a_axes.get_window_extent(fig.canvas.get_renderer()).transformed(inv)
        fig.text(bb.x0 / fw, (bb.y1 + 0.04) / fh, letter,
                 fontsize=12, fontweight="bold", va="bottom", ha="left")

    fig.savefig(OUT_PNG, dpi=ps.DPI_PNG, bbox_inches="tight",
                facecolor="white")
    fig.savefig(OUT_PDF, dpi=ps.DPI_PDF, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print("Saved:", OUT_PNG)
    print("Saved:", OUT_PDF)
    print("Saved:", OUT_CSV)


if __name__ == "__main__":
    main()
