#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FigS1: 43 color features vs CFHb concentration, current V5 data.

Data:
  model_v5/calib_level_selection/merged6_roi_first_float/k1_r02/features_float.csv
  526 images (182 training + 344 independent test), GY-5 panel, batch-corrected.

Output (under the full A results directory):
  FigS1_features_vs_concentration_all_samples.pdf
  FigS1_features_correlation_all_samples.csv

Layout: A4 portrait, 3 panels per row, sorted by Pearson r (positive to negative).
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

CUR = os.path.dirname(os.path.abspath(__file__))
os.chdir(CUR)
sys.path.insert(0, CUR)

import plot_style as ps  # noqa: E402

ps.setup_jtm()
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8})

FULLA = os.path.join(
    "model_v5", "calib_level_selection", "merged6_stage2",
    "weight_combo_eval", "full_pipeline_roi_first_float_fullA")
FEATURES = os.path.join(
    "model_v5", "calib_level_selection", "merged6_roi_first_float",
    "k1_r02", "features_float.csv")
OUT_PDF = os.path.join(FULLA, "FigS1_features_vs_concentration_all_samples.pdf")
OUT_CSV = os.path.join(FULLA, "FigS1_features_correlation_all_samples.csv")

FEATURE_KEYS = [
    "rg_ratio_median", "rgb_g_std", "yellow_component", "cmyk_m",
    "hsv_h_median", "CIECAM02_h_cam", "yuv_y", "yuv_u", "rgb_g_median",
    "hsv_s_median", "cmyk_y", "Lab_L_median", "CIECAM02_J", "rgb_b_std",
    "orange_intensity", "rgb_b_median", "Lab_b_median", "hsv_s_skew",
    "cmyk_k", "hsv_v_median", "rgb_r_median", "rgb_b_skew", "CIECAM02_M",
    "rgb_r_skew", "hsv_v_skew", "Lab_L_std", "rgb_g_skew", "Lab_b_skew",
    "Lab_a_std", "Lab_b_std", "hsv_h_skew", "Lab_a_skew", "hsv_h_std",
    "yuv_v", "bg_ratio_median", "hsv_s_std", "saturation", "rb_ratio_median",
    "Lab_a_median", "Lab_L_skew", "rgb_r_std", "hsv_v_std", "cmyk_c",
]

PAGE_W, PAGE_H = 8.27, 11.69
NCOL, NROW = 3, 5


def p_str(p):
    if np.isnan(p):
        return "p = n/a"
    if p < 1e-4:
        return "p < 0.0001"
    if p < 1e-3:
        return "p < 0.001"
    return f"p = {p:.3f}"


def main():
    feat = pd.read_csv(FEATURES, sep="\t")
    conc = feat["Concentration"].values.astype(float)

    rows = []
    for f in FEATURE_KEYS:
        v = feat[f].values.astype(float)
        r, p = (np.nan, np.nan) if np.nanstd(v) == 0 else stats.pearsonr(v, conc)
        rows.append({"feature": f, "r": r, "p": p})
    df = pd.DataFrame(rows).sort_values("r", ascending=False,
                                       na_position="last").reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)

    n_per = NCOL * NROW
    npages = int(np.ceil(len(df) / n_per))
    with PdfPages(OUT_PDF) as pdf:
        for pg in range(npages):
            sub = df.iloc[pg * n_per:(pg + 1) * n_per]
            fig = plt.figure(figsize=(PAGE_W, PAGE_H), facecolor="white")
            axes = fig.subplots(NROW, NCOL).ravel()
            for i, ax in enumerate(axes):
                if i >= len(sub):
                    ax.axis("off")
                    continue
                row = sub.iloc[i]
                f, r, p = row["feature"], row["r"], row["p"]
                v = feat[f].values.astype(float)
                m = np.isfinite(v)
                ax.scatter(conc[m], v[m], s=6, color="#000000", alpha=0.5,
                           edgecolors="none")
                if m.sum() > 40:
                    sm = lowess(v[m], conc[m], frac=0.30, it=3)
                    ax.plot(sm[:, 0], sm[:, 1], color="#d62728", lw=1.0)
                ax.set_title(f, fontsize=8.5, fontweight="bold", pad=3)
                ax.text(0.03, 0.97, f"r = {r:.3f}\n{p_str(p)}",
                        transform=ax.transAxes, va="top", ha="left",
                        fontsize=8, linespacing=1.5,
                        bbox=dict(boxstyle="round,pad=0.25", fc="white",
                                  ec="none", alpha=0.85))
                ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.set_xlim(0, 1150)
                ax.grid(True, color="#c9c9c9", alpha=0.5, lw=0.4)
                for s in ax.spines.values():
                    s.set_color("#888888")
                if (i // NCOL) == NROW - 1:
                    ax.set_xlabel("CFHb concentration (mg/dL)", fontsize=8)
            fig.text(0.5, 0.985,
                     "Color features vs CFHb concentration "
                     "(n = 526, GY-5 panel, batch-corrected)",
                     ha="center", va="top", fontsize=10, fontweight="bold")
            fig.text(0.5, 0.965, "Sorted by Pearson r",
                     ha="center", va="top", fontsize=8)
            fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.04,
                                wspace=0.28, hspace=0.42)
            pdf.savefig(fig)
            plt.close(fig)

    df[["rank", "feature", "r", "p"]].to_csv(OUT_CSV, index=False)
    print(f"Saved: {OUT_PDF} ({npages} pages)")
    print(f"Saved: {OUT_CSV}")
    print("\nTop 8 by Pearson r:")
    for row in df.head(8).itertuples():
        print(f"  #{row.rank:2d} {row.feature:20s} r = {row.r:+.3f}  {p_str(row.p)}")


if __name__ == "__main__":
    main()
