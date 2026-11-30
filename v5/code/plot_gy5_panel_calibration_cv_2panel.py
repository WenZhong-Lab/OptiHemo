#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GY-5 panel 批次校正效果图（仅 held-out 与 independent test）。

为什么没有 fit 面板：
  GY-5 是用于估计校正因子的参考管，校正后其值在所有批次恒等于
  training reference，跨批次 CV 必然为 0；这是 in-sample 的数学恒等，
  不是泛化验证，因此不在主图中展示。

两组：
  (a) Held-out: 其余 65 根标准管，6 个训练批次
  (b) Independent test: 其余 65 根标准管，4 个独立测试批次

输出（统一放在 full A 结果目录下）：
  .../full_pipeline_roi_first_float_fullA/GY5_panel_calibration_cv/
      Fig_GY5_panel_calibration_cv.{pdf,png}
      GY5_panel_calibration_cv_stats.csv
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import ttest_rel

CUR = os.path.dirname(os.path.abspath(__file__))
os.chdir(CUR)
sys.path.insert(0, CUR)

import plot_style as ps  # noqa: E402

ps.setup_jtm()
plt.rcParams.update({
    "font.size": 6.5,
    "axes.labelsize": 6.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
})

PATCH = os.path.join(CUR, "model_v5", "calib_level_selection", "patch_means.csv")
OUT_DIR = os.path.join(
    CUR, "model_v5", "calib_level_selection", "merged6_stage2",
    "weight_combo_eval", "full_pipeline_roi_first_float_fullA",
    "GY5_panel_calibration_cv")
os.makedirs(OUT_DIR, exist_ok=True)

CHANNELS = ["B_mean", "G_mean", "R_mean"]
CH_LABEL = {"B_mean": "B", "G_mean": "G", "R_mean": "R"}
CH_RAW = {"R": "#f4a582", "G": "#a6dba0", "B": "#92c5de"}
CH_CORR = {"R": "#d73027", "G": "#1a9850", "B": "#4575b4"}
GY = ("GY", 5.0)


def cv_percent(x):
    return x.std(axis=1, ddof=0) / x.mean(axis=1) * 100.0


def choose_step(ymax, target=4.0):
    for s in (10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001):
        if ymax / s >= target:
            return s
    return ymax / target


def main():
    patch = pd.read_csv(PATCH)
    train = patch.loc[patch.splitData == "train_set", "BatchID"].drop_duplicates().tolist()
    test = patch.loc[patch.splitData != "train_set", "BatchID"].drop_duplicates().tolist()
    if len(train) != 6:
        raise SystemExit(f"expected 6 training batches, got {len(train)}")
    if len(test) != 4:
        raise SystemExit(f"expected 4 test batches, got {len(test)}")

    data = {}
    for ch in CHANNELS:
        piv = patch.pivot_table(index=["hue", "level"], columns="BatchID",
                                values=ch)
        ref = piv.loc[GY, train].mean()
        factors = {b: ref / piv.loc[GY, b] for b in train + test}

        hold = piv.drop(index=GY)
        hold_raw = cv_percent(hold[train])
        hold_corr = cv_percent(hold[train].mul(
            [factors[b] for b in train], axis=1))

        te = piv.drop(index=GY)
        test_raw = cv_percent(te[test])
        test_corr = cv_percent(te[test].mul(
            [factors[b] for b in test], axis=1))

        data[ch] = dict(hold_raw=hold_raw.values, hold_corr=hold_corr.values,
                        test_raw=test_raw.values, test_corr=test_corr.values)

    rows = []
    for ch in CHANNELS:
        d = data[ch]
        for group, raw, corr in [
            ("held-out_train", d["hold_raw"], d["hold_corr"]),
            ("independent_test", d["test_raw"], d["test_corr"]),
        ]:
            raw_mean = float(np.mean(raw))
            corr_mean = float(np.mean(corr))
            rows.append(dict(
                group=group, channel=CH_LABEL[ch], n=len(raw),
                cv_raw_mean=raw_mean, cv_corr_mean=corr_mean,
                reduction_pct=(raw_mean - corr_mean) / raw_mean * 100.0,
                p_value=float(ttest_rel(raw, corr).pvalue),
            ))
    stats = pd.DataFrame(rows)
    stats.to_csv(os.path.join(OUT_DIR, "GY5_panel_calibration_cv_stats.csv"),
                 index=False)
    print(stats.to_string(index=False, float_format=lambda x: f"{x:.6g}"))

    fig, axes = plt.subplots(1, 2, figsize=(ps.DOUBLE_COL_IN[0], 3.15))
    plt.subplots_adjust(wspace=0.38, bottom=0.23, top=0.83)

    x_pair = {"B_mean": 0.0, "G_mean": 3.0, "R_mean": 6.0}
    dx_raw, dx_corr = -0.32, 0.32
    width = 0.52

    def draw_violin(ax, vals, pos, color, alpha=0.62):
        vp = ax.violinplot(vals, positions=[pos], widths=width,
                           showmeans=False, showextrema=False, points=100)
        for body in vp["bodies"]:
            body.set_facecolor(color)
            body.set_alpha(alpha)
            body.set_edgecolor("none")
        ax.scatter(pos + np.random.RandomState(42).uniform(-0.07, 0.07, len(vals)),
                   vals, s=5, color="#555555", alpha=0.75,
                   edgecolors="none", zorder=3)

    for ax, key_raw, key_corr, title in [
        (axes[0], "hold_raw", "hold_corr",
         "Held-out: 65 tubes\n6 training batches"),
        (axes[1], "test_raw", "test_corr",
         "Independent test: 65 tubes\n4 test batches"),
    ]:
        ymax = max(np.max(data[ch][key_raw]) for ch in CHANNELS)
        for ch in CHANNELS:
            lab = CH_LABEL[ch]
            raw = data[ch][key_raw]
            corr = data[ch][key_corr]
            pos = x_pair[ch]
            draw_violin(ax, raw, pos + dx_raw, CH_RAW[lab])
            draw_violin(ax, corr, pos + dx_corr, CH_CORR[lab])

            red = (raw.mean() - corr.mean()) / raw.mean() * 100.0
            p = ttest_rel(raw, corr).pvalue
            pstr = "p<0.001" if p < 0.001 else f"p={p:.3f}"
            y = ymax * 1.10
            ax.plot([pos + dx_raw, pos + dx_raw, pos + dx_corr, pos + dx_corr],
                    [y * 0.97, y, y, y * 0.97], color="#555555", lw=0.7,
                    clip_on=False)
            ax.text(pos, y * 1.015, f"↓{red:.1f}%", ha="center", va="bottom",
                    fontsize=6.5, fontweight="bold", color="#222222")
            ax.text(pos, y * 1.075, pstr, ha="center", va="bottom",
                    fontsize=6.5, color="#333333")

        ytop = ymax * 1.30
        ax.set_ylim(0, ytop)
        ax.set_xticks([x_pair[ch] for ch in CHANNELS])
        ax.set_xticklabels([CH_LABEL[ch] for ch in CHANNELS], fontweight="bold")
        ax.set_xlim(-1.8, 7.8)
        ax.set_ylabel("Cross-batch CV (%)")
        ax.set_title(title, fontweight="bold", fontsize=7, pad=8)
        ax.grid(True, axis="y", alpha=0.2)
        step = choose_step(ytop)
        ax.set_yticks(np.arange(0, ytop + 1e-9, step))

    handles = []
    for label in ["R", "G", "B"]:
        handles.append(Patch(facecolor=CH_RAW[label], alpha=0.62,
                             label=f"{label} raw"))
        handles.append(Patch(facecolor=CH_CORR[label], alpha=0.62,
                             label=f"{label} corrected"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.005), columnspacing=1.3,
               handletextpad=0.5, fontsize=6.5)
    fig.suptitle("Batch-correction performance of the GY-5 reference panel",
                 fontsize=7, fontweight="bold", y=0.98)

    out_pdf = os.path.join(OUT_DIR, "Fig_GY5_panel_calibration_cv.pdf")
    out_png = os.path.join(OUT_DIR, "Fig_GY5_panel_calibration_cv.png")
    fig.savefig(out_pdf, dpi=ps.DPI_PDF, bbox_inches="tight", facecolor="white")
    fig.savefig(out_png, dpi=ps.DPI_PNG, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_pdf)
    print("Saved:", out_png)
    print("Saved:", os.path.join(OUT_DIR, "GY5_panel_calibration_cv_stats.csv"))


if __name__ == "__main__":
    main()
