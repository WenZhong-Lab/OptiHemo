#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fig.6 prediction scatter (V5, final model k1_r02 × w100_20).

(a) Nested cross-validation predictions on the 182 training images.
(b)-(e) Independent test predictions under four illumination conditions
        (86 images each; 344 total).

Predictions are clipped at the maximum training concentration (1108.51 mg/dL)
for plotting and metrics, matching Table S5.

Output (full A results directory):
  Fig6_prediction_scatter.png / .pdf
  Fig6_prediction_scatter_metrics.csv
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy import stats
from sklearn.metrics import r2_score

CUR = os.path.dirname(os.path.abspath(__file__))
os.chdir(CUR)
sys.path.insert(0, CUR)

import plot_style as ps  # noqa: E402

ps.setup_jtm()
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8})

FULLA = os.path.join(
    "model_v5", "calib_level_selection", "merged6_stage2",
    "weight_combo_eval", "full_pipeline_roi_first_float_fullA")
RUN = os.path.join(FULLA, "k1_r02", "w100_20")
OUT_PNG = os.path.join(FULLA, "Fig6_prediction_scatter.png")
OUT_PDF = os.path.join(FULLA, "Fig6_prediction_scatter.pdf")
OUT_CSV = os.path.join(FULLA, "Fig6_prediction_scatter_metrics.csv")

CAP = 1108.51
C_POINT = "#000000"
C_FIT = "#d62728"
C_REF = "#999999"

FW = ps.DOUBLE_COL_IN[0]
S = 1.72
DOT_R = 1.45

LIGHTS = [
    ("batch-2025-12-03-04_bgl1100", "bgl1100 (standard)"),
    ("batch-2025-12-03-04_bgl1100_Baffle", "bgl1100_Baffle (baffle)"),
    ("batch-2025-12-03-04_bgl1050", "bgl1050 (dim)"),
    ("batch-2025-12-03-04_bgl1120", "bgl1120 (bright)"),
]


def metrics(true, pred):
    true = np.asarray(true, float)
    pred = np.asarray(pred, float)
    return (float(np.sqrt(np.mean((pred - true) ** 2))),
            float(r2_score(true, pred)))


def panel(ax, true, pred):
    s = (np.pi / 4) * (DOT_R * S) ** 2
    ax.scatter(true, pred, s=s, color=C_POINT, alpha=0.55,
               edgecolors="none", zorder=3)
    k, b, _, _, _ = stats.linregress(true, pred)
    lim_max = max(true.max(), pred.max()) * 1.05
    xs = np.linspace(0, lim_max, 50)
    ax.plot(xs, k * xs + b, color=C_FIT, lw=0.9, zorder=4)
    ax.plot([0, lim_max], [0, lim_max], "--", color=C_REF, lw=0.7, zorder=2)
    rmse, r2 = metrics(true, pred)
    ax.text(0.03, 0.97, f"RMSE = {rmse:.1f}\nR² = {r2:.4f}\nn = {len(true)}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8,
            linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none",
                      alpha=0.9))
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.grid(True, alpha=0.2, zorder=0)
    return rmse, r2


# Layout (inches, origin bottom-left)
XL = 0.03
YLBL_W = 0.20
TICK_W = 0.30
X_AX_A = XL + YLBL_W + TICK_W + 0.03
X_GRID = X_AX_A + S + 0.12
COL_W = S + TICK_W + 0.05
AX2_BOT = 0.46
BAND_H = 0.42
TICK_H = 0.22
AX1_BOT = AX2_BOT + S + BAND_H + TICK_H + 0.04
TOP_PAD = 0.04
H = AX1_BOT + S + BAND_H + TOP_PAD

fig = plt.figure(figsize=(FW, H))


def fx(x):
    return x / FW


def fy(y):
    return y / H


def add_ax(x, y):
    return fig.add_axes([fx(x), fy(y), fx(S), fy(S)])


def head(ax_x0, y_band_bot, letter, title, col_left):
    fig.text(fx(col_left), fy(y_band_bot + BAND_H - 0.17), letter,
             fontsize=11, fontweight="bold", va="bottom", ha="left")
    fig.text(fx(ax_x0 + S / 2), fy(y_band_bot + 0.10), title,
             fontsize=8.5, fontweight="bold", va="bottom", ha="center")


def load_pred(path):
    df = pd.read_csv(path)
    true = df["true"].values.astype(float)
    pred = np.clip(df["pred_cal"].values.astype(float), 0, CAP)
    return df, true, pred


# (a) Nested CV
nested, t_a, p_a = load_pred(os.path.join(RUN, "nested_pred.csv"))
ax_a = add_ax(X_AX_A, AX1_BOT)
rmse_a, r2_a = panel(ax_a, t_a, p_a)
ax_a.set_xlabel("True concentration (mg/dL)")
ax_a.set_ylabel("Predicted concentration (mg/dL)")
head(X_AX_A, AX1_BOT + S, "a", "Nested cross-validation (n=182)", XL + 0.02)

rows = [["Nested CV", 182, rmse_a, r2_a]]

# (b)-(e) four test conditions
test, _, _ = load_pred(os.path.join(RUN, "test_pred.csv"))
for k, (batch, light) in enumerate(LIGHTS):
    g = test[test.BatchID == batch]
    t = g["true"].values.astype(float)
    p = np.clip(g["pred_cal"].values.astype(float), 0, CAP)
    col = k % 2
    row = 1 if k < 2 else 0
    letter = chr(ord("b") + k)
    col_left = X_GRID + col * COL_W
    ax_x = col_left + TICK_W + 0.02
    y_ax = AX1_BOT if row else AX2_BOT
    ax = add_ax(ax_x, y_ax)
    rmse, r2 = panel(ax, t, p)
    head(ax_x, y_ax + S, letter, f"{light} (n={len(t)})", col_left + 0.02)
    if col == 0:
        ax.set_ylabel("Predicted concentration (mg/dL)")
    if row == 0:
        ax.set_xlabel("True concentration (mg/dL)")
    rows.append([light, len(t), rmse, r2])

fig.savefig(OUT_PNG, dpi=ps.DPI_PNG, facecolor="white")
fig.savefig(OUT_PDF, facecolor="white")
plt.close()

pd.DataFrame(rows, columns=["Group", "n", "RMSE", "R2"]).to_csv(
    OUT_CSV, index=False)
print(f"Saved: {OUT_PNG}")
print(f"Saved: {OUT_PDF}")
print(f"Saved: {OUT_CSV}")
print(pd.DataFrame(rows, columns=["Group", "n", "RMSE", "R2"]).to_string(
    index=False, float_format=lambda x: f"{x:.4f}"))
