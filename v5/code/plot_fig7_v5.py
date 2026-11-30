#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fig.7 hemolysis classification (V5 final model k1_r02 × w100_20).

(a) Nested CV confusion matrix (n=182)
(b) Independent test confusion matrix (n=344)
(c) Nested CV accuracy by true concentration band
(d) Independent test accuracy by true concentration band

Output (full A results directory):
  Fig7_hemolysis_classification.png / .pdf
  Fig7_hemolysis_classification_metrics.csv
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

CUR = os.path.dirname(os.path.abspath(__file__))
os.chdir(CUR)
sys.path.insert(0, CUR)

import plot_style as ps  # noqa: E402

ps.setup_jtm()
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8})

FULLA = os.path.join(
    "model_v5", "calib_level_selection", "merged6_stage2",
    "weight_combo_eval", "full_pipeline_roi_first_float_fullA")
RUN = os.path.join(FULLA, "k1_r02", "w100_20")
OUT_PNG = os.path.join(FULLA, "Fig7_hemolysis_classification.png")
OUT_PDF = os.path.join(FULLA, "Fig7_hemolysis_classification.pdf")
OUT_CSV = os.path.join(FULLA, "Fig7_hemolysis_classification_metrics.csv")

THR = 50.0
BINS = [(0, 100, "≤100"), (100, 300, "100–300"), (300, 1e9, ">300")]
C_ACC = "#4C72B0"

FW = ps.DOUBLE_COL_IN[0]
X_L = 0.06
X_GAP = 0.28
COL_W = (FW - 2 * X_L - X_GAP) / 2
AX_CM_L = 1.05
AX_BAR_L = 0.60
R1_AX = 2.10
R2_AX_H = 1.95
TITLE_H = 0.60
UNDER_H = 0.42
TOP_PAD, BOT_PAD, ROW_GAP = 0.05, 0.08, 0.24
H = (TOP_PAD + TITLE_H + R1_AX + UNDER_H + ROW_GAP
     + TITLE_H + R2_AX_H + UNDER_H + BOT_PAD)

fig = plt.figure(figsize=(FW, H))


def fx(x_in):
    return x_in / FW


def fy(y_in):
    return y_in / H


def box_x(col):
    return X_L + col * (COL_W + X_GAP)


def letter(col, row_top_y, ch):
    fig.text(fx(box_x(col) + 0.02), fy(row_top_y - 0.16), ch,
             fontsize=12, fontweight="bold", va="bottom", ha="left")


def dataset_title(col, row_top_y, text, second=None):
    fig.text(fx(box_x(col) + COL_W / 2), fy(row_top_y - 0.30), text,
             fontsize=9, fontweight="bold", va="center", ha="center")
    if second:
        fig.text(fx(box_x(col) + COL_W / 2), fy(row_top_y - 0.47), second,
                 fontsize=8, va="center", ha="center")


def draw_cm(col, row_top_y, t, p, letter_ch, label, acc):
    x_ax = box_x(col) + AX_CM_L
    y_ax = row_top_y - TOP_PAD - TITLE_H - R1_AX
    ax = fig.add_axes([fx(x_ax), fy(y_ax), fx(R1_AX), fy(R1_AX)])
    tb = (t > THR).astype(int)
    pb = (p > THR).astype(int)
    cm = confusion_matrix(tb, pb)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Non-hemolyzed", "Hemolyzed"])
    ax.set_yticklabels(["Non-hemolyzed", "Hemolyzed"])
    ax.set_xlabel("Predicted hemolysis (>50 mg/dL)")
    ax.set_ylabel("True hemolysis")
    ax.tick_params(length=0)
    for i in range(2):
        for j in range(2):
            c = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    fontsize=15, fontweight="bold", color=c)
    letter(col, row_top_y, letter_ch)
    dataset_title(col, row_top_y, f"{label} (n={len(t)})",
                  f"Accuracy = {acc:.1%}")


def draw_bars(col, row_top_y, t, p, letter_ch, label):
    x_ax = box_x(col) + AX_BAR_L
    ax_w = COL_W - AX_BAR_L - 0.10
    y_ax = row_top_y - TOP_PAD - TITLE_H - R2_AX_H
    ax = fig.add_axes([fx(x_ax), fy(y_ax), fx(ax_w), fy(R2_AX_H)])
    rows = []
    for lo, hi, name in BINS:
        m = (t > lo) & (t <= hi)
        if m.sum():
            rows.append((name, ((p[m] > THR) == (t[m] > THR)).mean() * 100,
                         m.sum()))
    names = [r[0] for r in rows]
    accs = [r[1] for r in rows]
    ns = [r[2] for r in rows]
    ax.bar(range(len(names)), accs, color=C_ACC, width=0.55, alpha=0.9)
    for i, (a, n) in enumerate(zip(accs, ns)):
        ax.text(i, a + 1.0, f"{a:.1f}% (n={n})", ha="center", va="bottom",
                fontsize=8, fontweight="bold")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("True concentration band (mg/dL)")
    ax.set_ylabel("Hemolysis detection accuracy (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    letter(col, row_top_y, letter_ch)
    dataset_title(col, row_top_y, f"{label} (n={len(t)})")


def load(path):
    df = pd.read_csv(path)
    return df["true"].values.astype(float), df["pred_cal"].values.astype(float)


t_v, p_v = load(os.path.join(RUN, "nested_pred.csv"))
t_t, p_t = load(os.path.join(RUN, "test_pred.csv"))

cm_v = confusion_matrix((t_v > THR).astype(int), (p_v > THR).astype(int))
cm_t = confusion_matrix((t_t > THR).astype(int), (p_t > THR).astype(int))
acc_v = (cm_v[0, 0] + cm_v[1, 1]) / cm_v.sum()
acc_t = (cm_t[0, 0] + cm_t[1, 1]) / cm_t.sum()

row1_top = H - TOP_PAD
row2_top = row1_top - TITLE_H - R1_AX - UNDER_H - ROW_GAP

draw_cm(0, row1_top, t_v, p_v, "a", "Nested cross-validation", acc_v)
draw_cm(1, row1_top, t_t, p_t, "b", "Independent test", acc_t)
draw_bars(0, row2_top, t_v, p_v, "c", "Nested cross-validation")
draw_bars(1, row2_top, t_t, p_t, "d", "Independent test")

fig.canvas.draw()
inv = fig.dpi_scale_trans.inverted()
ax_boxes = [ax.get_window_extent(fig.canvas.get_renderer()).transformed(inv)
            for ax in fig.axes]
bad = 0
for t in fig.texts:
    bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(inv)
    for ab in ax_boxes:
        ix = min(bb.x1, ab.x1) - max(bb.x0, ab.x0)
        iy = min(bb.y1, ab.y1) - max(bb.y0, ab.y0)
        if ix > 0 and iy > 0:
            print(f"  OVERLAP text {t.get_text()!r} vs axes rect: "
                  f"{ix:.2f}x{iy:.2f} in")
            bad += 1
print("audit:", "OK - no text/axes overlap" if bad == 0 else f"{bad} overlaps")

fig.savefig(OUT_PNG, dpi=ps.DPI_PNG, facecolor="white")
fig.savefig(OUT_PDF, facecolor="white")
plt.close()

rows = []
for name, t, p in [("Nested CV", t_v, p_v), ("Independent test", t_t, p_t)]:
    cm = confusion_matrix((t > THR).astype(int), (p > THR).astype(int))
    tn, fp, fn, tp = cm.ravel()
    rows.append(dict(group=name, n=len(t), TN=int(tn), FP=int(fp),
                     FN=int(fn), TP=int(tp),
                     accuracy=(tp + tn) / len(t),
                     sensitivity=tp / (tp + fn),
                     specificity=tn / (tn + fp)))
    for lo, hi, label in BINS:
        m = (t > lo) & (t <= hi)
        if m.sum():
            rows.append(dict(group=f"{name} | {label} mg/dL", n=int(m.sum()),
                             TN=None, FP=None, FN=None, TP=None,
                             accuracy=float(((p[m] > THR) == (t[m] > THR)).mean()),
                             sensitivity=None, specificity=None))
pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
print(f"Saved: {OUT_PNG}")
print(f"Saved: {OUT_PDF}")
print(f"Saved: {OUT_CSV}")
print(pd.DataFrame(rows).to_string(index=False,
                                  float_format=lambda x: f"{x:.4f}"))
