#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build SupplementaryMaterial_Table__V5.xlsx from the current V5 data.

Sheets follow the supplementary table layout:
  Table S1  sample characteristics + test predictions
  Table S2  data partitioning by batch/lighting
  Sheet1    batch-ID mapping
  Table S3  base-model LOBO performance
  Table S4  model development summary
  Table S5  nested-CV and independent-test performance
"""

import os
import re

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

CUR = os.path.dirname(os.path.abspath(__file__))
os.chdir(CUR)

FULLA = os.path.join(
    "model_v5", "calib_level_selection", "merged6_stage2",
    "weight_combo_eval", "full_pipeline_roi_first_float_fullA")
RUN = os.path.join(FULLA, "k1_r02", "w100_20")
OUT = os.path.join(FULLA, "SupplementaryMaterial_Table__V5.xlsx")

CAP = 1108.51
TITLE_FONT = Font(bold=True, size=12, color="1F1F1F")
HEADER_FILL = PatternFill("solid", fgColor="D9E2F3")
HEADER_FONT = Font(bold=True, color="1F1F1F")
SELECTED_FILL = PatternFill("solid", fgColor="FFF2CC")
THIN = Side(style="thin", color="B7B7B7")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP = Alignment(wrap_text=True, vertical="top")


def style_header(ws, row, ncol):
    for c in range(1, ncol + 1):
        cell = ws.cell(row=row, column=c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True)
        cell.border = BORDER


def style_body(ws, first_row, last_row, ncol, wrap_cols=()):
    for r in range(first_row, last_row + 1):
        for c in range(1, ncol + 1):
            cell = ws.cell(row=r, column=c)
            cell.border = BORDER
            cell.alignment = Alignment(
                vertical="center", wrap_text=(c in wrap_cols))
            cell.font = Font(size=10)


def add_title(ws, title, ncol):
    ws.cell(row=1, column=1, value=title).font = TITLE_FONT
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncol)
    ws.row_dimensions[1].height = 24


def add_notes(ws, start_row, notes, ncol):
    for i, text in enumerate(notes):
        cell = ws.cell(row=start_row + i, column=1, value=text)
        cell.font = Font(italic=True, size=9, color="595959")
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(start_row=start_row + i, start_column=1,
                       end_row=start_row + i, end_column=ncol)
        ws.row_dimensions[start_row + i].height = 32


def split_label(s):
    return {
        "train_set": "Train",
        "test_set1": "Independent test-bgl1100 (standard)",
        "test_set2": "Independent test-bgl1100_Baffle (baffle)",
        "test_set3": "Independent test-bgl1050 (dim)",
        "test_set4": "Independent test-bgl1120 (bright)",
    }[s]


def plasma_id(row):
    if row["splitData"] == "train_set":
        return row["SampleName"]
    m = re.match(r"^(.*?)_bgl\d+(?:_Baffle)?_(\d+)$", row["SampleName"])
    return f"{m.group(1)}_{m.group(2)}" if m else row["SampleName"]


def build_s1(wb, samples):
    ws = wb.active
    ws.title = "Table S1"
    ncol = 9
    add_title(ws, "Table S1. Sample characteristics, dataset allocation and "
                  "predicted results", ncol)
    headers = ["Sample Name", "Plasma Sample ID", "Batch ID", "Sample No.",
               "Concentration", "Split", "Background Light",
               "Predicted Concentration", "Hemolysis?"]
    for j, h in enumerate(headers, 1):
        ws.cell(row=3, column=j, value=h)
    style_header(ws, 3, ncol)

    for i, (_, r) in enumerate(samples.iterrows(), start=4):
        pred = r["pred_cal"]
        ws.cell(row=i, column=1, value=r["SampleName"])
        ws.cell(row=i, column=2, value=r["PlasmaID"])
        ws.cell(row=i, column=3, value=r["BatchID"])
        ws.cell(row=i, column=4, value=int(r["SampleNo"]))
        ws.cell(row=i, column=5, value=float(r["Concentration"]))
        ws.cell(row=i, column=6, value=r["SplitLabel"])
        ws.cell(row=i, column=7, value=r["BackGround"])
        ws.cell(row=i, column=8, value=(None if pd.isna(pred) else float(pred)))
        ws.cell(row=i, column=9,
                value=(None if pd.isna(pred) else ("Yes" if pred > 50 else "No")))
        ws.cell(row=i, column=5).number_format = "0.00"
        ws.cell(row=i, column=8).number_format = "0.00"

    last = 3 + len(samples)
    style_body(ws, 4, last, ncol, wrap_cols=(1, 2, 6))
    ws.freeze_panes = "A4"
    ws.auto_filter.ref = f"A3:I{last}"
    widths = {"A": 36, "B": 30, "C": 34, "D": 10, "E": 13, "F": 42,
              "G": 17, "H": 16, "I": 11}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    add_notes(ws, last + 2, [
        "Predictions are shown for independent test samples only; training samples were used for model fitting and are left blank.",
        "Predicted concentrations were clipped at the maximum training concentration (1108.51 mg/dL) for reporting and for calculation of R²/RMSE.",
        "Twenty test images from five plasma samples were excluded because concentration extraction failed; the table contains the 526 images used for modeling.",
    ], ncol)


def build_s2(wb, samples):
    ws = wb.create_sheet("Table S2")
    ncol = 6
    add_title(ws, "Table S2. Detailed data partitioning across acquisition "
                  "batches, lighting conditions, and model development phases",
              ncol)
    headers = ["Batch ID", "Background light", "Split", "Total images",
               "Used in modeling", "Split total images"]
    for j, h in enumerate(headers, 1):
        ws.cell(row=3, column=j, value=h)
    style_header(ws, 3, ncol)

    rows = []
    train = samples[samples.splitData == "train_set"]
    for b, n in train.groupby("BatchID").size().items():
        rows.append([b, "bgl1100", "Train", int(n), int(n),
                     "182 images from 6 batches (all used for training)"])
    test = samples[samples.splitData != "train_set"]
    for b, n in test.groupby("BatchID").size().items():
        split = split_label(test.loc[test.BatchID == b, "splitData"].iloc[0])
        bg = test.loc[test.BatchID == b, "BackGround"].iloc[0]
        rows.append([b, bg, split, 91, int(n),
                     "344 images from 4 illumination conditions (86 per condition); 20 images excluded"])

    start = 4
    for i, row in enumerate(rows, start=start):
        for j, v in enumerate(row, 1):
            ws.cell(row=i, column=j, value=v)
    end = start + len(rows) - 1
    style_body(ws, start, end, ncol, wrap_cols=(3, 6))

    # Merge the split-summary cells for train / test blocks
    ws.merge_cells(start_row=start, start_column=6,
                   end_row=start + 5, end_column=6)
    ws.merge_cells(start_row=start + 6, start_column=6,
                   end_row=end, end_column=6)

    total_row = end + 1
    vals = ["Total", "", "", 546, 526,
            "526 images from 268 plasma samples (182 training + 344 test)"]
    for j, v in enumerate(vals, 1):
        ws.cell(row=total_row, column=j, value=v)
    style_body(ws, total_row, total_row, ncol, wrap_cols=(6,))
    for c in range(1, ncol + 1):
        ws.cell(row=total_row, column=c).font = Font(bold=True, size=10)

    widths = {"A": 36, "B": 18, "C": 42, "D": 13, "E": 15, "F": 58}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A4"
    add_notes(ws, total_row + 2, [
        "Training batches are the six merged batch groups used for model development (182 images).",
        "The independent test set comprises four illumination conditions; each condition contains the same 86 plasma samples (86 images per condition).",
        "Twenty test images from five plasma samples were excluded due to concentration extraction failure.",
    ], ncol)


def build_sheet1(wb, samples):
    ws = wb.create_sheet("Sheet1")
    ncol = 4
    headers = ["Batch ID", "Background light", "Split", "比色液批次ID"]
    for j, h in enumerate(headers, 1):
        ws.cell(row=1, column=j, value=h)
    style_header(ws, 1, ncol)

    rows = []
    for b, g in samples.groupby("BatchID", sort=False):
        rows.append([b, g.BackGround.iloc[0], split_label(g.splitData.iloc[0]), b])
    for i, row in enumerate(rows, start=2):
        for j, v in enumerate(row, 1):
            ws.cell(row=i, column=j, value=v)
    style_body(ws, 2, 1 + len(rows), ncol, wrap_cols=(3,))
    widths = {"A": 36, "B": 18, "C": 42, "D": 36}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"


def build_s3(wb):
    ws = wb.create_sheet("Table S3")
    ncol = 7
    add_title(ws, "Table S3. Leave-one-batch-out performance of candidate "
                  "base models", ncol)
    headers = ["Model", "5-fold CV RMSE (mg/dL)", "5-fold CV R²",
               "LOBO RMSE (mg/dL)", "LOBO R²", "Rank", "Selected"]
    for j, h in enumerate(headers, 1):
        ws.cell(row=3, column=j, value=h)
    style_header(ws, 3, ncol)

    df = pd.read_csv(os.path.join(RUN, "base_model_lobo_metrics.csv"))
    name_map = {"ridge": "Ridge", "lasso": "Lasso", "elasticnet": "Elastic Net",
                "svr": "SVR", "random_forest": "Random Forest",
                "xgboost": "XGBoost", "mlp": "MLP"}
    df = df.sort_values("lobo_rmse").reset_index(drop=True)
    for i, (_, r) in enumerate(df.iterrows(), start=4):
        selected = "Yes" if i - 3 <= 3 else "No"
        vals = [name_map[r["model"]], round(r["cv_rmse"], 2),
                round(r["cv_r2"], 4), round(r["lobo_rmse"], 2),
                round(r["lobo_r2"], 4), i - 3, selected]
        for j, v in enumerate(vals, 1):
            ws.cell(row=i, column=j, value=v)
        if selected == "Yes":
            for j in range(1, ncol + 1):
                ws.cell(row=i, column=j).fill = SELECTED_FILL
    last = 3 + len(df)
    style_body(ws, 4, last, ncol)
    for r in range(4, last + 1):
        ws.cell(row=r, column=2).number_format = "0.00"
        ws.cell(row=r, column=4).number_format = "0.00"
        ws.cell(row=r, column=3).number_format = "0.0000"
        ws.cell(row=r, column=5).number_format = "0.0000"

    widths = {"A": 18, "B": 22, "C": 14, "D": 22, "E": 12, "F": 8, "G": 10}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    add_notes(ws, last + 2, [
        "Five-fold CV and LOBO metrics were computed on the 182 training images using the 25 features selected by RFECV for the final model.",
        "The sample-weighting scheme was w100_20; MLP was trained without sample weights because it does not support weighted fitting.",
        "The top three models by LOBO RMSE (Ridge, Lasso, and Elastic Net) were used as base learners in the stacking ensemble.",
    ], ncol)


def build_s4(wb):
    ws = wb.create_sheet("Table S4")
    ncol = 2
    add_title(ws, "Table S4. Model development and validation summary", ncol)
    ws.cell(row=3, column=1, value="Item")
    ws.cell(row=3, column=2, value="Specification")
    style_header(ws, 3, ncol)

    rows = [
        ("Batch correction",
         "Per-batch, per-channel multiplicative RGB correction (scale_mean) derived from the GY-5 reference tube; the reference was the mean of the six training batches."),
        ("Standard color solutions",
         "Chinese Pharmacopoeia (2020) solutions; 66 tubes (6 hues × 11 levels, 0.5–10). The GY-5 panel was selected by two-stage screening."),
        ("Feature extraction",
         "43 color features: channel statistics in RGB/HSV/CIELAB, YUV medians, CIECAM02-approximate, CMYK, channel ratios, and plasma-specific features."),
        ("Feature selection",
         "RFECV with a standardized ElasticNet estimator (α = 0.1, l1_ratio = 0.8); stratified five-fold CV; R² scoring; minimum 5 features; seed 42. Performed within each training fold."),
        ("Features retained",
         "25 of 43 in the final model; feature selection was repeated within each outer fold during nested cross-validation."),
        ("Sample weighting",
         "w100_20: samples with CFHb ≤100 mg/dL received weight 20; all other samples received weight 1; weights were normalized to a mean of 1. MLP and RFECV were unweighted."),
        ("Candidate models",
         "Ridge, Lasso, Elastic Net, SVR, random forest, XGBoost, and MLP; tuned by five-fold GridSearchCV."),
        ("Base learners",
         "Ridge, Lasso, and Elastic Net (top three by leave-one-batch-out RMSE)."),
        ("Model fusion",
         "Weighted Ridge stacking; meta-regularization parameter selected from [0.01, 0.1, 1, 2, 5, 15, 20, 25, 30]; final α = 30."),
        ("Recalibration",
         "pred_cal = clip(a × pred + b, 0, None); a = 1.047, b = −17.0; selected on inner out-of-fold predictions under an R² decrease of no more than 0.005 and sensitivity ≥0.95, maximizing specificity."),
        ("Data split",
         "526 images from 268 plasma samples: 182 training images (182 samples; 6 batches) and 344 independent test images (86 samples × 4 illumination conditions)."),
        ("Test-set design",
         "The same 86 plasma samples were imaged under four illumination conditions (86 images per condition; 344 total)."),
        ("Training performance (nested CV)",
         "n = 182; R² = 0.8567; RMSE = 90.57 mg/dL; accuracy = 0.9670; sensitivity = 0.9688; specificity = 0.9545; FN = 5."),
        ("Independent test (n = 344)",
         "Pooled across four conditions: R² = 0.8802; RMSE = 103.08 mg/dL; accuracy = 0.9651; sensitivity = 0.9893; specificity = 0.8594; FN = 3."),
        ("Hemolysis classification (50 mg/dL)",
         "Independent test: accuracy 96.51%, sensitivity 98.93%, specificity 85.94%."),
        ("Software",
         "Python 3.10; scikit-learn 1.3.0; XGBoost; NumPy; pandas."),
    ]
    for i, (k, v) in enumerate(rows, start=4):
        ws.cell(row=i, column=1, value=k).font = Font(bold=True, size=10)
        ws.cell(row=i, column=2, value=v)
    last = 3 + len(rows)
    style_body(ws, 4, last, ncol, wrap_cols=(2,))
    for r in range(4, last + 1):
        ws.cell(row=r, column=1).font = Font(bold=True, size=10)
    widths = {"A": 34, "B": 120}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    add_notes(ws, last + 2, [
        "R² and RMSE for the independent test set were calculated after clipping predictions at the maximum training concentration (1108.51 mg/dL).",
        "No internal validation set was used; nested cross-validation on the 182 training images was used for model and panel selection.",
        "The independent test set was used only for descriptive performance evaluation and was not involved in feature selection, hyperparameter optimization, calibration, or panel selection.",
    ], ncol)


def build_s5(wb, samples, pred):
    ws = wb.create_sheet("Table S5")
    ncol = 5
    add_title(ws, "Table S5. Model performance in nested cross-validation and "
                  "independent test sets", ncol)
    headers = ["Split group", "R²", "RMSE", "Hemolysis Acc", "n"]
    for j, h in enumerate(headers, 1):
        ws.cell(row=3, column=j, value=h)
    style_header(ws, 3, ncol)

    rows = [["Training nested CV", 0.8567, 90.57, 0.9670, 182]]
    order = ["bgl1100 (standard)", "bgl1100_Baffle (baffle)",
             "bgl1050 (dim)", "bgl1120 (bright)"]
    label_map = {
        "batch-2025-12-03-04_bgl1100": "bgl1100 (standard)",
        "batch-2025-12-03-04_bgl1100_Baffle": "bgl1100_Baffle (baffle)",
        "batch-2025-12-03-04_bgl1050": "bgl1050 (dim)",
        "batch-2025-12-03-04_bgl1120": "bgl1120 (bright)",
    }
    for bg in order:
        g = pred[pred.BatchID.map(label_map) == bg]
        y = g.true.values
        p = np.clip(g.pred_cal.values, 0, CAP)
        yt, yp = y > 50, p > 50
        tp = int((yt & yp).sum()); tn = int((~yt & ~yp).sum())
        rows.append([f"Independent test ({bg})",
                     float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                     float(np.sqrt(np.mean((y - p) ** 2))),
                     float((tp + tn) / len(y)), len(g)])
    y = pred.true.values
    p = np.clip(pred.pred_cal.values, 0, CAP)
    yt, yp = y > 50, p > 50
    tp = int((yt & yp).sum()); tn = int((~yt & ~yp).sum())
    rows.append(["Independent test (all conditions)",
                 float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                 float(np.sqrt(np.mean((y - p) ** 2))),
                 float((tp + tn) / len(y)), len(pred)])

    for i, row in enumerate(rows, start=4):
        for j, v in enumerate(row, 1):
            ws.cell(row=i, column=j, value=v)
    last = 3 + len(rows)
    style_body(ws, 4, last, ncol)
    for r in range(4, last + 1):
        ws.cell(row=r, column=2).number_format = "0.0000"
        ws.cell(row=r, column=3).number_format = "0.00"
        ws.cell(row=r, column=4).number_format = "0.0000"
    widths = {"A": 40, "B": 12, "C": 14, "D": 16, "E": 8}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    add_notes(ws, last + 2, [
        "R² and RMSE were calculated after clipping predictions at the maximum training concentration (1108.51 mg/dL).",
        "Hemolysis accuracy was calculated at the 50 mg/dL threshold.",
        "The independent test set contained 86 plasma samples per illumination condition (344 images total).",
    ], ncol)


def main():
    sample = pd.read_csv("sample_list.txt", sep="\t")
    sample = sample[sample.exclude == 0].copy()
    sample["SampleNo"] = sample.SampleName.str.extract(r"_(\d+)$").astype(int)
    sample["PlasmaID"] = sample.apply(plasma_id, axis=1)
    sample["SplitLabel"] = sample.splitData.map(split_label)

    pred = pd.read_csv(os.path.join(RUN, "test_pred.csv"))
    pred = pred.rename(columns={"pred_cal": "pred_cal"})
    sample = sample.merge(pred[["SampleName", "pred_cal"]], on="SampleName",
                          how="left")
    sample["pred_cal"] = np.clip(sample.pred_cal, 0, CAP)

    order = {"train_set": 0, "test_set1": 1, "test_set2": 2,
             "test_set3": 3, "test_set4": 4}
    sample["_order"] = sample.splitData.map(order)
    sample = sample.sort_values(["_order", "BatchID", "SampleNo", "SampleName"])

    wb = Workbook()
    build_s1(wb, sample)
    build_s2(wb, sample)
    build_sheet1(wb, sample)
    build_s3(wb)
    build_s4(wb)
    build_s5(wb, sample, pred)

    for ws in wb.worksheets:
        ws.sheet_view.showGridLines = False
    wb.save(OUT)
    print("saved", os.path.abspath(OUT))
    print("sample rows", len(sample))
    print("test predictions", len(pred))


if __name__ == "__main__":
    main()
