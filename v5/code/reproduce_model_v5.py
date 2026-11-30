#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproduce the frozen OptiHemo V5 test predictions from the bundled artifacts.

Inputs:
  v5/metadata/features_float_k1_r02.csv
  v5/metadata/splitdata_formodel.txt
  v5/results/final_model/final_model_bundle.pkl
  v5/results/final_model/test_pred.csv
  v5/results/final_model/nested_pred.csv

Outputs:
  printed metrics and max absolute difference from the stored predictions.
"""

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

V5 = Path(__file__).resolve().parents[1]
FEATURES = V5 / "metadata" / "features_float_k1_r02.csv"
SPLIT = V5 / "metadata" / "splitdata_formodel.txt"
BUNDLE = V5 / "results" / "final_model" / "final_model_bundle.pkl"
TEST_PRED = V5 / "results" / "final_model" / "test_pred.csv"
NESTED_PRED = V5 / "results" / "final_model" / "nested_pred.csv"
CAP = 1108.51


def metrics(true, pred):
    true = np.asarray(true, float)
    pred = np.asarray(pred, float)
    yt = true > 50
    yp = pred > 50
    tp = int((yt & yp).sum())
    tn = int((~yt & ~yp).sum())
    fp = int((~yt & yp).sum())
    fn = int((yt & ~yp).sum())
    return dict(
        n=len(true),
        r2=float(r2_score(true, pred)),
        rmse=float(np.sqrt(mean_squared_error(true, pred))),
        acc=float((tp + tn) / len(true)),
        sens=float(tp / (tp + fn)) if tp + fn else np.nan,
        spec=float(tn / (tn + fp)) if tn + fp else np.nan,
        fn=fn,
        fp=fp,
    )


def main():
    bundle = joblib.load(BUNDLE)
    features = pd.read_csv(FEATURES, sep="\t")
    split = pd.read_csv(SPLIT, sep="\t")
    train_batches = set(split.query("splitData == 'train_set'")["BatchID-lab"])
    test = features[~features.BatchID.isin(train_batches)].reset_index(drop=True)

    meta_cols = ["SampleName", "BatchID", "Concentration"]
    all_feats = [c for c in features.columns if c not in meta_cols]
    X = test[all_feats].values.astype(float)
    Xs = bundle["selector"].transform(X)

    feats = bundle["features"]
    meta_input = np.zeros((len(Xs), len(bundle["top3"])), dtype=float)
    for j, name in enumerate(bundle["top3"]):
        meta_input[:, j] = np.clip(
            bundle["base_models"][name].predict(Xs), 0, None)
    pred_raw = np.clip(bundle["meta_model"].predict(meta_input), 0, None)
    a = float(bundle["calibration"]["a"])
    b = float(bundle["calibration"]["b"])
    pred_cal = np.clip(a * pred_raw + b, 0, None)

    saved = pd.read_csv(TEST_PRED).set_index("SampleName")
    reproduced = pd.DataFrame({
        "SampleName": test["SampleName"].values,
        "pred_cal": pred_cal,
    }).set_index("SampleName")
    joined = saved.join(reproduced, how="inner", rsuffix="_repro")
    max_diff = float(np.max(np.abs(joined["pred_cal"] - joined["pred_cal_repro"])))

    print(f"V5 bundle: {BUNDLE.name}")
    print(f"features: {len(feats)} selected / {X.shape[1]} available")
    print(f"test images: {len(test)}")
    print(f"calibration: a={a:.4f}, b={b:.2f}")
    print(f"max |saved - reproduced|: {max_diff:.3e}")
    print("test metrics (raw):", metrics(joined["true"].values,
                                         joined["pred_cal"].values))
    print("test metrics (clipped at 1108.51):", metrics(
        joined["true"].values, np.clip(joined["pred_cal"].values, 0, CAP)))

    nested = pd.read_csv(NESTED_PRED)
    print("nested metrics (clipped at 1108.51):", metrics(
        nested["true"].values, np.clip(nested["pred_cal"].values, 0, CAP)))

    if max_diff > 1e-8:
        raise SystemExit("Reproduction mismatch: predictions differ from stored test_pred.csv")
    print("OK: reproduced predictions match the stored test predictions.")


if __name__ == "__main__":
    main()
