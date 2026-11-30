#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_weight_combo.py
====================
一个“训练矩阵组 × 权重方案”的完整评估，输出三种训练侧预测：

  OOF    : 全训练集上做 7 模型 GridSearchCV + LOBO top3 + Stacking，
           5 折 cross_val_predict 得到 OOF 预测（非嵌套，含选择偏差）。
  LOBO   : 留一 photo_set；每一折在剩余 5 个 batch 内重新做 GridSearchCV、
           inner LOBO top3、Stacking，预测被留出的 batch。
  Nested : 外层 5 折；每个外层训练集内重新做 GridSearchCV、inner LOBO top3、
           Stacking，预测外层验证集。

同时用 OOF 的全量模型预测该组所有成员面板的测试集（每个成员面板测试矩阵不同）。

固定 19 特征（与 V5 / weighted_full_k2r02 一致），以便隔离权重效应。
MLP 不支持 sample_weight，保持不加权；其余 6 个模型传权重。

用法：
  python eval_weight_combo.py --group=G2_5020 --scheme=w150_5 --n_jobs=12
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

CUR = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(CUR, "model_v5", "calib_level_selection", "merged6_stage2")
CAND = os.path.join(CUR, "model_v5", "calib_level_selection",
                    "merged6_float_candidates.csv")
SPLIT = os.path.join(CUR, "splitdata_formodel.txt")
MAP = os.path.join(BASE, "uint8_top3_training_test_summary.csv")
OUT_ROOT = os.path.join(BASE, "weight_combo_eval")

FEATURES = [
    "rgb_r_median", "rgb_r_std", "rgb_b_std", "hsv_h_median",
    "hsv_s_median", "hsv_h_std", "hsv_v_std", "hsv_s_skew",
    "hsv_v_skew", "Lab_a_median", "Lab_a_std", "Lab_b_std",
    "Lab_L_skew", "Lab_a_skew", "yuv_v", "cmyk_y", "cmyk_k",
    "rg_ratio_median", "bg_ratio_median",
]

PARAM_GRIDS = {
    "ridge": {"m__alpha": [0.01, 0.1, 1.0, 10]},
    "lasso": {"m__alpha": [0.001, 0.01, 0.1, 1]},
    "elasticnet": {"m__alpha": [0.1, 1, 10],
                   "m__l1_ratio": [0.2, 0.5, 0.8]},
    "svr": {"m__C": [0.1, 1, 10], "m__kernel": ["rbf", "linear"]},
    "random_forest": {"m__n_estimators": [50, 100],
                      "m__max_depth": [5, 10, None]},
    "xgboost": {"m__n_estimators": [50, 100],
                "m__learning_rate": [0.01, 0.1]},
    "mlp": {"m__hidden_layer_sizes": [(50,), (100,)],
            "m__alpha": [0.0001, 0.001]},
}
MODELS = list(PARAM_GRIDS)
NO_WEIGHT = {"mlp"}

GROUP_MEMBERS = {
    "G1_278f": ("278f482f10", "k1_r01",
                ["k1_r01", "k1_r02", "k2_r01", "k3_r03", "k4_r02", "k5_r03"]),
    "G2_5020": ("5020c4ea05", "k2_r02",
                ["k2_r02", "k2_r03", "k3_r02", "k4_r04", "k4_r06", "k5_r01"]),
    "G3_Y4": ("1bfcd234b4", "k1_r03", ["k1_r03"]),
    "G4_k3r01": ("662774422e", "k3_r01", ["k3_r01"]),
    "G5_k5r04": ("45b46a19b0", "k5_r04", ["k5_r04"]),
}


def feature_path(tag):
    log = os.path.join(BASE, tag, "model.log")
    txt = open(log, encoding="utf-8", errors="ignore").read()
    hits = __import__("re").findall(r"\[ARG\] 预提取特征 CSV:\s*(\S+)", txt)
    if not hits:
        raise FileNotFoundError(log)
    return hits[-1]


def load_tag(tag):
    df = pd.read_csv(feature_path(tag), sep="\t")
    tb = set(pd.read_csv(SPLIT, sep="\t")
             .query("splitData=='train_set'")["BatchID-lab"])
    tr = df[df.BatchID.isin(tb)].reset_index(drop=True)
    te = df[~df.BatchID.isin(tb)].reset_index(drop=True)
    return tr, te


def make_model(name):
    if name == "ridge":
        est = Ridge(random_state=42)
    elif name == "lasso":
        est = Lasso(random_state=42, max_iter=5000)
    elif name == "elasticnet":
        est = ElasticNet(random_state=42, max_iter=5000)
    elif name == "svr":
        est = SVR()
    elif name == "random_forest":
        est = RandomForestRegressor(random_state=42, n_jobs=1)
    elif name == "xgboost":
        est = XGBRegressor(random_state=42, n_jobs=1)
    elif name == "mlp":
        est = MLPRegressor(max_iter=5000, random_state=42)
    else:
        raise ValueError(name)
    return Pipeline([("sc", StandardScaler()), ("m", est)])


def fit_params(name, w):
    return {} if name in NO_WEIGHT else {"m__sample_weight": w}


def weights_for(y, scheme):
    if scheme == "unweighted":
        return np.ones(len(y))
    if scheme.startswith("w") and "_" in scheme:
        t, m = scheme[1:].split("_", 1)
        w = np.where(y <= float(t), float(m), 1.0)
    else:
        raise ValueError(scheme)
    return w / w.mean()


def cls_metrics(y, p):
    yt = y > 50
    yp = p > 50
    tp = int((yt & yp).sum())
    tn = int((~yt & ~yp).sum())
    fp = int((~yt & yp).sum())
    fn = int((yt & ~yp).sum())
    low = ~yt
    low_n = int(low.sum())
    low_fp = int((low & yp).sum())
    return dict(acc=(tp + tn) / len(y),
                sens=tp / (tp + fn) if tp + fn else np.nan,
                spec=tn / (tn + fp) if tn + fp else np.nan,
                fp=fp, fn=fn,
                low_n=low_n, low_fp=low_fp,
                low_sp=(low_n - low_fp) / low_n if low_n else np.nan)


def evaluate(y, p):
    m = cls_metrics(y, p)
    m.update(r2=r2_score(y, p), rmse=np.sqrt(mean_squared_error(y, p)))
    return m


def fit_grid(name, X, y, w, cv, n_jobs):
    grid = GridSearchCV(make_model(name), PARAM_GRIDS[name], cv=cv,
                        scoring="neg_mean_squared_error", n_jobs=n_jobs)
    grid.fit(X, y, **fit_params(name, w))
    return grid.best_estimator_, grid.best_params_


def train_and_lobo(X, y, b, w, cv, n_jobs):
    """7 个基模型：CV 网格 + 全训练 fit + LOBO 预测；返回结果字典。"""
    res = {}
    for name in MODELS:
        best, params = fit_grid(name, X, y, w, cv, n_jobs)
        oof = np.clip(cross_val_predict(
            clone(best), X, y, cv=cv,
            fit_params=fit_params(name, w)), 0, None)
        lobo = np.zeros(len(y))
        for batch in np.unique(b):
            m = b == batch
            mm = clone(best)
            mm.fit(X[~m], y[~m], **fit_params(name, w[~m]))
            lobo[m] = np.clip(mm.predict(X[m]), 0, None)
        res[name] = {
            "model": best, "params": params,
            "oof_rmse": float(np.sqrt(mean_squared_error(y, oof))),
            "lobo_rmse": float(np.sqrt(mean_squared_error(y, lobo))),
        }
    return res


def stack_from_top3(X, y, w, cv, top3, Xpred, n_jobs):
    """加权 meta OOF + 对 Xpred 的预测。top3: [(name, model), ...]"""
    meta_oof = np.zeros((len(y), len(top3)))
    for tr, va in cv:
        for j, (name, model) in enumerate(top3):
            mm = clone(model)
            mm.fit(X[tr], y[tr], **fit_params(name, w[tr]))
            meta_oof[va, j] = np.clip(mm.predict(X[va]), 0, None)

    mgrid = GridSearchCV(Ridge(random_state=42),
                         {"alpha": [0.01, 0.1, 1, 2, 10]},
                         cv=cv, scoring="neg_mean_squared_error",
                         n_jobs=n_jobs)
    mgrid.fit(meta_oof, y, sample_weight=w)
    meta = mgrid.best_estimator_
    oof = np.clip(cross_val_predict(
        clone(meta), meta_oof, y, cv=cv,
        fit_params={"sample_weight": w}), 0, None)

    meta_pred = np.zeros((len(Xpred), len(top3)))
    for j, (name, model) in enumerate(top3):
        mm = clone(model)
        mm.fit(X, y, **fit_params(name, w))
        meta_pred[:, j] = np.clip(mm.predict(Xpred), 0, None)
    pred = np.clip(meta.predict(meta_pred), 0, None)
    return oof, pred, float(meta.alpha), mgrid.best_params_


def top3_from_results(res):
    names = sorted(res, key=lambda n: res[n]["lobo_rmse"])[:3]
    return [(n, res[n]["model"]) for n in names]


def run_oof(X, y, b, w, cv, n_jobs):
    res = train_and_lobo(X, y, b, w, cv, n_jobs)
    top3 = top3_from_results(res)
    oof, _, alpha, params = stack_from_top3(X, y, w, cv, top3, X[:1], n_jobs)
    return oof, top3, alpha, res


def run_lobo(X, y, b, w, cv, n_jobs):
    pred = np.zeros(len(y))
    details = []
    for batch in np.unique(b):
        m = b == batch
        Xtr, ytr, btr, wtr = X[~m], y[~m], b[~m], w[~m]
        inner_bins = pd.cut(ytr, [-np.inf, 50, 150, 400, 700, np.inf],
                            labels=False)
        inner_cv = list(StratifiedKFold(
            5, shuffle=True, random_state=42).split(Xtr, inner_bins))
        res = train_and_lobo(Xtr, ytr, btr, wtr, inner_cv, n_jobs)
        top3 = top3_from_results(res)
        _, p, alpha, _ = stack_from_top3(Xtr, ytr, wtr, inner_cv, top3,
                                         X[m], n_jobs)
        pred[m] = p
        details.append({"batch": str(batch), "top3": [n for n, _ in top3],
                        "alpha": alpha})
        print(f"    LOBO {batch}: top3={[n for n, _ in top3]} "
              f"alpha={alpha}", flush=True)
    return pred, details


def run_nested(X, y, b, w, cv_outer, n_jobs):
    pred = np.zeros(len(y))
    details = []
    for fi, (tr, va) in enumerate(cv_outer, start=1):
        Xtr, ytr, btr, wtr = X[tr], y[tr], b[tr], w[tr]
        inner_bins = pd.cut(ytr, [-np.inf, 50, 150, 400, 700, np.inf],
                            labels=False)
        inner_cv = list(StratifiedKFold(
            5, shuffle=True, random_state=42).split(Xtr, inner_bins))
        res = train_and_lobo(Xtr, ytr, btr, wtr, inner_cv, n_jobs)
        top3 = top3_from_results(res)
        _, p, alpha, _ = stack_from_top3(Xtr, ytr, wtr, inner_cv, top3,
                                         X[va], n_jobs)
        pred[va] = p
        details.append({"fold": fi, "top3": [n for n, _ in top3],
                        "alpha": alpha,
                        "rmse": float(np.sqrt(mean_squared_error(y[va], p)))})
        print(f"    nested fold {fi}: top3={[n for n, _ in top3]} "
              f"alpha={alpha} RMSE={details[-1]['rmse']:.2f}", flush=True)
    return pred, details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=list(GROUP_MEMBERS))
    ap.add_argument("--scheme", required=True)
    ap.add_argument("--n_jobs", type=int, default=12)
    ap.add_argument("--mode", default="all",
                    choices=["all", "oof", "lobo", "nested"])
    args = ap.parse_args()

    matrix, rep, members = GROUP_MEMBERS[args.group]
    out = os.path.join(OUT_ROOT, args.group, args.scheme)
    os.makedirs(out, exist_ok=True)

    tr, _ = load_tag(rep)
    X = tr[FEATURES].values.astype(float)
    y = tr.Concentration.values.astype(float)
    b = tr.BatchID.values
    w = weights_for(y, args.scheme)
    bins = pd.cut(y, [-np.inf, 50, 150, 400, 700, np.inf], labels=False)
    cv = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, bins))
    print(f"group={args.group} rep={rep} scheme={args.scheme} "
          f"n={len(y)} wmax={w.max():.3f}", flush=True)

    meta = {"group": args.group, "matrix": matrix, "rep": rep,
            "members": members, "scheme": args.scheme,
            "n_train": len(y), "weight_max": float(w.max()),
            "weight_mean": float(w.mean())}
    t0 = time.time()

    if args.mode in ("all", "oof"):
        oof, top3, alpha, res = run_oof(X, y, b, w, cv, args.n_jobs)
        meta["oof"] = {"top3": [n for n, _ in top3], "alpha": alpha,
                       "metrics": evaluate(y, oof)}
        pd.DataFrame({
            "SampleName": tr.SampleName, "BatchID": b,
            "true": y, "pred": oof,
            "top3": ",".join(n for n, _ in top3), "alpha": alpha,
        }).to_csv(os.path.join(out, "oof_pred.csv"), index=False)
        # 全量模型测试预测（每个成员面板）
        test_rows = []
        for tag in members:
            _, te = load_tag(tag)
            Xte = te[FEATURES].values.astype(float)
            _, p, _, _ = stack_from_top3(X, y, w, cv, top3, Xte,
                                         args.n_jobs)
            d = pd.DataFrame({"tag": tag, "SampleName": te.SampleName,
                              "BatchID": te.BatchID,
                              "true": te.Concentration.values.astype(float),
                              "pred": p})
            d.to_csv(os.path.join(out, f"test_pred_{tag}.csv"), index=False)
            test_rows.append(d)
            meta.setdefault("test", {})[tag] = evaluate(
                d.true.values, d.pred.values)
        pd.concat(test_rows, ignore_index=True).to_csv(
            os.path.join(out, "test_pred_all.csv"), index=False)
        print(f"  OOF {meta['oof']['metrics']}", flush=True)

    if args.mode in ("all", "lobo"):
        lobo, details = run_lobo(X, y, b, w, cv, args.n_jobs)
        meta["lobo"] = {"details": details, "metrics": evaluate(y, lobo)}
        pd.DataFrame({"SampleName": tr.SampleName, "BatchID": b,
                      "true": y, "pred": lobo}).to_csv(
            os.path.join(out, "lobo_pred.csv"), index=False)
        print(f"  LOBO {meta['lobo']['metrics']}", flush=True)

    if args.mode in ("all", "nested"):
        nested, details = run_nested(X, y, b, w, cv, args.n_jobs)
        meta["nested"] = {"details": details, "metrics": evaluate(y, nested)}
        pd.DataFrame({"SampleName": tr.SampleName, "BatchID": b,
                      "true": y, "pred": nested}).to_csv(
            os.path.join(out, "nested_pred.csv"), index=False)
        print(f"  Nested {meta['nested']['metrics']}", flush=True)

    meta["elapsed_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "run_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(f"Saved: {out} ({meta['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
