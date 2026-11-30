#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
full_pipeline_weighted_panel.py
===============================
完整流程（含 RFECV 特征选择）的加权单面板评估：
  - 从该面板的 43 特征矩阵开始
  - RFECV（StandardScaler + ElasticNet α=0.1/l1=0.8）选特征
  - 7 个基模型 GridSearchCV（加权；MLP 不加权）
  - LOBO 选 top3
  - 加权 Stacking（meta Ridge α 网格）
  - OOF / LOBO / Nested 各一次
  - 每折自动校准（Plan C，两参数线性校准）

注意：sklearn 1.3 的 RFECV 不支持 sample_weight，因此特征选择不加权；
加权只作用于基模型和 meta。这是完整流程下的标准做法。

用法：
  python full_pipeline_weighted_panel.py --tag=k1_r02 --scheme=w100_20 --cal=auto --n_jobs=12
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import RFECV
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eval_weight_combo import (fit_params, load_tag, top3_from_results,
                               train_and_lobo, weights_for)

CUR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(CUR, "model_v5", "calib_level_selection",
                    "merged6_stage2", "weight_combo_eval")
OUT_ROOT = os.path.join(ROOT, "full_pipeline_native")
CALS = {"none": (1.0, 0.0), "A": (1.032, -19.5), "B": (1.057, -29.8)}
BINS = [-np.inf, 50, 150, 400, 700, np.inf]
META_ALPHAS = [0.01, 0.1, 1, 2, 5, 15, 20, 25, 30]


def parse_meta_alphas(s):
    """把逗号分隔的 meta Ridge alpha 字符串解析为 float 列表。"""
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    yt = y > 50
    yp = p > 50
    tp = int((yt & yp).sum())
    tn = int((~yt & ~yp).sum())
    fp = int((~yt & yp).sum())
    fn = int((yt & ~yp).sum())
    return dict(r2=float(r2_score(y, p)),
                rmse=float(np.sqrt(mean_squared_error(y, p))),
                acc=float((tp + tn) / len(y)),
                sens=float(tp / (tp + fn)) if tp + fn else np.nan,
                spec=float(tn / (tn + fp)) if tn + fp else np.nan,
                fp=fp, fn=fn)


def make_rfecv(cv, n_jobs):
    est = Pipeline([("sc", StandardScaler()),
                    ("m", ElasticNet(alpha=0.1, l1_ratio=0.8,
                                     max_iter=50000))])
    return RFECV(estimator=est, cv=cv, scoring="r2",
                 min_features_to_select=5, step=1, n_jobs=n_jobs,
                 importance_getter="named_steps.m.coef_")


def rfecv_select(X, y, cv, n_jobs):
    sel = make_rfecv(cv, n_jobs)
    sel.fit(X, y)
    return sel


def fit_meta(X, y, w, cv, top3, Xpred, n_jobs,
             meta_alphas=None):
    if meta_alphas is None:
        meta_alphas = META_ALPHAS
    meta_oof = np.zeros((len(y), len(top3)))
    for tr_idx, va_idx in cv:
        for j, (name, model) in enumerate(top3):
            mm = clone(model)
            mm.fit(X[tr_idx], y[tr_idx],
                   **fit_params(name, w[tr_idx]))
            meta_oof[va_idx, j] = np.clip(mm.predict(X[va_idx]), 0, None)
    mgrid = GridSearchCV(Ridge(random_state=42),
                         {"alpha": meta_alphas},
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
    return oof, pred, meta, mgrid.best_params_


def select_ab(pred, y, r2_tol=0.005, sens_floor=0.95,
              a_grid=None, b_grid=None):
    """在内层 OOF 上按规则选择校准 a,b。

    规则（方案 C）：校准后 R² >= 未校准 R² - 0.005 且 Sens >= 0.95；
    在满足约束的点里最大化 SP；SP 相同取 R² 更高；
    SP 与 R² 都并列时，取离 (1,0) 最近的点：
    distance = |a-1| + |b|/100；仍并列再按 a、b 升序。
    无可行解时回退到 (1.0, 0.0)。
    """
    if a_grid is None:
        a_grid = np.arange(0.900, 1.2001, 0.0005)
    if b_grid is None:
        b_grid = np.arange(-50.0, 20.01, 0.1)
    pred = np.asarray(pred, float)
    y = np.asarray(y, float)
    r2_raw = float(r2_score(y, pred))
    yt = y > 50
    ss_tot = float(((y - y.mean()) ** 2).sum())
    rows = []
    for a in a_grid:
        P = np.clip(a * pred[None, :] + b_grid[:, None], 0, None)
        yp = P > 50
        tp = (yp & yt[None, :]).sum(axis=1)
        tn = ((~yp) & (~yt)[None, :]).sum(axis=1)
        fp = (yp & (~yt)[None, :]).sum(axis=1)
        fn = ((~yp) & yt[None, :]).sum(axis=1)
        sens = tp / np.maximum(tp + fn, 1)
        spec = tn / np.maximum(tn + fp, 1)
        r2 = 1.0 - ((y[None, :] - P) ** 2).sum(axis=1) / ss_tot
        ok = (r2 >= r2_raw - r2_tol) & (sens >= sens_floor)
        for idx in np.where(ok)[0]:
            rows.append((float(a), float(b_grid[idx]),
                         float(spec[idx]), float(r2[idx]),
                         float(sens[idx])))
    if not rows:
        return 1.0, 0.0, {
            "fallback": True, "r2_raw": r2_raw,
            "n_feasible": 0,
        }
    df = pd.DataFrame(rows, columns=["a", "b", "sp", "r2", "sens"])
    df["dist"] = (df["a"] - 1.0).abs() + df["b"].abs() / 100.0
    best_sp = float(df["sp"].max())
    cand = df[np.isclose(df["sp"], best_sp, atol=1e-12)]
    best = cand.sort_values(["r2", "dist", "a", "b"],
                            ascending=[False, True, True, True]).iloc[0]
    return float(best["a"]), float(best["b"]), {
        "fallback": False, "r2_raw": r2_raw,
        "r2_cal": float(best["r2"]), "sp": float(best["sp"]),
        "sens": float(best["sens"]), "n_feasible": len(df),
        "best_sp": best_sp, "dist": float(best["dist"]),
    }


def run_oof_full(X, y, b, w, cv, n_jobs, meta_alphas=None):
    sel = rfecv_select(X, y, cv, n_jobs)
    Xs = sel.transform(X)
    res = train_and_lobo(Xs, y, b, w, cv, n_jobs)
    top3 = top3_from_results(res)
    oof, _, meta, params = fit_meta(
        Xs, y, w, cv, top3, Xs[:1], n_jobs, meta_alphas)
    # 最终 base models 在全部训练上带权 fit
    base = {}
    for name, model in top3:
        mm = clone(model)
        mm.fit(Xs, y, **fit_params(name, w))
        base[name] = mm
    return sel, Xs, top3, base, meta, oof, params


def run_lobo_full(X, y, b, w, cv, n_jobs, meta_alphas=None):
    pred_raw = np.zeros(len(y))
    pred_cal = np.zeros(len(y))
    details = []
    for batch in np.unique(b):
        m = b == batch
        Xtr, ytr, btr, wtr = X[~m], y[~m], b[~m], w[~m]
        inner_bins = pd.cut(ytr, BINS, labels=False)
        inner_cv = list(StratifiedKFold(
            5, shuffle=True, random_state=42).split(Xtr, inner_bins))
        sel = rfecv_select(Xtr, ytr, inner_cv, n_jobs)
        Xtr_s = sel.transform(Xtr)
        Xte_s = sel.transform(X[m])
        res = train_and_lobo(Xtr_s, ytr, btr, wtr, inner_cv, n_jobs)
        top3 = top3_from_results(res)
        oof_inner, p_raw, _, _ = fit_meta(
            Xtr_s, ytr, wtr, inner_cv, top3, Xte_s, n_jobs, meta_alphas)
        a_sel, b_sel, cal_info = select_ab(oof_inner, ytr)
        p = np.clip(a_sel * p_raw + b_sel, 0, None)
        pred_raw[m] = p_raw
        pred_cal[m] = p
        details.append({"batch": str(batch),
                        "n_features": int(sel.n_features_),
                        "top3": [n for n, _ in top3],
                        "a": a_sel, "b": b_sel, "cal": cal_info})
        print(f"  LOBO {batch}: feat={sel.n_features_} "
              f"top3={[n for n, _ in top3]} "
              f"cal=({a_sel:.4f},{b_sel:.1f}) "
              f"SP={cal_info.get('sp', float('nan')):.3f} "
              f"R2={cal_info.get('r2_cal', float('nan')):.4f}", flush=True)
    return pred_raw, pred_cal, details


def run_nested_full(X, y, b, w, cv_outer, n_jobs, meta_alphas=None):
    pred_raw = np.zeros(len(y))
    pred_cal = np.zeros(len(y))
    details = []
    for fi, (tr, va) in enumerate(cv_outer, start=1):
        Xtr, ytr, btr, wtr = X[tr], y[tr], b[tr], w[tr]
        inner_bins = pd.cut(ytr, BINS, labels=False)
        inner_cv = list(StratifiedKFold(
            5, shuffle=True, random_state=42).split(Xtr, inner_bins))
        sel = rfecv_select(Xtr, ytr, inner_cv, n_jobs)
        Xtr_s = sel.transform(Xtr)
        Xva_s = sel.transform(X[va])
        res = train_and_lobo(Xtr_s, ytr, btr, wtr, inner_cv, n_jobs)
        top3 = top3_from_results(res)
        oof_inner, p_raw, _, _ = fit_meta(
            Xtr_s, ytr, wtr, inner_cv, top3, Xva_s, n_jobs, meta_alphas)
        a_sel, b_sel, cal_info = select_ab(oof_inner, ytr)
        p = np.clip(a_sel * p_raw + b_sel, 0, None)
        pred_raw[va] = p_raw
        pred_cal[va] = p
        details.append({"fold": fi, "n_features": int(sel.n_features_),
                        "top3": [n for n, _ in top3],
                        "a": a_sel, "b": b_sel, "cal": cal_info,
                        "rmse": float(np.sqrt(mean_squared_error(y[va], p)))})
        print(f"  nested fold {fi}: feat={sel.n_features_} "
              f"top3={[n for n, _ in top3]} "
              f"cal=({a_sel:.4f},{b_sel:.1f}) "
              f"SP={cal_info.get('sp', float('nan')):.3f} "
              f"R2={cal_info.get('r2_cal', float('nan')):.4f} "
              f"RMSE={details[-1]['rmse']:.2f}", flush=True)
    return pred_raw, pred_cal, details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="k1_r03")
    ap.add_argument("--scheme", default="w150_20")
    ap.add_argument("--cal", default="auto",
                    help="auto=每折内层 OOF 选 a,b；none/A/B=固定校准")
    ap.add_argument("--features_csv", default="",
                    help="可选：直接指定特征 CSV（例如四舍五入版本）")
    ap.add_argument("--n_jobs", type=int, default=12)
    ap.add_argument("--meta_alphas",
                    default=",".join(str(a) for a in META_ALPHAS),
                    help="逗号分隔的 meta Ridge alpha 网格")
    ap.add_argument("--exclude_samples", default="",
                    help="逗号分隔的 SampleName；训练和测试均排除")
    ap.add_argument("--out_dir", default="")
    args = ap.parse_args()
    meta_alphas = parse_meta_alphas(args.meta_alphas)
    exclude_samples = [s.strip() for s in args.exclude_samples.split(",")
                       if s.strip()]
    out = args.out_dir or os.path.join(
        OUT_ROOT, f"{args.tag}_{args.scheme}_{args.cal}")
    os.makedirs(out, exist_ok=True)

    if args.features_csv:
        df = pd.read_csv(args.features_csv, sep="\t")
        tb = set(pd.read_csv(os.path.join(CUR, "splitdata_formodel.txt"),
                             sep="\t").query(
                                 "splitData=='train_set'")["BatchID-lab"])
        tr = df[df.BatchID.isin(tb)].reset_index(drop=True)
        te = df[~df.BatchID.isin(tb)].reset_index(drop=True)
    else:
        tr, te = load_tag(args.tag)
    if exclude_samples:
        n_tr0, n_te0 = len(tr), len(te)
        tr = tr[~tr.SampleName.isin(exclude_samples)].reset_index(drop=True)
        te = te[~te.SampleName.isin(exclude_samples)].reset_index(drop=True)
        print(f"excluded_samples={exclude_samples}; "
              f"train {n_tr0}->{len(tr)}, test {n_te0}->{len(te)}",
              flush=True)
    feats = [c for c in tr.columns
             if c not in ("SampleName", "BatchID", "Concentration")]
    X = tr[feats].values.astype(float)
    y = tr.Concentration.values.astype(float)
    b = tr.BatchID.values
    Xte = te[feats].values.astype(float)
    yte = te.Concentration.values.astype(float)
    w = weights_for(y, args.scheme)
    bins = pd.cut(y, BINS, labels=False)
    cv = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, bins))
    print(f"tag={args.tag} features={len(feats)} scheme={args.scheme} "
          f"n={len(y)} wmax={w.max():.4f} "
          f"meta_alphas={meta_alphas}", flush=True)

    t0 = __import__("time").time()
    sel, Xs, top3, base, meta, oof_raw, params = run_oof_full(
        X, y, b, w, cv, args.n_jobs, meta_alphas)
    meta_test = np.zeros((len(yte), len(top3)))
    for j, (name, _) in enumerate(top3):
        meta_test[:, j] = np.clip(base[name].predict(
            sel.transform(Xte)), 0, None)
    test_raw = np.clip(meta.predict(meta_test), 0, None)

    # LOBO / Nested 已在每个折内用内层 OOF 选 a,b
    lobo_raw, lobo, lobo_details = run_lobo_full(
        X, y, b, w, cv, args.n_jobs, meta_alphas)
    nested_raw, nested, nested_details = run_nested_full(
        X, y, b, w, cv, args.n_jobs, meta_alphas)

    if args.cal == "auto":
        a, bcal, cal_info = select_ab(oof_raw, y)
        cal_name = "auto_nested_rule"
    else:
        a, bcal = CALS[args.cal]
        cal_info = {"fallback": False, "rule": "fixed", "a": a, "b": bcal}
        cal_name = args.cal
    oof = np.clip(a * oof_raw + bcal, 0, None)
    test = np.clip(a * test_raw + bcal, 0, None)

    meta_out = {
        "tag": args.tag, "scheme": args.scheme, "cal": cal_name,
        "n_features": int(sel.n_features_),
        "features": [feats[i] for i in np.where(sel.support_)[0]],
        "top3": [n for n, _ in top3],
        "meta_alpha": float(meta.alpha),
        "meta_params": params,
        "meta_alphas": [float(a) for a in meta_alphas],
        "excluded_samples": exclude_samples,
        "n_train": int(len(y)),
        "n_test": int(len(yte)),
        "weight_max": float(w.max()),
        "calibration": {"a": a, "b": bcal, "rule": cal_name,
                        "info": cal_info},
        "oof_raw": metrics(y, oof_raw),
        "oof": metrics(y, oof),
        "lobo_raw": metrics(y, lobo_raw),
        "lobo": metrics(y, lobo),
        "nested_raw": metrics(y, nested_raw),
        "nested": metrics(y, nested),
        "test_raw": metrics(yte, test_raw),
        "test": metrics(yte, test),
        "lobo_details": lobo_details,
        "nested_details": nested_details,
        "elapsed_sec": round(__import__("time").time() - t0, 1),
    }
    with open(os.path.join(out, "run_meta.json"), "w") as fh:
        json.dump(meta_out, fh, indent=2, ensure_ascii=False)
    pd.DataFrame({"SampleName": tr.SampleName, "BatchID": b, "true": y,
                  "pred_raw": oof_raw, "pred_cal": oof}).to_csv(
        os.path.join(out, "oof_pred.csv"), index=False)
    pd.DataFrame({"SampleName": tr.SampleName, "BatchID": b, "true": y,
                  "pred_raw": lobo_raw, "pred_cal": lobo}).to_csv(
        os.path.join(out, "lobo_pred.csv"), index=False)
    pd.DataFrame({"SampleName": tr.SampleName, "BatchID": b, "true": y,
                  "pred_raw": nested_raw, "pred_cal": nested}).to_csv(
        os.path.join(out, "nested_pred.csv"), index=False)
    pd.DataFrame({"SampleName": te.SampleName, "BatchID": te.BatchID,
                  "true": yte, "pred_raw": test_raw, "pred_cal": test}).to_csv(
        os.path.join(out, "test_pred.csv"), index=False)
    bundle = {
        "tag": args.tag, "features": meta_out["features"],
        "selector": sel, "base_models": base, "top3": meta_out["top3"],
        "meta_model": meta, "calibration": {"a": a, "b": bcal},
        "threshold": 50, "weight_scheme": args.scheme,
        "n_features": int(sel.n_features_),
    }
    joblib.dump(bundle, os.path.join(out, "final_model_bundle.pkl"))
    print(json.dumps({k: meta_out[k] for k in
                      ["n_features", "top3", "meta_alpha", "oof",
                       "lobo", "nested", "test", "elapsed_sec"]},
                     indent=2, ensure_ascii=False), flush=True)
    print("Saved:", out)


if __name__ == "__main__":
    main()
