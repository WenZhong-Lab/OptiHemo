#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aggregate_fullA.py
==================
汇总全量 A：15 面板 × 25 权重状态 = 375 配置。

- 训练侧：OOF / LOBO / Nested raw 与 auto 校准
- 测试侧：raw / calibrated / 按训练最大值 1108.51 截断
- 选择规则：先过滤 pass_guardrail，按 nested 校准 R² 降序；
  R² 4 位小数相同全部列出；测试不参与。
"""

import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

CUR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(CUR, "model_v5", "calib_level_selection",
                    "merged6_stage2", "weight_combo_eval",
                    "full_pipeline_roi_first_float_fullA")
MAP = os.path.join(CUR, "model_v5", "calib_level_selection",
                   "merged6_stage2", "weight_combo_eval",
                   "panel_group_map.csv")
CAP = 1108.51
SCHEMES = ["unweighted"]
for T in (100, 125, 150, 175, 200, 250):
    for M in (5, 10, 15, 20):
        SCHEMES.append(f"w{T}_{M}")

OUT_CSV = os.path.join(ROOT, "fullA_results_by_config.csv")
OUT_XLSX = os.path.join(ROOT, "fullA_summary_20261110.xlsx")
OUT_MD = os.path.join(ROOT, "REPORT_fullA.md")


def met(y, p):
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


def add_tubes(d):
    mp = pd.read_csv(MAP)[["tag", "tubes", "k", "group"]]
    d = d.merge(mp, on="tag", how="left").rename(columns={"tubes": "管组合"})
    cols = list(d.columns)
    cols.remove("管组合")
    cols.insert(cols.index("tag") + 1, "管组合")
    return d[cols]


def main():
    rows, folds = [], []
    for p in glob.glob(os.path.join(ROOT, "*", "*", "run_meta.json")):
        tag = os.path.basename(os.path.dirname(os.path.dirname(p)))
        scheme = os.path.basename(os.path.dirname(p))
        if scheme not in SCHEMES:
            continue
        d = json.load(open(p))
        tp = os.path.join(os.path.dirname(p), "test_pred.csv")
        t = pd.read_csv(tp)
        m_raw = met(t.true.values, t.pred_raw.values)
        m_cal = met(t.true.values, t.pred_cal.values)
        m_cap = met(t.true.values, np.clip(t.pred_cal.values, 0, CAP))
        rows.append({
            "tag": tag, "scheme": scheme,
            "meta_alpha": d["meta_alpha"], "n_features": d["n_features"],
            "top3": ",".join(d["top3"]),
            "a": d["calibration"]["a"], "b": d["calibration"]["b"],
            "fallback": d["calibration"].get("info", {}).get("fallback"),
            "nested_raw_r2": d["nested_raw"]["r2"],
            "nested_raw_acc": d["nested_raw"]["acc"],
            "nested_raw_sp": d["nested_raw"]["spec"],
            "nested_raw_sens": d["nested_raw"]["sens"],
            "nested_raw_fp": d["nested_raw"]["fp"],
            "nested_raw_fn": d["nested_raw"]["fn"],
            "nested_r2": d["nested"]["r2"],
            "nested_acc": d["nested"]["acc"],
            "nested_sp": d["nested"]["spec"],
            "nested_sens": d["nested"]["sens"],
            "nested_fp": d["nested"]["fp"],
            "nested_fn": d["nested"]["fn"],
            "oof_raw_r2": d["oof_raw"]["r2"], "oof_r2": d["oof"]["r2"],
            "oof_raw_acc": d["oof_raw"]["acc"], "oof_acc": d["oof"]["acc"],
            "oof_raw_sp": d["oof_raw"]["spec"], "oof_sp": d["oof"]["spec"],
            "lobo_raw_r2": d["lobo_raw"]["r2"], "lobo_r2": d["lobo"]["r2"],
            "lobo_raw_acc": d["lobo_raw"]["acc"], "lobo_acc": d["lobo"]["acc"],
            "lobo_raw_sp": d["lobo_raw"]["spec"], "lobo_sp": d["lobo"]["spec"],
            "test_raw_r2": m_raw["r2"], "test_raw_sp": m_raw["spec"],
            "test_raw_acc": m_raw["acc"], "test_raw_sens": m_raw["sens"],
            "test_raw_fn": m_raw["fn"],
            "test_r2": m_cal["r2"], "test_sp": m_cal["spec"],
            "test_acc": m_cal["acc"], "test_sens": m_cal["sens"],
            "test_fn": m_cal["fn"],
            "test_cap_r2": m_cap["r2"], "test_cap_rmse": m_cap["rmse"],
            "test_cap_sp": m_cap["spec"], "test_cap_acc": m_cap["acc"],
            "test_cap_sens": m_cap["sens"], "test_cap_fp": m_cap["fp"],
            "test_cap_fn": m_cap["fn"],
        })
        for mode in ("nested", "lobo"):
            for x in d.get(f"{mode}_details", []):
                c = x.get("cal", {})
                folds.append({
                    "tag": tag, "scheme": scheme, "mode": mode,
                    "fold": x.get("fold", x.get("batch")),
                    "n_features": x.get("n_features"),
                    "a": x["a"], "b": x["b"],
                    "fallback": c.get("fallback"),
                    "r2_raw": c.get("r2_raw"), "r2_cal": c.get("r2_cal"),
                    "sp": c.get("sp"), "sens": c.get("sens"),
                    "dist": c.get("dist"),
                    "n_feasible": c.get("n_feasible"),
                })

    df = pd.DataFrame(rows)
    folds = pd.DataFrame(folds)
    df["scheme"] = pd.Categorical(df.scheme, SCHEMES, ordered=True)
    df = df.sort_values(["tag", "scheme"]).reset_index(drop=True)
    df["nested_r2_4"] = df["nested_r2"].round(4)

    # 护栏：同面板 unweighted raw nested R²
    base = df[df.scheme == "unweighted"].set_index("tag")["nested_raw_r2"]
    df["delta_nested_r2"] = df.apply(
        lambda r: r.nested_r2 - base[r.tag], axis=1)
    df["pass_guardrail"] = df.delta_nested_r2 >= -0.005

    # 全局排名（按 nested R²，4 位小数；并列同 rank）
    uniq = sorted(df.nested_r2_4.unique(), reverse=True)
    rmap = {v: i + 1 for i, v in enumerate(uniq)}
    df["global_rank_r2"] = df.nested_r2_4.map(rmap)

    # 每面板最佳（护栏内）
    df["tag_rank_r2"] = np.nan
    df["best_by_tag"] = False
    for tag, g in df[df.pass_guardrail].groupby("tag"):
        mx = g.nested_r2_4.max()
        df.loc[g.index, "tag_rank_r2"] = g.nested_r2_4.rank(
            ascending=False, method="dense")
        df.loc[g.index[g.nested_r2_4 == mx], "best_by_tag"] = True

    # 每权重最佳（护栏内）
    df["scheme_rank_r2"] = np.nan
    df["best_by_scheme"] = False
    for scheme, g in df[df.pass_guardrail].groupby("scheme"):
        mx = g.nested_r2_4.max()
        df.loc[g.index, "scheme_rank_r2"] = g.nested_r2_4.rank(
            ascending=False, method="dense")
        df.loc[g.index[g.nested_r2_4 == mx], "best_by_scheme"] = True

    df = add_tubes(df)
    df.to_csv(OUT_CSV, index=False)
    folds.to_csv(os.path.join(ROOT, "fullA_calibration_folds.csv"), index=False)

    per_tag = df[df.best_by_tag].sort_values(
        ["nested_r2", "nested_acc"], ascending=False)
    per_scheme = df[df.best_by_scheme].copy()
    per_scheme["_sorder"] = per_scheme.scheme.map(
        {s: i for i, s in enumerate(SCHEMES)})
    per_scheme = per_scheme.sort_values(
        ["_sorder", "nested_r2"], ascending=[True, False])
    top = df[df.global_rank_r2 <= 30].sort_values(
        ["global_rank_r2", "nested_r2"], ascending=[True, False])

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="配置结果375", index=False)
        per_tag.to_excel(w, sheet_name="每面板最佳_R2", index=False)
        per_scheme.drop(columns=["_sorder"]).to_excel(
            w, sheet_name="每权重最佳_R2", index=False)
        top.to_excel(w, sheet_name="全局Top30_R2", index=False)
        folds.to_excel(w, sheet_name="校准折4125", index=False)
        pd.read_csv(MAP).rename(columns={
            "tubes": "管组合", "k": "k（管数）", "group": "矩阵组"
        }).to_excel(w, sheet_name="面板映射", index=False)

    cols = ["tag", "管组合", "scheme", "meta_alpha", "n_features",
            "nested_r2", "nested_acc", "nested_sp", "nested_sens",
            "nested_fn", "nested_raw_r2", "delta_nested_r2",
            "pass_guardrail", "test_cap_r2", "test_cap_sp",
            "test_cap_sens", "test_cap_fn", "a", "b"]
    lines = [
        "# 全量 A 汇总（375 配置）", "",
        "- 15 面板 × 25 权重状态（unweighted + 24 加权）",
        "- ROI-first + float32；meta α 网格 `[0.01,0.1,1,2,5,15,20,25,30]`；基模型网格不变",
        "- 每折 Plan C auto 校准；测试按 1108.51 截断",
        "- 选择：先过滤 pass_guardrail，按 nested 校准 R² 降序，4 位小数并列全部列出；测试不参与",
        "", "## 每面板最佳（R² 规则）", "",
    ]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, r in per_tag.iterrows():
        vals = [f"{r[c]:.4f}" if isinstance(r[c], (float, np.floating))
                else str(r[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    lines += ["", "## 每权重最佳（R² 规则）", ""]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, r in per_scheme.iterrows():
        vals = [f"{r[c]:.4f}" if isinstance(r[c], (float, np.floating))
                else str(r[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    lines += [
        "", "## Meta α / 特征数", "",
        f"- meta α 分布：{df.meta_alpha.value_counts().sort_index().to_dict()}",
        f"- 特征数：min={df.n_features.min()}, median={df.n_features.median()}, "
        f"max={df.n_features.max()}",
        f"- 校准折：{len(folds)}；fallback={int(folds.fallback.sum())}；"
        f"a {folds.a.min():.4f}–{folds.a.max():.4f}；"
        f"b {folds.b.min():.2f}–{folds.b.max():.2f}",
        f"- 测试 raw R² <0：{int((df.test_r2 < 0).sum())}/375；"
        f"截断后 R² min/max = {df.test_cap_r2.min():.4f}/{df.test_cap_r2.max():.4f}",
        "- 测试集只作描述，不参与选择。",
    ]
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("configs", len(df), "folds", len(folds))
    print("saved", OUT_CSV)
    print("saved", OUT_XLSX)
    print("saved", OUT_MD)


if __name__ == "__main__":
    main()
