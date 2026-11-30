#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
screen_stability.py
===================
阶段一稳定性选择 + 嵌套外层评估（6 个训练 photo_set）。

流程：
  1. 对每个训练 photo_set b：留出 b，用其余 5 个批次重跑 screen_tube_subsets
     （--skip_extra，只算 CV），记录每个 k 的 top-N 子集；
  2. 统计每个子集在 6 次运行中的入选频率 freq，按 freq + 平均 CV 排序；
  3. 每个 k 取稳定性 top5，并补上全量筛选（6 批）的 top3，生成阶段二候选；
  4. 嵌套外层评估：用内层 top1 子集校正留出 batch，计算它与内层 5 批平均
     校正值的 log 偏差（dev_b），汇总每个 k 的 mean ± SD。

输出（默认 model_v5/calib_level_selection/level1_stability_merged6/）：
  fold_<b>/level1_top10_by_k.csv   每次留一运行的 top10
  level1_stability_all.csv         6 次运行的 top10 明细
  level1_stability_by_k.csv        每个 k 的 freq / 平均排名 / 平均 CV
  level1_stability_top5_by_k.csv   稳定性 top5
  level1_nested_eval.csv           每折每 k 的外层偏差
  level1_nested_eval_summary.csv   每 k 的 mean ± SD
  candidates_stage2.csv            阶段二候选（稳定性 top5 + 全量 top3）
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd

from screen_tube_subsets import TUBES, TUBE_NAMES

CUR = os.path.dirname(os.path.abspath(__file__))
PATCH = os.path.join(CUR, "model_v5", "calib_level_selection", "patch_means.csv")
SCREEN = os.path.join(CUR, "screen_tube_subsets.py")
FULL_TOP = os.path.join(CUR, "model_v5", "calib_level_selection",
                        "level1_screen_merged6_metrics", "level1_top10_by_k.csv")
OUT = os.path.join(CUR, "model_v5", "calib_level_selection", "level1_stability_merged6")
MAX_K = 5
TOP_PER_K = 10
FREQ_MIN = 4  # 6 次中至少 4 次入选


def train_batches(patch):
    return (patch.loc[patch.splitData == "train_set", "BatchID"]
            .drop_duplicates().tolist())


def build_X(patch, batches):
    """按 screen_tube_subsets 的 TUBES 顺序构建 (B,66,3)。"""
    X = np.zeros((len(batches), len(TUBES), 3), dtype=np.float64)
    for bi, b in enumerate(batches):
        sub = patch[patch.BatchID == b]
        for ti, (hue, lvl) in enumerate(TUBES):
            row = sub[(sub.hue == hue) & np.isclose(sub.level, float(lvl))]
            if len(row) != 1:
                raise RuntimeError(f"patch_means 缺行: {b} {hue}-{lvl}")
            r = row.iloc[0]
            X[bi, ti, :] = [r.B_mean, r.G_mean, r.R_mean]
    return X


def run_fold(patch, b, out_root):
    fold_dir = os.path.join(out_root, f"fold_{b}")
    os.makedirs(fold_dir, exist_ok=True)
    fold_csv = os.path.join(fold_dir, "patch_means_fold.csv")
    patch[patch.BatchID != b].to_csv(fold_csv, index=False)
    top_csv = os.path.join(fold_dir, f"level1_top{TOP_PER_K}_by_k.csv")
    if not os.path.exists(top_csv):
        cmd = [sys.executable, SCREEN, f"--patch_means={fold_csv}",
               "--max_k=5", f"--top_per_k={TOP_PER_K}", "--skip_extra",
               f"--out_dir={fold_dir}"]
        print(f"[fold] 留出 {b}，运行筛选 ...", flush=True)
        with open(os.path.join(fold_dir, "run.log"), "w") as fh:
            r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            raise RuntimeError(f"fold {b} 筛选失败，见 {fold_dir}/run.log")
    df = pd.read_csv(top_csv)
    df.insert(0, "fold", b)
    return df


def nested_eval(patch, batches, all_top):
    """用内层 top1 子集评估留出 batch。"""
    X = build_X(patch, batches)
    rows = []
    for b in batches:
        bi = batches.index(b)
        inner = [i for i in range(len(batches)) if i != bi]
        sub = all_top[(all_top.fold == b) & (all_top.rank_within_k == 1)]
        for _, r in sub.iterrows():
            tubes = [x.strip() for x in str(r["tubes"]).split(",")]
            idx = np.array([TUBE_NAMES.index(x) for x in tubes], dtype=int)
            m = X[:, idx, :].mean(axis=1)                 # (B,3)
            ref = m[inner].mean(axis=0)                   # (3,)
            f = ref[None, :] / (m + 1e-6)                 # (B,3)
            Y = X * f[:, None, :]                         # (B,66,3)
            ybar = Y[inner].mean(axis=0)                  # (66,3)
            dev = np.abs(np.log(np.clip(Y[bi], 1e-12, None)) -
                         np.log(np.clip(ybar, 1e-12, None)))
            mask = np.ones(66, dtype=bool)
            mask[idx] = False
            dev_b = float(dev[mask, :].mean())
            rows.append({"k": int(r["k"]), "fold": b, "tubes": r["tubes"],
                         "dev_b": dev_b})
    return pd.DataFrame(rows)


def main():
    patch = pd.read_csv(PATCH)
    batches = train_batches(patch)
    if len(batches) != 6:
        raise SystemExit(f"expected 6 training photo sets, got {len(batches)}")
    os.makedirs(OUT, exist_ok=True)

    all_top = pd.concat([run_fold(patch, b, OUT) for b in batches],
                        ignore_index=True)
    all_top.to_csv(os.path.join(OUT, "level1_stability_all.csv"), index=False)

    # 每个 k、每个子集的入选频率与平均指标
    rows = []
    for (k, tubes), g in all_top.groupby(["k", "tubes"]):
        rows.append({
            "k": int(k), "tubes": tubes,
            "freq": len(g) / len(batches),
            "n_selected": len(g),
            "mean_rank": float(g.rank_within_k.mean()),
            "best_rank": int(g.rank_within_k.min()),
            "mean_cv": float(g.cv_heldout.mean()),
            "sd_cv": float(g.cv_heldout.std()),
        })
    stab = pd.DataFrame(rows)
    stab = stab.sort_values(["k", "freq", "mean_rank", "mean_cv"],
                            ascending=[True, False, True, True])
    stab.to_csv(os.path.join(OUT, "level1_stability_by_k.csv"), index=False)

    # 稳定性 top5：freq >= 4 优先，不足则按排序补齐
    top5 = []
    for k in range(1, MAX_K + 1):
        sub = stab[stab.k == k].copy()
        sub["pass"] = sub.freq >= FREQ_MIN
        sub = sub.sort_values(["pass", "freq", "mean_rank", "mean_cv"],
                              ascending=[False, False, True, True])
        top5.append(sub.head(5))
    top5 = pd.concat(top5, ignore_index=True)
    top5.to_csv(os.path.join(OUT, "level1_stability_top5_by_k.csv"), index=False)

    # 阶段二候选：稳定性 top5 + 全量筛选 top3
    cand = []
    for k in range(1, MAX_K + 1):
        sub = top5[top5.k == k]
        for r, (_, row) in enumerate(sub.iterrows(), start=1):
            cand.append({"tag": f"k{k}_st{r:02d}", "k": k,
                         "rank_within_k": r, "tubes": row.tubes,
                         "source": "stability"})
        if os.path.exists(FULL_TOP):
            full = pd.read_csv(FULL_TOP)
            full = full[(full.k == k) & (full.rank_within_k <= 3)]
            existing = {x["tubes"] for x in cand if x["k"] == k}
            for _, row in full.iterrows():
                if row.tubes in existing:
                    continue
                r = len([x for x in cand if x["k"] == k]) + 1
                cand.append({"tag": f"k{k}_fs{r:02d}", "k": k,
                             "rank_within_k": r, "tubes": row.tubes,
                             "source": "full_top3"})
    cand = pd.DataFrame(cand)
    cand.to_csv(os.path.join(OUT, "candidates_stage2.csv"), index=False)

    # 嵌套外层评估
    ne = nested_eval(patch, batches, all_top)
    ne.to_csv(os.path.join(OUT, "level1_nested_eval.csv"), index=False)
    summ = (ne.groupby("k")["dev_b"].agg(["mean", "std", "count"])
            .reset_index().rename(columns={"mean": "dev_mean", "std": "dev_sd",
                                           "count": "n_folds"}))
    summ.to_csv(os.path.join(OUT, "level1_nested_eval_summary.csv"), index=False)

    print("\n=== stability top5 ===")
    print(top5[["k", "tubes", "freq", "mean_rank", "mean_cv"]]
          .to_string(index=False))
    print("\n=== nested eval ===")
    print(summ.to_string(index=False))
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
