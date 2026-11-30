#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_full_A_metaalpha_wgrid.py
=============================
全量 A：15 面板 × 25 权重状态（unweighted + 24 加权）
= 375 个完整配置。

- ROI-first + float32
- meta Ridge α: [0.01, 0.1, 1, 2, 5, 15, 20, 25, 30]
- 基模型网格不变
- 每折 Plan C auto 校准
- 10 并发 × n_jobs=12；BLAS 线程固定为 1，避免过度订阅
"""

import concurrent.futures as cf
import os
import subprocess
import sys
import time

import pandas as pd

CUR = os.path.dirname(os.path.abspath(__file__))
MAP = os.path.join(CUR, "model_v5", "calib_level_selection",
                   "merged6_stage2", "weight_combo_eval", "panel_group_map.csv")
FEAT_ROOT = os.path.join(CUR, "model_v5", "calib_level_selection",
                         "merged6_roi_first_float")
OUT_ROOT = os.path.join(CUR, "model_v5", "calib_level_selection",
                        "merged6_stage2", "weight_combo_eval",
                        "full_pipeline_roi_first_float_fullA")
SCRIPT = os.path.join(CUR, "full_pipeline_weighted_panel.py")
LOG_ROOT = os.path.join(CUR, "full_pipeline_fullA_logs")
os.makedirs(LOG_ROOT, exist_ok=True)

SCHEMES = ["unweighted"]
for T in (100, 125, 150, 175, 200, 250):
    for M in (5, 10, 15, 20):
        SCHEMES.append(f"w{T}_{M}")

MAX_WORKERS = 10
N_JOBS = 12


def run_one(job):
    tag, scheme = job
    feat = os.path.join(FEAT_ROOT, tag, "features_float.csv")
    out = os.path.join(OUT_ROOT, tag, scheme)
    os.makedirs(out, exist_ok=True)
    meta = os.path.join(out, "run_meta.json")
    if os.path.exists(meta):
        return tag, scheme, True, 0.0, "existing"
    log = os.path.join(LOG_ROOT, f"{tag}_{scheme}.log")
    env = os.environ.copy()
    for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        env[k] = "1"
    cmd = [sys.executable, SCRIPT,
           f"--tag={tag}", f"--scheme={scheme}", "--cal=auto",
           f"--features_csv={feat}", f"--n_jobs={N_JOBS}",
           f"--out_dir={out}"]
    t0 = time.time()
    with open(log, "w") as fh:
        rc = subprocess.run(cmd, cwd=CUR, env=env, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    return tag, scheme, (rc == 0 and os.path.exists(meta)), \
        round(time.time() - t0, 1), f"rc={rc}"


def main():
    panels = pd.read_csv(MAP)["tag"].tolist()
    jobs = [(t, s) for t in panels for s in SCHEMES]
    print(f"jobs={len(jobs)} panels={len(panels)} schemes={len(SCHEMES)} "
          f"workers={MAX_WORKERS} n_jobs={N_JOBS}", flush=True)
    with cf.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for f in cf.as_completed(futs):
            tag, scheme, ok, dt, status = f.result()
            print(f"[{'OK' if ok else 'FAIL'}] {tag} {scheme} "
                  f"{status} {dt}s", flush=True)


if __name__ == "__main__":
    main()
