#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
screen_tube_subsets.py
======================
第一级：枚举 66 管中所有 1–4 管子集（768,691 个），计算无标签功能指标。

主指标（用于排序）
------------------
CV_heldout(S)：用子集 S 的因子 f_S 去校正 t∉S 的其余 66−k 管，
               计算这些管在训练批次之间的跨批次 CV%，对 t∉S 和 B/G/R 取平均。
               越低越好。

辅助指标（只报告，不参与主排序）
--------------------------------
- f66 MALR：子集因子与完整 66 管因子的平均绝对 log 比误差（诊断）
- reduction：相对未校正 raw CV 的降幅
- SNR：选中管的批次间 SD / 管内像素 SD
- saturation：选中管的 255 饱和比例
- structure：single / same_level / same_hue / 2x2 / mixed

输出（默认 model_v5/calib_level_selection/level1_screen/）
--------------------------------------------------------
  level1_metrics_all.npz       全部子集的指标数组
  level1_top2000.csv           全局 top 2000 明细（含管名、k、指标、structure）
  level1_k_distribution.csv    top 2000/5000/10000/all 的 k 分布
  level1_top2000_by_k.csv      每 k 在 top 2000 中的代表
  level1_top{top_per_k}_by_k.csv  每 k 校正后最优（阶段二候选）
  level1_top3_mixed_by_k.csv   每 k 混合 corrected/uncorrected 的 top3
  level1_summary.md            可读摘要
"""

import argparse
import itertools
import math
import os
import sys
import time

import numpy as np
import pandas as pd

CUR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATCH = os.path.join(CUR, 'model_v5', 'calib_level_selection', 'patch_means.csv')
DEFAULT_OUT = os.path.join(CUR, 'model_v5', 'calib_level_selection', 'level1_screen')

HUES = ['GY', 'YG', 'Y', 'OY', 'OR', 'BR']
LEVELS = [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
TUBES = [(h, l) for h in HUES for l in LEVELS]  # 66, 固定顺序
TUBE_NAMES = [f'{h}-{("%g" % l)}' for h, l in TUBES]
HUE_INDEX = {h: i for i, h in enumerate(HUES)}
LEVEL_INDEX = {float(l): i for i, l in enumerate(LEVELS)}
STRUCT_NAMES = ['single', 'same_level', 'same_hue', '2x2', 'mixed']


def log(msg=''):
    print(msg, flush=True)


def level_tag(l):
    return '0.5' if abs(float(l) - 0.5) < 1e-9 else str(int(round(float(l))))


def build_arrays(patch_csv):
    df = pd.read_csv(patch_csv)
    split = df[['BatchID', 'splitData', 'photo_set']].drop_duplicates()
    train = split.loc[split.splitData == 'train_set', 'BatchID'].tolist()
    train_sets = split.loc[split.splitData == 'train_set', 'photo_set'].unique().tolist()
    reps = []
    for s in train_sets:
        reps.append(split.loc[(split.splitData == 'train_set') &
                              (split.photo_set == s), 'BatchID'].iloc[0])
    if len(train) < 3:
        log(f'[WARN] only {len(train)} training batches; cross-batch CV may be unstable')
    if len(reps) < 2:
        log(f'[WARN] only {len(reps)} unique training photo sets')

    B = len(train)
    T = len(TUBES)
    X = np.zeros((B, T, 3), dtype=np.float32)
    Xs = np.zeros((len(reps), T, 3), dtype=np.float32)
    tube_snr = np.zeros(T, dtype=np.float32)
    tube_sat = np.zeros(T, dtype=np.float32)
    tube_sd = np.zeros(T, dtype=np.float32)

    for ti, (hue, lvl) in enumerate(TUBES):
        sub = df[(df.hue == hue) & (np.isclose(df.level, float(lvl)))]
        sub = sub.set_index('BatchID')
        for bi, b in enumerate(train):
            r = sub.loc[b]
            X[bi, ti, 0] = r.B_mean
            X[bi, ti, 1] = r.G_mean
            X[bi, ti, 2] = r.R_mean
        for bi, b in enumerate(reps):
            r = sub.loc[b]
            Xs[bi, ti, 0] = r.B_mean
            Xs[bi, ti, 1] = r.G_mean
            Xs[bi, ti, 2] = r.R_mean
        # SNR: between-batch SD / within-tube pixel SD
        means = X[:, ti, :]
        between = means.std(axis=0)
        within = np.array([sub.loc[b, ['B_sd', 'G_sd', 'R_sd']].values.astype(float)
                           for b in train]).mean(axis=0)
        tube_snr[ti] = float(np.mean(between / (within + 1e-6)))
        tube_sd[ti] = float(np.mean(within))
        sat = np.array([sub.loc[b, ['B_sat255', 'G_sat255', 'R_sat255']].values.astype(float)
                        for b in train]).mean()
        tube_sat[ti] = float(sat)

    return X, Xs, train, reps, tube_snr, tube_sat, tube_sd


def f66_factors(X):
    m = X.mean(axis=1)  # (B,3) over all 66 tubes
    ref = m.mean(axis=0)
    f = ref[None, :] / (m + 1e-6)
    return f, ref


def raw_cv(X):
    """Per-tube per-channel cross-batch CV% (B,66,3) -> (66,3)."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    return 100.0 * sd / (mu + 1e-6)


def process_chunk(X, Xs, idx, k, raw_cv_t, f66, tube_snr, tube_sat):
    """idx: (M,k) int; returns dict of arrays for this chunk."""
    M = idx.shape[0]
    idx = idx.astype(np.intp)

    # Panel mean / factor
    Xsel = X[:, idx, :]               # (B,M,k,3)
    m = Xsel.mean(axis=2).transpose(1, 0, 2)  # (M,B,3)
    r = m.mean(axis=1)                # (M,3)
    f = r[:, None, :] / (m + 1e-6)    # (M,B,3)

    # Correct all 66 tubes, then mask held-out
    Y = X[None, :, :, :] * f[:, :, None, :]   # (M,B,66,3)
    mu = Y.mean(axis=1)               # (M,66,3)
    sd = Y.std(axis=1)
    cv_all = 100.0 * sd / (mu + 1e-6)

    mask = np.ones((M, 66), dtype=np.float32)
    mask[np.arange(M)[:, None], idx] = 0.0

    denom = (66 - k) * 3.0
    cv_held = (cv_all * mask[:, :, None]).sum(axis=(1, 2)) / denom
    raw_held = (raw_cv_t[None, :, :] * mask[:, :, None]).sum(axis=(1, 2)) / denom
    reduction = 100.0 * (raw_held - cv_held) / (raw_held + 1e-9)

    # f66 fidelity (diagnostic)
    logf = np.log(np.clip(f, 1e-12, None))
    logf66 = np.log(np.clip(f66, 1e-12, None))
    malr66 = np.abs(logf - logf66[None, :, :]).mean(axis=(1, 2))

    # SNR / saturation of selected tubes
    snr = tube_snr[idx].mean(axis=1)
    sat = tube_sat[idx].mean(axis=1)

    # Composition / structure
    hues_sel = np.vectorize(HUE_INDEX.get)(np.array([TUBES[i][0] for i in range(66)]))[idx]
    # 上面这行太绕；直接用预计算数组替代
    return {
        'idx': idx,
        'cv': cv_held.astype(np.float32),
        'raw': raw_held.astype(np.float32),
        'reduction': reduction.astype(np.float32),
        'malr66': malr66.astype(np.float32),
        'snr': snr.astype(np.float32),
        'sat': sat.astype(np.float32),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--patch_means', default=DEFAULT_PATCH)
    ap.add_argument('--out_dir', default=DEFAULT_OUT)
    ap.add_argument('--top_n', type=int, default=2000)
    ap.add_argument('--top_per_k', type=int, default=3)
    ap.add_argument('--chunk_size', type=int, default=2000)
    ap.add_argument('--max_k', type=int, default=4)
    ap.add_argument('--skip_extra', action='store_true',
                    help='跳过 R/dev 等附加指标（稳定性折内筛选用，约 2.5 倍加速）')
    args = ap.parse_args()

    out = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(CUR, args.out_dir)
    os.makedirs(out, exist_ok=True)

    t0 = time.time()
    log('=' * 78)
    log('Level 1: all 1-4 tube subsets, label-free screening')
    log('=' * 78)
    log(f'patch_means: {args.patch_means}')
    log(f'out_dir:     {out}')

    X, Xs, train, reps, tube_snr, tube_sat, tube_sd = build_arrays(args.patch_means)
    log(f'training batches: {len(train)}; unique-set reps: {len(reps)}; tubes: {X.shape[1]}')
    f66, ref66 = f66_factors(X)
    raw = raw_cv(X)  # (66,3)

    # precompute hue/level index arrays
    hue_idx_all = np.array([HUE_INDEX[h] for h, _ in TUBES], dtype=np.int16)
    level_idx_all = np.array([LEVEL_INDEX[float(l)] for _, l in TUBES], dtype=np.int16)

    all_idx = []      # padded (N,4) int16
    all_k = []
    all_cv = []
    all_raw = []
    all_red = []
    all_Rmean = []
    all_Rmed = []
    all_devmean = []
    all_devsd = []
    all_cvmed = []
    all_rawmed = []
    all_dmean = []
    all_dmed = []
    all_malr = []
    all_snr = []
    all_sat = []
    all_struct = []
    all_nh = []
    all_nl = []
    all_lmin = []
    all_lmax = []

    for k in range(1, args.max_k + 1):
        combos = np.array(list(itertools.combinations(range(66), k)), dtype=np.int16)
        N = len(combos)
        log(f'\nk={k}: {N:,} subsets; chunk={args.chunk_size}')
        for start in range(0, N, args.chunk_size):
            idx = combos[start:start + args.chunk_size]
            M = len(idx)
            # panel factor
            Xsel = X[:, idx.astype(np.intp), :]  # (B,M,k,3)
            m = Xsel.mean(axis=2).transpose(1, 0, 2)
            r = m.mean(axis=1)
            f = r[:, None, :] / (m + 1e-6)       # (M,B,3)
            Y = X[None, :, :, :] * f[:, :, None, :]
            mu = Y.mean(axis=1)
            sd = Y.std(axis=1)
            cv_all = 100.0 * sd / (mu + 1e-6)
            mask = np.ones((M, 66), dtype=np.float32)
            mask[np.arange(M)[:, None], idx.astype(np.intp)] = 0.0
            denom = (66 - k) * 3.0
            cv_held = (cv_all * mask[:, :, None]).sum(axis=(1, 2)) / denom
            raw_held = (raw[None, :, :] * mask[:, :, None]).sum(axis=(1, 2)) / denom
            reduction = 100.0 * (raw_held - cv_held) / (raw_held + 1e-9)

            if args.skip_extra:
                R_mean = np.zeros(M, dtype=np.float32)
                R_med = np.zeros(M, dtype=np.float32)
                dev_mean = np.zeros(M, dtype=np.float32)
                dev_sd = np.zeros(M, dtype=np.float32)
                cv_med = np.zeros(M, dtype=np.float32)
                raw_med = np.zeros(M, dtype=np.float32)
                delta_mean = np.zeros(M, dtype=np.float32)
                delta_med = np.zeros(M, dtype=np.float32)
            else:
                # 逐管相对降幅：每根管用自己的 raw CV 作分母，避免补集不同导致不可比
                ratio = cv_all / (raw[None, :, :] + 1e-12)
                rrel = 1.0 - ratio
                R_mean = (rrel * mask[:, :, None]).sum(axis=(1, 2)) / denom
                masked_r = np.where(mask[:, :, None] > 0, rrel, np.nan).reshape(M, -1)
                R_med = np.nanmedian(masked_r, axis=1)

                # 中位数口径：校正后 CV / 配对 raw CV / 绝对降幅
                cv_masked = np.where(mask[:, :, None] > 0, cv_all, np.nan).reshape(M, -1)
                cv_med = np.nanmedian(cv_masked, axis=1)
                raw_rep = np.broadcast_to(raw[None, :, :], (M, 66, 3))
                raw_masked = np.where(mask[:, :, None] > 0, raw_rep, np.nan).reshape(M, -1)
                raw_med = np.nanmedian(raw_masked, axis=1)
                delta_all = raw_rep - cv_all
                delta_masked = np.where(mask[:, :, None] > 0, delta_all, np.nan).reshape(M, -1)
                delta_mean = raw_held - cv_held
                delta_med = np.nanmedian(delta_masked, axis=1)

                # 每批偏差：校正后 log 值相对跨批次均值的平均绝对偏差
                logY = np.log(np.clip(Y, 1e-12, None))
                dev = np.abs(logY - logY.mean(axis=1, keepdims=True))
                dev_b = (dev * mask[:, None, :, None]).sum(axis=(2, 3)) / denom
                dev_mean = dev_b.mean(axis=1)
                dev_sd = dev_b.std(axis=1)

            logf = np.log(np.clip(f, 1e-12, None))
            logf66 = np.log(np.clip(f66, 1e-12, None))
            malr = np.abs(logf - logf66[None, :, :]).mean(axis=(1, 2))

            snr = tube_snr[idx.astype(np.intp)].mean(axis=1)
            sat = tube_sat[idx.astype(np.intp)].mean(axis=1)

            hues = hue_idx_all[idx.astype(np.intp)]      # (M,k)
            lvls = level_idx_all[idx.astype(np.intp)]
            nh = 1 + (np.diff(np.sort(hues, axis=1), axis=1) != 0).sum(axis=1)
            nl = 1 + (np.diff(np.sort(lvls, axis=1), axis=1) != 0).sum(axis=1)
            lvl_val = np.array(LEVELS, dtype=np.float32)
            lvals = lvl_val[lvls]
            lmin = lvals.min(axis=1)
            lmax = lvals.max(axis=1)

            code = np.full(M, 4, dtype=np.int8)
            code[(nl == 1)] = 1
            code[(nh == 1)] = 2
            code[(k == 4) & (nh == 2) & (nl == 2)] = 3
            if k == 1:
                code[:] = 0

            pad = np.full((M, args.max_k), -1, dtype=np.int16)
            pad[:, :k] = idx
            all_idx.append(pad)
            all_k.append(np.full(M, k, dtype=np.int8))
            all_cv.append(cv_held.astype(np.float32))
            all_raw.append(raw_held.astype(np.float32))
            all_red.append(reduction.astype(np.float32))
            all_Rmean.append(R_mean.astype(np.float32))
            all_Rmed.append(R_med.astype(np.float32))
            all_devmean.append(dev_mean.astype(np.float32))
            all_devsd.append(dev_sd.astype(np.float32))
            all_cvmed.append(cv_med.astype(np.float32))
            all_rawmed.append(raw_med.astype(np.float32))
            all_dmean.append(delta_mean.astype(np.float32))
            all_dmed.append(delta_med.astype(np.float32))
            all_malr.append(malr.astype(np.float32))
            all_snr.append(snr.astype(np.float32))
            all_sat.append(sat.astype(np.float32))
            all_struct.append(code)
            all_nh.append(nh.astype(np.int8))
            all_nl.append(nl.astype(np.int8))
            all_lmin.append(lmin.astype(np.float32))
            all_lmax.append(lmax.astype(np.float32))
            if (start // args.chunk_size + 1) % 50 == 0:
                log(f'  k={k}: {min(start + args.chunk_size, N):,}/{N:,} '
                    f'({time.time()-t0:.0f}s)')

    subset_idx = np.concatenate(all_idx, axis=0)
    k_arr = np.concatenate(all_k)
    cv = np.concatenate(all_cv)
    raw_arr = np.concatenate(all_raw)
    red = np.concatenate(all_red)
    R_mean = np.concatenate(all_Rmean)
    R_med = np.concatenate(all_Rmed)
    dev_mean = np.concatenate(all_devmean)
    dev_sd = np.concatenate(all_devsd)
    cv_med = np.concatenate(all_cvmed)
    raw_med = np.concatenate(all_rawmed)
    delta_mean = np.concatenate(all_dmean)
    delta_med = np.concatenate(all_dmed)
    malr = np.concatenate(all_malr)
    snr = np.concatenate(all_snr)
    sat = np.concatenate(all_sat)
    struct = np.concatenate(all_struct)
    nh = np.concatenate(all_nh)
    nl = np.concatenate(all_nl)
    lmin = np.concatenate(all_lmin)
    lmax = np.concatenate(all_lmax)

    expected = sum(math.comb(66, k) for k in range(1, args.max_k + 1))
    assert len(cv) == expected, (len(cv), expected)
    log(f'\ntotal subsets: {len(cv):,}; elapsed {time.time()-t0:.1f}s')

    np.savez_compressed(
        os.path.join(out, 'level1_metrics_all.npz'),
        subset_idx=subset_idx, k=k_arr, cv=cv, raw=raw_arr, reduction=red,
        R_mean=R_mean, R_median=R_med, dev_mean=dev_mean, dev_sd=dev_sd,
        cv_median=cv_med, raw_median=raw_med, delta_mean=delta_mean,
        delta_median=delta_med,
        malr66=malr, snr=snr, sat=sat, structure=struct,
        n_hues=nh, n_levels=nl, min_level=lmin, max_level=lmax,
    )

    order = np.argsort(cv)
    topn = min(args.top_n, len(cv))
    top = order[:topn]

    max_k = args.max_k
    # k distribution
    rows = []
    for N in [2000, 5000, 10000, len(cv)]:
        sel = order[:min(N, len(cv))]
        counts = np.bincount(k_arr[sel].astype(np.int64), minlength=max_k + 1)[1:max_k + 1]
        rows.append({'top_N': N,
                     **{f'k={k}': int(counts[k - 1]) for k in range(1, max_k + 1)},
                     'total': int(sum(counts))})
    kdist = pd.DataFrame(rows)
    kdist.to_csv(os.path.join(out, 'level1_k_distribution.csv'), index=False)
    log('\n=== k distribution ===')
    log(kdist.to_string(index=False))

    # top 2000 details
    def decode(row):
        return ','.join(TUBE_NAMES[i] for i in row if i >= 0)

    records = []
    for rank, i in enumerate(top, start=1):
        records.append({
            'rank': rank,
            'k': int(k_arr[i]),
            'tubes': decode(subset_idx[i]),
            'cv_heldout': float(cv[i]),
            'raw_cv_held': float(raw_arr[i]),
            'reduction_pct': float(red[i]),
            'delta_mean': float(delta_mean[i]),
            'delta_median': float(delta_med[i]),
            'cv_median': float(cv_med[i]),
            'raw_median': float(raw_med[i]),
            'R_mean': float(R_mean[i]),
            'R_median': float(R_med[i]),
            'dev_mean': float(dev_mean[i]),
            'dev_sd': float(dev_sd[i]),
            'malr66': float(malr[i]),
            'snr': float(snr[i]),
            'sat255': float(sat[i]),
            'structure': STRUCT_NAMES[int(struct[i])],
            'n_hues': int(nh[i]),
            'n_levels': int(nl[i]),
            'min_level': float(lmin[i]),
            'max_level': float(lmax[i]),
        })
    topdf = pd.DataFrame(records)
    topdf.to_csv(os.path.join(out, f'level1_top{topn}.csv'), index=False)

    # per-k best in top 2000
    byk = []
    for k in range(1, max_k + 1):
        sub = topdf[topdf.k == k].head(10)
        if not sub.empty:
            byk.append(sub)
    if byk:
        pd.concat(byk).to_csv(os.path.join(out, 'level1_top2000_by_k.csv'), index=False)

    # per-k best overall (top 3 each) —— 阶段二候选来源
    byk_all = []
    for kk in range(1, max_k + 1):
        idx_k = np.where(k_arr == kk)[0]
        order_k = idx_k[np.argsort(cv[idx_k])[:args.top_per_k]]
        for r, i in enumerate(order_k, start=1):
            byk_all.append({
                'rank_within_k': r, 'k': kk, 'tubes': decode(subset_idx[i]),
                'cv_heldout': float(cv[i]), 'raw_cv_held': float(raw_arr[i]),
                'reduction_pct': float(red[i]),
                'delta_mean': float(delta_mean[i]), 'delta_median': float(delta_med[i]),
                'cv_median': float(cv_med[i]), 'raw_median': float(raw_med[i]),
                'R_mean': float(R_mean[i]), 'R_median': float(R_med[i]),
                'dev_mean': float(dev_mean[i]), 'dev_sd': float(dev_sd[i]),
                'malr66': float(malr[i]), 'snr': float(snr[i]),
                'sat255': float(sat[i]), 'structure': STRUCT_NAMES[int(struct[i])],
                'n_hues': int(nh[i]), 'n_levels': int(nl[i]),
                'min_level': float(lmin[i]), 'max_level': float(lmax[i]),
            })
    byk_all_df = pd.DataFrame(byk_all)
    byk_all_df.to_csv(os.path.join(out, f'level1_top{args.top_per_k}_by_k.csv'), index=False)

    # 每 k 混合 top3：corrected 与配对 uncorrected 同榜排序
    mixed = []
    for kk in range(1, max_k + 1):
        idx_k = np.where(k_arr == kk)[0]
        vals = np.concatenate([cv[idx_k], raw_arr[idx_k]])
        src = np.concatenate([idx_k, idx_k])
        is_unc = np.concatenate([np.zeros(len(idx_k), dtype=bool),
                                 np.ones(len(idx_k), dtype=bool)])
        top_m = np.argsort(vals)[:3]
        for rank, t in enumerate(top_m, start=1):
            i = src[t]
            mixed.append({
                'rank_within_k': rank, 'k': kk,
                'mode': 'uncorrected' if is_unc[t] else 'corrected',
                'tubes': decode(subset_idx[i]),
                'cv_heldout': float(vals[t]),
                'paired_raw': float(raw_arr[i]),
                'reduction_pct': float(red[i]) if not is_unc[t] else 0.0,
            })
    mixed_df = pd.DataFrame(mixed)
    mixed_df.to_csv(os.path.join(out, 'level1_top3_mixed_by_k.csv'), index=False)

    # summary
    lines = []
    lines.append('# Level 1 筛选摘要\n')
    lines.append(f'- 子集总数：{len(cv):,}')
    lines.append(f'- 主指标：CV_heldout（留出管跨批次 CV，越低越好）')
    lines.append(f'- 训练批次：{len(train)}；唯一照片集：{len(reps)}')
    lines.append(f'- 运行时间：{time.time()-t0:.1f}s\n')
    lines.append('## k 分布\n')
    lines.append('| top_N | ' + ' | '.join(f'k={k}' for k in range(1, max_k + 1)) + ' | total |')
    lines.append('|---:|' + '---:|' * (max_k + 1))
    for _, r in kdist.iterrows():
        vals = ' | '.join(str(int(r[f'k={k}'])) for k in range(1, max_k + 1))
        lines.append(f"| {int(r['top_N'])} | {vals} | {int(r['total'])} |")
    lines.append('')
    lines.append('## top 20\n')
    lines.append('| rank | k | tubes | CV_heldout | reduction% | MALR66 | SNR | sat255 | structure |')
    lines.append('|---:|---:|---|---:|---:|---:|---:|---:|---|')
    for _, r in topdf.head(20).iterrows():
        lines.append(f"| {int(r['rank'])} | {int(r['k'])} | {r['tubes']} | "
                     f"{r['cv_heldout']:.6f} | {r['reduction_pct']:.2f} | "
                     f"{r['malr66']:.6f} | {r['snr']:.2f} | {r['sat255']:.3f} | {r['structure']} |")
    lines.append('')
    lines.append(f'## 每 k 最优 top{args.top_per_k}（阶段二候选）\n')
    lines.append('| k | rank | tubes | CV_heldout | raw_cv_held | delta_mean | delta_median | '
                 'cv_median | raw_median | R_mean | reduction% | MALR66 | structure |')
    lines.append('|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|')
    for _, r in byk_all_df.iterrows():
        lines.append(f"| {int(r['k'])} | {int(r['rank_within_k'])} | {r['tubes']} | "
                     f"{r['cv_heldout']:.6f} | {r['raw_cv_held']:.6f} | "
                     f"{r['delta_mean']:.4f} | {r['delta_median']:.4f} | "
                     f"{r['cv_median']:.4f} | {r['raw_median']:.4f} | "
                     f"{r['R_mean']:.4f} | {r['reduction_pct']:.2f} | "
                     f"{r['malr66']:.6f} | {r['structure']} |")
    lines.append('')
    lines.append('## 每 k 混合 top3（corrected vs uncorrected）\n')
    lines.append('| k | rank | mode | tubes | CV_heldout | paired_raw | reduction% |')
    lines.append('|---:|---:|---|---|---:|---:|---:|')
    for _, r in mixed_df.iterrows():
        lines.append(f"| {int(r['k'])} | {int(r['rank_within_k'])} | {r['mode']} | "
                     f"{r['tubes']} | {r['cv_heldout']:.6f} | {r['paired_raw']:.6f} | "
                     f"{r['reduction_pct']:.2f} |")
    lines.append('')
    lines.append('## structure 分布（top 2000）\n')
    sdist = topdf['structure'].value_counts()
    lines.append('| structure | n |')
    lines.append('|---|---:|')
    for s, n in sdist.items():
        lines.append(f'| {s} | {int(n)} |')
    lines.append('')
    lines.append('> 注：MALR66 只作诊断，不参与排序；排序只看 CV_heldout。')
    with open(os.path.join(out, 'level1_summary.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))

    log('\n=== top 20 ===')
    log(topdf.head(20)[['rank', 'k', 'tubes', 'cv_heldout', 'reduction_pct',
                        'malr66', 'structure']].to_string(index=False))
    log(f'\nSaved: {out}/level1_metrics_all.npz, level1_top{topn}.csv, '
        f'level1_top{args.top_per_k}_by_k.csv, level1_k_distribution.csv, level1_summary.md')
    log(f'Total elapsed: {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
