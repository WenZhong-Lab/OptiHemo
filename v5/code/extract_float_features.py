#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_float_features.py
=========================
方案 B：校正后保留 float32，在 float ROI 上提 43 维特征（分割仍用 uint8 副本）。

用法：
  python extract_float_features.py --tag=k2_r02 --tubes="OR-4,BR-3" \
      --out_dir=model_v5/calib_level_selection/merged6_float/k2_r02
"""

import argparse
import glob
import os
import time

import cv2
import numpy as np
import pandas as pd
from scipy.stats import skew
from skimage import color

import plasma_pipeline as pp


def extract_features_float(region_bgr):
    rgb = region_bgr[..., ::-1].astype(np.float32)
    rgb_median = np.median(rgb, axis=(0, 1))
    rgb_std = np.std(rgb, axis=(0, 1))
    rgb_skew = skew(rgb, axis=(0, 1))

    hsv = color.rgb2hsv(rgb / 255.0)
    hsv_median = np.median(hsv, axis=(0, 1))
    hsv_std = np.std(hsv, axis=(0, 1))
    hsv_skew = skew(hsv, axis=(0, 1))

    lab = color.rgb2lab(rgb / 255.0)
    lab_median = np.median(lab, axis=(0, 1))
    lab_std = np.std(lab, axis=(0, 1))
    lab_skew = skew(lab, axis=(0, 1))

    J = lab_median[0]
    M = np.sqrt(lab_median[1] ** 2 + lab_median[2] ** 2)
    h_cam = np.arctan2(lab_median[2], lab_median[1])

    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    U = -0.14713 * R - 0.28886 * G + 0.436 * B + 128.0
    V = 0.615 * R - 0.51499 * G - 0.10001 * B + 128.0
    yuv_median = np.array([np.median(Y), np.median(U), np.median(V)])

    rf = rgb / 255.0
    k = 1 - np.max(rf, axis=2)
    c = (1 - rf[:, :, 0] - k) / (1 - k + 1e-6)
    m = (1 - rf[:, :, 1] - k) / (1 - k + 1e-6)
    y_cmyk = (1 - rf[:, :, 2] - k) / (1 - k + 1e-6)
    cmyk_median = np.array([np.median(c), np.median(m),
                            np.median(y_cmyk), np.median(k)])
    yuv_cmyk = np.concatenate([yuv_median, cmyk_median])

    contrast = pp.extract_color_contrast_features(rgb)
    plasma = pp.extract_plasma_specific_features(rgb)

    feats = np.concatenate([
        rgb_median, rgb_std, rgb_skew,
        hsv_median, hsv_std, hsv_skew,
        lab_median, lab_std, lab_skew,
        [J, M, h_cam], yuv_cmyk, contrast, plasma,
    ])
    feats = np.nan_to_num(feats, nan=0.0, posinf=1e6, neginf=-1e6)
    return feats.reshape(1, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tubes", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--correction_order", default="image_first",
                    choices=["image_first", "roi_first"],
                    help="roi_first: 先在原始图上选 ROI，再只对 ROI 做 float 校正")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tubes = []
    for x in args.tubes.split(","):
        hue, lvl = x.strip().split("-")
        tubes.append((hue, float(lvl)))
    pp.CALIB_TUBES = tubes

    s = pd.read_csv(os.path.join(pp.CUR_DIR, "sample_list.txt"), sep="\t")
    samples = s[s.exclude == 0].reset_index(drop=True)
    split = pd.read_csv(os.path.join(pp.CUR_DIR, "splitdata_formodel.txt"), sep="\t")
    train_b = split.loc[split.splitData == "train_set", "BatchID-lab"].tolist()
    all_b = sorted(set(samples.BatchID))
    factors, _ = pp.compute_correction_factors(
        pp.DATA_DIR, train_b, all_b, pp.CALIB_TARGET_REGION)

    rows, names, batches, concs = [], [], [], []
    failed = []
    t0 = time.time()
    for i, r in samples.iterrows():
        p = glob.glob(os.path.join(pp.DATA_DIR, r.BatchID, "plasma",
                                   str(int(r.SampleID)), "*.jpg"))
        if not p:
            failed.append((r.SampleName, "no jpg")); continue
        img = cv2.imread(p[0])
        if img is None:
            failed.append((r.SampleName, "read fail")); continue
        f = factors[r.BatchID].astype(np.float32)
        if args.correction_order == "roi_first":
            # 原始图上固定 ROI，再只对 ROI 做 float 校正
            y, x, hh, ww = pp.select_target_region(
                img, pp.PLASMA_TARGET_REGION)
            roi_f = np.clip(
                img[y:y+hh, x:x+ww].astype(np.float32) *
                f.reshape(1, 1, 3), 0, 255)
            feats = extract_features_float(roi_f).ravel()
        else:
            img_f = np.clip(img.astype(np.float32) * f.reshape(1, 1, 3),
                            0, 255).astype(np.float32)
            y, x, hh, ww = pp.select_target_region(
                np.clip(np.floor(img_f + 0.5), 0, 255).astype(np.uint8),
                pp.PLASMA_TARGET_REGION)
            feats = extract_features_float(img_f[y:y+hh, x:x+ww]).ravel()
        rows.append(feats); names.append(r.SampleName)
        batches.append(r.BatchID); concs.append(r.Concentration)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(samples)} ({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(np.vstack(rows), columns=pp.FEATURE_NAMES)
    df["SampleName"] = names
    df["BatchID"] = batches
    df["Concentration"] = concs
    out = os.path.join(args.out_dir, "features_float.csv")
    df.to_csv(out, sep="\t", index=False)
    print(f"[{args.tag}] saved {df.shape} -> {out}; "
          f"{time.time()-t0:.1f}s; failed={len(failed)}")
    if failed:
        print("failed:", failed[:10])


if __name__ == "__main__":
    main()
