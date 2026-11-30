# OptiHemo (Cell-Free Hemoglobin Quantification) — Model Card

**Version:** V5 (current release)
**Date:** 2026-11-30
**Intended use:** research-use optical estimation of plasma cell-free hemoglobin (CFHb) and
hemolysis classification at a 50 mg/dL threshold.

## Model summary

OptiHemo converts a single photograph of a centrifuged plasma tube into a quantitative CFHb
estimate. The deployed V5 model uses a single-tube **GY-5** color-reference panel for batch
correction, 25 color features selected by RFECV, and a weighted Ridge-stacking ensemble of Ridge,
Lasso, and Elastic Net base learners.

The previous V4 model remains available from the git history/tag `v1.0.1`; V4 and V5 numbers are not directly comparable.

## Data

| Split | Images | Plasma samples | Notes |
|---|---:|---:|---|
| Training | 182 | 182 | Six training batches; used for nested five-fold CV |
| Independent test | 344 | 86 | Same 86 samples imaged under four illumination conditions |
| Total | 526 | 268 | |

No separate internal validation set was used. The four test conditions were standard illumination,
baffled standard illumination, reduced illumination, and increased illumination.

## Pipeline

1. Plasma ROI is localized on the original image and cropped.
2. Batch-specific RGB factors are estimated from the GY-5 reference tube in each batch and applied
   to the cropped ROI in 32-bit floating point.
3. Forty-three color features are extracted from the corrected ROI.
4. RFECV with a standardized ElasticNet estimator (α = 0.1, l1_ratio = 0.8; five-fold stratified CV;
   R² scoring; minimum five features; seed 42) selects 25 features.
5. Seven regressors are tuned by five-fold grid search. The top three by leave-one-batch-out (LOBO)
   RMSE are used as base learners.
6. A Ridge meta-learner combines the base learners; its regularization parameter is selected from
   [0.01, 0.1, 1, 2, 5, 15, 20, 25, 30] (final α = 30).
7. Predictions are calibrated with `pred_cal = clip(a × pred + b, 0, None)`; final a = 1.047,
   b = −17.0.

### Sample weighting

`w100_20`: samples with CFHb ≤100 mg/dL receive weight 20; all other samples receive weight 1;
weights are normalized to a mean of 1. Sample weights are applied to base learners that support
weighted fitting. MLP and RFECV are unweighted.

### Calibration

Calibration parameters were selected on inner out-of-fold predictions with the following rule:

- eligible if calibrated R² ≥ uncalibrated R² − 0.005 and sensitivity at 50 mg/dL ≥ 0.95;
- among eligible pairs, maximize specificity;
- ties: higher R², then smaller |a − 1| + |b|/100, then smaller a and b;
- fallback: (a, b) = (1, 0).

During nested CV, calibration was fitted separately within each outer training fold. The final
model used the full training-set out-of-fold predictions. The independent test set was not used for
calibration.

## Selected features (25)

`rgb_r_std`, `rgb_b_std`, `rgb_r_skew`, `rgb_g_skew`, `rgb_b_skew`,
`hsv_h_median`, `hsv_s_median`, `hsv_v_median`, `hsv_h_std`, `hsv_v_std`,
`hsv_s_skew`, `Lab_a_median`, `Lab_b_median`, `Lab_a_std`, `Lab_b_std`,
`Lab_L_skew`, `Lab_a_skew`, `CIECAM02_M`, `CIECAM02_h_cam`, `yuv_v`,
`cmyk_y`, `rg_ratio_median`, `rb_ratio_median`, `bg_ratio_median`, `saturation`

## Performance

### Nested five-fold CV (n = 182)

| Metric | Value |
|---|---:|
| R² | 0.8567 |
| RMSE | 90.6 mg/dL |
| Hemolysis accuracy | 96.70% |
| Sensitivity | 96.88% |
| Specificity | 95.45% |
| FN / FP | 5 / 1 |

### Independent test (n = 344, pooled across four illumination conditions)

| Metric | Value |
|---|---:|
| R² (clipped at 1108.51 mg/dL) | 0.8802 |
| RMSE (clipped) | 103.1 mg/dL |
| Hemolysis accuracy | 96.51% |
| Sensitivity | 98.93% |
| Specificity | 85.94% |
| FN / FP | 3 / 9 |

Per-condition R² values were 0.8794 (standard), 0.8798 (baffle), 0.8689 (reduced), and 0.8927
(increased illumination).

### Classification by true CFHb band

| Band | Nested CV | Independent test |
|---|---:|---:|
| ≤100 mg/dL | 87.9% (n = 33) | 92.7% (n = 164) |
| 100–300 mg/dL | 95.8% (n = 48) | 100.0% (n = 24) |
| >300 mg/dL | 100.0% (n = 101) | 100.0% (n = 156) |

## Limitations

- Single-center study; independent test contains 86 biological samples (344 repeated images).
- Hemolysis was induced ex vivo by freeze–thaw; CFHb was measured with a colorimetric assay.
- The single-tube GY-5 panel has no redundancy if the reference image is compromised; long-term
  reagent stability and lot-to-lot variability were not evaluated.
- The independent-test specificity was 85.9% (9 false positives), and the ≤100 mg/dL band showed
  the lowest classification accuracy.
- No multicenter, multi-device, or prospective clinical validation has been performed.

## Reproduction

From the repository root:

```bash
pip install -r requirements.txt
bash v5/reproduce_model_v5.sh
```

The script verifies that predictions regenerated from
`v5/metadata/features_float_k1_r02.csv` and `v5/results/final_model/final_model_bundle.pkl` match
the stored test predictions. Raw images will be available from Zenodo (DOI to be added).

## Version history

| Version | Feature selection | Base learners | Validation | Test samples | Test R² |
|---|---|---|---|---|---:|
| V4 | 15 features, Ridge RFECV | RF + XGBoost + MLP | 80/20 internal + 164-image test | 41 | 0.9084–0.9395 |
| **V5** | **25 features, ElasticNet RFECV** | **Ridge + Lasso + Elastic Net** | **Nested 5-fold + 344-image test** | **86** | **0.8689–0.8927** |
