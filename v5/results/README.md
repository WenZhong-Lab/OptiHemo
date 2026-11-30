# OptiHemo V5 results

## final_model/

- `final_model_bundle.pkl` — deployed model (selector, top-3 base learners, Ridge meta-learner, calibration)
- `run_meta.json` — feature list, top-3 learners, meta α, calibration a/b, nested/test metrics
- `nested_pred.csv` — nested CV predictions on 182 training images
- `test_pred.csv` — independent test predictions on 344 images
- `oof_pred.csv`, `lobo_pred.csv` — training-side OOF and LOBO predictions
- `base_model_lobo_metrics.csv` — LOBO performance of the seven base models

## panel_selection/

- `reference_panel_selection.xlsx` — 15 candidate panels, Stage 1 CV, nested R²/RMSE, selected GY-5

## supplementary/

- `SupplementaryMaterial_Table__V5.xlsx` — Tables S1–S5

## figures/

- `Fig5_rfecv_selection_curve.*` — RFECV curve and 43-feature importance
- `Fig6_prediction_scatter.*` — nested CV and four-condition test scatters
- `Fig7_hemolysis_classification.*` — confusion matrices and banded accuracy
- `FigS1_features_vs_concentration_all_samples.pdf` — all 43 features vs CFHb
- `Fig_GY5_panel_calibration_cv.*` — held-out/test batch-correction performance

## tables/

- `fullA_results_by_config.csv` — 375 panel × weight configurations
- `fullA_calibration_folds.csv` — per-fold calibration results
- `fullA_summary_20261110.xlsx` — summary workbook
- `REPORT_fullA.md` — full A report
- `inference_timing_test344.csv` — per-image inference timing on 344 test images
- `Fig5_*`, `Fig6_*`, `Fig7_*`, `GY5_*` CSV files — source data for the figures
