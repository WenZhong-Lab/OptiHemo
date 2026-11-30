# OptiHemo: Image-Based Quantification of Plasma Cell-Free Hemoglobin and Hemolysis Assessment

Here, we developed OptiHemo, an imaging- and machine-learning-based approach for rapid,
non-destructive CFHb quantification and automated hemolysis assessment.

Code and frozen artifacts accompanying the manuscript *"Rapid and Non-Destructive Imaging-Based
Quantification of Cell-Free Hemoglobin for Hemolysis Assessment"*.

OptiHemo estimates cell-free hemoglobin (CFHb) concentration from a single photograph of a
centrifuged plasma tube and classifies hemolysis at a 50 mg/dL threshold. The current release is
**V5**. The previous V4 model, code, and official outputs are retained under [`legacy_v4/`](legacy_v4/).

## Current model (V5)

| Component | Setting |
|---|---|
| Reference panel | Single-tube **GY-5** panel |
| Batch correction | Per-batch, per-channel multiplicative RGB correction (`scale_mean`); reference from the six training batches |
| Feature extraction | 43 color features from the batch-corrected plasma ROI |
| Feature selection | RFECV with standardized ElasticNet (α = 0.1, l1_ratio = 0.8); 25/43 features retained |
| Candidate regressors | Ridge, Lasso, Elastic Net, SVR, random forest, XGBoost, MLP |
| Base learners | Ridge, Lasso, Elastic Net (top three by leave-one-batch-out RMSE) |
| Meta-learner | Ridge stacking; α selected from [0.01, 0.1, 1, 2, 5, 15, 20, 25, 30]; final α = 30 |
| Sample weighting | `w100_20`: CFHb ≤100 mg/dL weighted 20; others weighted 1; normalized to mean 1 |
| Calibration | `pred_cal = clip(a × pred + b, 0, None)`; final a = 1.047, b = −17.0 |
| Decision threshold | 50 mg/dL |

### Data

- 526 modeling images from **268 plasma samples**
- Training: **182 images / 182 plasma samples** (six training batches)
- Independent test: **344 images / 86 plasma samples** (same 86 samples imaged under four
  illumination conditions: standard, baffle, reduced, and increased illumination)
- No separate internal validation set; training performance was assessed by nested five-fold CV

### Performance

| Evaluation | R² | RMSE (mg/dL) | Hemolysis accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|
| Nested five-fold CV (n = 182) | 0.8567 | 90.6 | 96.70% | 96.88% | 95.45% |
| Independent test, pooled (n = 344) | 0.8802 | 103.1 | 96.51% | 98.93% | 85.94% |

Independent-test R² by illumination condition: 0.8794 (standard), 0.8798 (baffle), 0.8689
(reduced), and 0.8927 (increased). R² and RMSE were calculated after clipping predictions at the
maximum training concentration (1108.51 mg/dL).

## Repository layout

```text
.
├── README.md
├── MODEL_CARD.md
├── LICENSE
├── requirements.txt
├── v5/
│   ├── code/
│   │   ├── reproduce_model_v5.py       # frozen-artifact reproduction
│   │   ├── full_pipeline_weighted_panel.py
│   │   ├── eval_weight_combo.py
│   │   ├── extract_float_features.py
│   │   ├── screen_tube_subsets.py
│   │   ├── screen_stability.py
│   │   ├── run_full_A_metaalpha_wgrid.py
│   │   ├── aggregate_fullA.py
│   │   ├── build_supplementary_tables_v5.py
│   │   ├── plot_style.py
│   │   └── plot_*.py
│   ├── metadata/
│   │   ├── sample_list.txt
│   │   ├── splitdata_formodel.txt
│   │   ├── panel_group_map.csv
│   │   ├── patch_means.csv
│   │   └── features_float_k1_r02.csv
│   ├── reproduce_model_v5.sh
│   └── results/
│       ├── final_model/                # bundle, run metadata, predictions
│       ├── panel_selection/            # 15-panel selection table
│       ├── supplementary/              # Supplementary Tables S1–S5
│       ├── figures/                    # main and supplementary figures
│       └── tables/                     # full 375-configuration results and timing
└── legacy_v4/                          # previous V4 release, retained for traceability
```

## Quick reproduction

The final model can be reproduced from the frozen feature matrix without raw images:

```bash
pip install -r requirements.txt
bash v5/reproduce_model_v5.sh
```

The script loads `v5/results/final_model/final_model_bundle.pkl`, applies it to the 344 independent
test images in `v5/metadata/features_float_k1_r02.csv`, and verifies that the regenerated
predictions match `v5/results/final_model/test_pred.csv`.

## Data

The 526 plasma images and the standard-color reference images are not stored in this repository.
They are deposited in Zenodo (DOI: 10.5281/zenodo.22936478). The frozen feature matrix for the final GY-5
panel, sample metadata, split definitions, and all output predictions are included under `v5/`.

## Legacy V4

`legacy_v4/` contains the previous release: 15-feature model, RF/XGBoost/MLP stacking, internal
80/20 validation, and piecewise out-of-fold calibration. It is kept for traceability and for
reproduction of the earlier manuscript version.

## License

MIT License — see [LICENSE](LICENSE).

## Contact

Corresponding author (see manuscript). Issues and questions: please open a GitHub issue.
