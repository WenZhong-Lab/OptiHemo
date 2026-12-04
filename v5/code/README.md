# V5 code notes

The authoritative, runnable reproduction entry point is:

```bash
bash v5/reproduce_model_v5.sh
```

`reproduce_model_v5.py` loads the frozen 43-feature matrix and final model bundle and verifies the
stored independent-test predictions.

## Training scripts

The remaining scripts are the reference implementation used for the V5 analysis:

- `full_pipeline_weighted_panel.py` — full panel/model pipeline (ROI-first features are supplied
  through `--features_csv`; RFECV, seven regressors, LOBO top-3, stacking, nested CV, calibration)
- `eval_weight_combo.py` — model definitions and shared training helpers
- `screen_tube_subsets.py`, `screen_stability.py` — Stage 1 panel screening
- `run_full_A_metaalpha_wgrid.py`, `aggregate_fullA.py` — 15-panel × 25-weight grid and aggregation
- `build_supplementary_tables_v5.py` — Supplementary Tables S1–S5
- `plot_*.py` — figures in `v5/results/figures/`

These training scripts expect the internal data layout used during development. The raw images are
not included in this repository and are deposited in Zenodo (DOI:[10.5281/zenodo.24710255]).
