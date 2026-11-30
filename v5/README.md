# OptiHemo V5 release

This directory contains the current V5 code, frozen metadata, final model, and official outputs.

Start from the repository root with:

```bash
pip install -r requirements.txt
bash v5/reproduce_model_v5.sh
```

Key files:

- `results/final_model/final_model_bundle.pkl` — deployed final model
- `results/final_model/run_meta.json` — feature list, top3 base learners, meta α, calibration
- `results/final_model/nested_pred.csv` — nested CV predictions (n = 182)
- `results/final_model/test_pred.csv` — independent test predictions (n = 344)
- `metadata/features_float_k1_r02.csv` — frozen 43-feature matrix for the GY-5 panel
- `results/supplementary/SupplementaryMaterial_Table__V5.xlsx` — Tables S1–S5
- `results/panel_selection/reference_panel_selection.xlsx` — 15-panel selection table
- `results/figures/` — Fig. 5, Fig. 6, Fig. 7, Fig. S1, and the GY-5 calibration figure

The raw images are not included here; they will be deposited in Zenodo.
