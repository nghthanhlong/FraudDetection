# Kaggle run, 2026-12-11

These files came from Kaggle notebook outputs for runs 05–09. The executed notebooks with cell outputs are in [`../../executed`](../../executed).

- Final configuration: `v4`, `raw_core`, `LightGBM`, random state `31415`.
- `artifacts/final_model_config.json` is the earlier reference configuration required by notebook 05; `artifacts/final_model_config_v4.json` is the final configuration from notebook 06.
- The scores in `artifacts/05_feature_selection_v4.json` were corrected from the archived `05_oof_v4.npz` predictions to match its optimized blend weight `0.43`. The downloaded Kaggle snapshot remains unchanged under `data/kaggle_runs/2026-12-11/`.
- `artifacts/explainability/` contains SHAP feature, group, and row CSVs, a top-features plot, and the group ablation CSV from notebook 09.
- `submissions/` contains the notebook 08 submission CSV.
- Full downloaded artifacts, including NPZ arrays, the fitted Joblib model, and Optuna SQLite databases, are retained locally under `data/kaggle_runs/2026-12-11/`. That directory is ignored by Git.

The source notebooks remain in `notebooks/`. Notebook 09's source keeps group ablation off by default; the executed copy records the Kaggle run with group ablation on.
