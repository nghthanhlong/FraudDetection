"""Optional explanations for the selected fraud model.

These helpers never change the model configuration or submission predictions.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.features import (
    AI_BOOLEAN_COLUMNS,
    CORE_BOOLEAN_COLUMNS,
    FEATURE_GROUPS,
    RAW_CATEGORICAL_COLUMNS,
    RAW_NUMERIC_COLUMNS,
)


def active_feature_groups(feature_columns: Iterable[str]) -> dict[str, list[str]]:
    """Return nonempty, nonoverlapping source groups in the selected feature set."""
    selected = set(feature_columns)
    candidates = {
        "raw_numeric": RAW_NUMERIC_COLUMNS,
        "raw_categorical": RAW_CATEGORICAL_COLUMNS,
        "core_boolean": CORE_BOOLEAN_COLUMNS,
        "ai_boolean": AI_BOOLEAN_COLUMNS,
        **FEATURE_GROUPS,
    }
    groups = {name: [col for col in cols if col in selected]
              for name, cols in candidates.items()}
    groups = {name: cols for name, cols in groups.items() if cols}
    seen: set[str] = set()
    for name, cols in groups.items():
        overlap = seen.intersection(cols)
        if overlap:
            raise ValueError(f"Feature groups overlap in {name}: {sorted(overlap)}")
        seen.update(cols)
    missing = selected - seen
    if missing:
        raise ValueError(f"Selected features have no ablation group: {sorted(missing)}")
    return groups


def select_prediction(
    selected_model: str, lightgbm_weight: float, predictions: Mapping[str, np.ndarray]
) -> np.ndarray:
    """Apply the same model choice and blend weight as notebook 08."""
    if selected_model == "Weighted Blending":
        return (lightgbm_weight * predictions["LightGBM"]
                + (1 - lightgbm_weight) * predictions["XGBoost"])
    if selected_model not in ("LightGBM", "XGBoost"):
        raise ValueError(f"Unknown selected model: {selected_model}")
    return predictions[selected_model]


def binary_tree_shap(model, sample: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Return positive-class raw-margin SHAP values and their expected value."""
    import shap

    explainer = shap.TreeExplainer(model, model_output="raw")
    values = explainer.shap_values(sample)
    expected = explainer.expected_value
    if isinstance(values, list):
        values = values[1] if len(values) == 2 else values[0]
    values = np.asarray(values)
    if values.ndim == 3 and values.shape[-1] == 2:
        values = values[:, :, 1]
    if values.shape != sample.shape:
        raise ValueError(f"Unexpected SHAP shape {values.shape}; expected {sample.shape}")
    if isinstance(expected, (list, tuple, np.ndarray)):
        expected = np.asarray(expected).reshape(-1)[-1]
    return values, float(expected)


def shap_importance(
    values: np.ndarray, feature_columns: Iterable[str], groups: Mapping[str, list[str]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank columns and source groups by mean absolute raw-margin SHAP."""
    columns = list(feature_columns)
    if values.ndim != 2 or values.shape[1] != len(columns):
        raise ValueError("SHAP values and feature columns do not align")
    column_table = pd.DataFrame({
        "feature": columns,
        "mean_abs_shap_raw_margin": np.abs(values).mean(axis=0),
    }).sort_values("mean_abs_shap_raw_margin", ascending=False)
    positions = {col: i for i, col in enumerate(columns)}
    group_table = pd.DataFrame([
        {
            "group": name,
            "features": ", ".join(cols),
            "n_features": len(cols),
            "mean_abs_group_shap_raw_margin": np.abs(
                values[:, [positions[col] for col in cols]].sum(axis=1)
            ).mean(),
        }
        for name, cols in groups.items()
    ]).sort_values("mean_abs_group_shap_raw_margin", ascending=False)
    return column_table.reset_index(drop=True), group_table.reset_index(drop=True)


def _oof_scores(y: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, predictions)),
        "average_precision": float(average_precision_score(y, predictions)),
    }


def iter_group_ablation(
    frame: pd.DataFrame,
    y: np.ndarray,
    folds: Iterable[tuple[np.ndarray, np.ndarray]],
    groups: Mapping[str, list[str]],
    predict_fold: Callable[[pd.DataFrame, np.ndarray, np.ndarray], np.ndarray],
):
    """Yield baseline then drop-one-group OOF scores on identical folds.

    ``predict_fold`` must fit fresh models on train indices and predict valid indices.
    This generator lets callers checkpoint every completed group.
    """
    y = np.asarray(y)
    fold_list = [(np.asarray(tr), np.asarray(va)) for tr, va in folds]
    if not fold_list:
        raise ValueError("At least one CV fold is required")

    def evaluate(columns: list[str]) -> dict[str, float]:
        predictions = np.full(len(y), np.nan)
        subset = frame[columns]
        for train_idx, valid_idx in fold_list:
            fold_prediction = np.asarray(
                predict_fold(subset, train_idx, valid_idx), dtype=float
            )
            if fold_prediction.shape != (len(valid_idx),):
                raise ValueError("Fold prediction length does not match validation fold")
            predictions[valid_idx] = fold_prediction
        if not np.isfinite(predictions).all():
            raise ValueError("Incomplete or nonfinite OOF predictions")
        return _oof_scores(y, predictions)

    full_columns = list(frame.columns)
    baseline = evaluate(full_columns)
    yield {"removed_group": "baseline", "removed_features": "", "n_features": len(full_columns),
           **baseline, "delta_roc_auc": 0.0, "delta_average_precision": 0.0}
    for name, columns in groups.items():
        kept = [col for col in full_columns if col not in columns]
        if not kept:
            raise ValueError(f"Removing {name} leaves no features")
        score = evaluate(kept)
        yield {"removed_group": name, "removed_features": ", ".join(columns),
               "n_features": len(kept), **score,
               "delta_roc_auc": score["roc_auc"] - baseline["roc_auc"],
               "delta_average_precision": score["average_precision"] - baseline["average_precision"]}
