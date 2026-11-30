"""Feature lineage and XGBoost TreeSHAP helpers for the final ensemble.

These functions analyze fitted component models. They do not alter training
features, model parameters, checkpoints, or submission predictions.
"""

from collections import OrderedDict

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import TargetEncoder

from src.features import (
    RAW_BOOLEAN_COLUMNS,
    RAW_CATEGORICAL_COLUMNS,
    RAW_NUMERIC_COLUMNS,
)


def winner_feature_groups(columns):
    """Map each raw input to itself and all target encodings derived from it."""
    columns = list(columns)
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate model input columns")
    groups = OrderedDict()
    for raw in RAW_NUMERIC_COLUMNS + RAW_CATEGORICAL_COLUMNS + RAW_BOOLEAN_COLUMNS:
        related = [raw]
        if raw in RAW_CATEGORICAL_COLUMNS or raw == "cvv_retry_count":
            related.append(f"TE_{raw}")
        if raw in {
            "amount_usd", "hours_since_last_txn", "distance_from_home_km",
            "account_balance_usd", "merchant_risk_score", "velocity_score",
        }:
            related.extend((f"TE_{raw}_round_0", f"TE_{raw}_round_2"))
        groups[raw] = related

    flattened = [col for group in groups.values() for col in group]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(columns):
        missing = sorted(set(columns) - set(flattened))
        unexpected = sorted(set(flattened) - set(columns))
        raise ValueError(f"Feature lineage mismatch: missing={missing}, unexpected={unexpected}")
    return groups


def tree_shap_margin(model, frame):
    """Return feature and bias contributions on the log-odds scale."""
    booster = model.get_booster()
    data = xgb.DMatrix(frame, enable_categorical=True)
    contributions = booster.predict(data, pred_contribs=True)
    if contributions.shape != (len(frame), frame.shape[1] + 1):
        raise ValueError("Unexpected TreeSHAP contribution shape")
    margin = booster.predict(data, output_margin=True)
    np.testing.assert_allclose(contributions.sum(axis=1), margin, rtol=1e-5, atol=1e-5)
    return contributions[:, :-1], contributions[:, -1]


def winner_component_params():
    """Exact XGBoost configuration used by the 0.95020 ensemble."""
    return dict(
        objective="binary:logistic", tree_method="hist", device="cpu",
        enable_categorical=True, eval_metric="aucpr", n_estimators=5000,
        max_depth=2, min_child_weight=5.095819685892827,
        gamma=2.351396865390427, learning_rate=0.02821782055128799,
        subsample=0.8096183749033755,
        colsample_bytree=0.9547123006828853,
        reg_alpha=0.015693704366175877,
        reg_lambda=1.2863993772665614e-05,
        scale_pos_weight=1.247500196032429,
        max_bin=1024, n_jobs=4, verbosity=0,
    )


def winner_component_fold(train, test, seed=42, smooth=50, fold=0, n_folds=5):
    """Build the same fold and model input as the final ensemble notebook."""
    cats = list(RAW_CATEGORICAL_COLUMNS)
    bools = list(RAW_BOOLEAN_COLUMNS)
    round_cols = [
        "amount_usd", "hours_since_last_txn", "distance_from_home_km",
        "account_balance_usd", "merchant_risk_score", "velocity_score",
    ]
    base = [col for col in test.columns if col != "id"]
    if len(base) != 24 or set(base) != set(
        RAW_NUMERIC_COLUMNS + RAW_CATEGORICAL_COLUMNS + RAW_BOOLEAN_COLUMNS
    ):
        raise ValueError("Expected the winning model's 24 raw input columns")
    if fold not in range(n_folds):
        raise ValueError("Invalid fold")
    numeric = [col for col in base if col not in cats + bools]

    def prepare(df):
        z = df[base].copy()
        for col in cats:
            z[col] = z[col].astype("string").fillna("__missing__").astype("category")
        for col in bools:
            original = z[col]
            if pd.api.types.is_numeric_dtype(original) or pd.api.types.is_bool_dtype(original):
                value = pd.to_numeric(original, errors="coerce")
            else:
                value = original.astype("string").str.strip().str.lower().map({
                    "true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0,
                })
            if not (original.isna() | value.isin([0, 1])).all():
                raise ValueError(f"Unexpected boolean values in {col}")
            z[col] = value.astype("float32")
        for col in numeric:
            z[col] = pd.to_numeric(z[col], errors="coerce").astype("float32")
        return z

    def te_keys(z):
        keys = pd.DataFrame(index=z.index)
        for col in cats:
            keys[col] = z[col].astype("string").fillna("__missing__").astype("category")
        for col in round_cols:
            for decimals in (0, 2):
                keys[f"{col}_round_{decimals}"] = (
                    z[col].round(decimals).astype("string").fillna("__missing__").astype("category")
                )
        keys["cvv_retry_count"] = (
            z["cvv_retry_count"].astype("string").fillna("__missing__").astype("category")
        )
        return keys

    y = train["is_fraud"].to_numpy(dtype=np.int8)
    folds = np.empty(len(y), dtype=np.int8)
    rng = np.random.default_rng(seed)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % n_folds
    train_idx = np.flatnonzero(folds != fold)
    valid_idx = np.flatnonzero(folds == fold)
    x = prepare(train)
    keys = te_keys(x)
    a, b = x.iloc[train_idx].copy(), x.iloc[valid_idx].copy()
    for col in cats:
        b[col] = pd.Categorical(b[col].astype("string"), categories=a[col].cat.categories)
    encoder = TargetEncoder(
        target_type="binary", smooth=smooth, cv=5, shuffle=True, random_state=seed,
    )
    names = [f"TE_{col}" for col in keys.columns]
    a[names] = encoder.fit_transform(keys.iloc[train_idx], y[train_idx]).astype("float32")
    b[names] = encoder.transform(keys.iloc[valid_idx]).astype("float32")
    winner_feature_groups(a.columns)
    return train_idx, valid_idx, a, b
