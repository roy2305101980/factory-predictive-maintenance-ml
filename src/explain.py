"""SHAP explainability helpers for single-machine and batch sensor diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from src.features import FEATURE_DISPLAY_NAMES

LOG_ODDS_MODELS = {"XGBoost", "Logistic Regression", "SGD Logistic", "HistGradientBoosting"}


def get_shap_space(model_name: str) -> str:
    """Return whether SHAP values are in log-odds or probability space."""
    if model_name in LOG_ODDS_MODELS or "XGBoost" in model_name:
        return "log_odds"
    return "probability"


def build_explainer(model: Any, model_name: str, background_df: pd.DataFrame | None = None) -> Any:
    """Create the appropriate SHAP explainer for tree, linear, or neural/kernel models."""
    if model_name in {"Logistic Regression", "SGD Logistic"}:
        scaler = model.named_steps["scaler"]
        clf = model.named_steps["clf"]
        if background_df is None:
            raise ValueError("background_df is required for LinearExplainer.")
        return shap.LinearExplainer(clf, scaler.transform(background_df))

    if (
        model_name in {"XGBoost", "Random Forest", "Extra Trees", "Decision Tree", "HistGradientBoosting"}
        or "XGBoost" in model_name
        or "Random Forest" in model_name
    ):
        return shap.TreeExplainer(model)

    if background_df is None:
        raise ValueError("background_df is required for KernelExplainer.")
    bg_sample = shap.sample(background_df, min(100, len(background_df)), random_state=42)
    return shap.KernelExplainer(
        lambda arr: model.predict_proba(pd.DataFrame(arr, columns=background_df.columns))[:, 1],
        bg_sample,
    )


def explain_single_prediction(
    explainer: Any,
    model: Any,
    model_name: str,
    features_row: pd.DataFrame,
) -> tuple[float, float, dict[str, float]]:
    """Return (probability, base_value, {feature_name: shap_value}) for one reading."""
    prob = float(model.predict_proba(features_row)[:, 1][0])

    if model_name in {"Logistic Regression", "SGD Logistic"}:
        scaler = model.named_steps["scaler"]
        transformed = scaler.transform(features_row)
        exp = explainer(transformed)
        values = np.asarray(exp.values)
        base_values = np.asarray(exp.base_values)
        row_vals = values[0]
        base_val = float(base_values[0]) if base_values.ndim >= 1 else float(base_values)
    elif isinstance(explainer, shap.KernelExplainer):
        row_vals = np.asarray(explainer.shap_values(features_row, nsamples=100))[0]
        base_val = float(explainer.expected_value)
    else:
        exp = explainer(features_row)
        values = np.asarray(exp.values)
        base_values = np.asarray(exp.base_values)
        if values.ndim == 3:
            row_vals = values[0, :, 1]
            base_val = float(base_values[0, 1]) if base_values.ndim == 2 else float(base_values[1])
        else:
            row_vals = values[0]
            base_val = float(base_values[0]) if base_values.ndim >= 1 else float(base_values)

    contrib = {
        col: float(val) for col, val in zip(features_row.columns, row_vals)
    }
    return prob, base_val, contrib


def format_shap_table(
    features_row: pd.DataFrame,
    contributions: dict[str, float],
) -> pd.DataFrame:
    """Create a sorted DataFrame of sensor values and SHAP risk contributions."""
    rows = []
    for col in features_row.columns:
        shap_val = float(contributions[col])
        rows.append(
            {
                "Feature Key": col,
                "Sensor / Engineered Driver": FEATURE_DISPLAY_NAMES.get(col, col),
                "Current Reading": float(features_row[col].iloc[0]),
                "SHAP Impact": shap_val,
                "Abs Impact": abs(shap_val),
                "Direction": "Increases Risk" if shap_val > 0 else "Reduces Risk",
            }
        )
    return pd.DataFrame(rows).sort_values("Abs Impact", ascending=False).reset_index(drop=True)
