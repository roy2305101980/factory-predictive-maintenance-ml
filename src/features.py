"""Leakage-free feature engineering and preprocessing for UCI AI4I 2020 Predictive Maintenance."""

from __future__ import annotations

import math
from typing import Iterable

import pandas as pd

TARGET_COLUMN = "Machine failure"

# Columns that directly reveal the target (post-failure diagnostic flags) and must be dropped.
LEAKAGE_COLUMNS: tuple[str, ...] = ("TWF", "HDF", "PWF", "OSF", "RNF")

# Row/product identifiers that must not enter model training.
ID_COLUMNS: tuple[str, ...] = ("UDI", "Product ID")

RAW_SENSOR_COLUMNS: tuple[str, ...] = (
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)

TYPE_QUALITY_MAP: dict[str, int] = {"L": 0, "M": 1, "H": 2}

MODEL_FEATURES: tuple[str, ...] = (
    "Type_Quality",
    "Air_Temp_K",
    "Process_Temp_K",
    "Rotational_Speed_rpm",
    "Torque_Nm",
    "Tool_Wear_min",
    "Temp_Diff_K",
    "Mechanical_Power_W",
    "Tool_Strain_Nm_min",
)

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "Type_Quality": "Product Quality Tier (L=0, M=1, H=2)",
    "Air_Temp_K": "Air Temperature [K]",
    "Process_Temp_K": "Process Temperature [K]",
    "Rotational_Speed_rpm": "Rotational Speed [rpm]",
    "Torque_Nm": "Torque [Nm]",
    "Tool_Wear_min": "Tool Wear [min]",
    "Temp_Diff_K": "Temp Diff (Process - Air) [K]",
    "Mechanical_Power_W": "Mechanical Power [W]",
    "Tool_Strain_Nm_min": "Tool Strain (Torque × Wear) [Nm·min]",
}


def validate_no_leakage(columns: Iterable[str]) -> None:
    """Raise ValueError if any leakage or identifier columns remain in feature columns."""
    col_set = set(columns)
    forbidden = set(LEAKAGE_COLUMNS) | set(ID_COLUMNS) | {TARGET_COLUMN}
    leaked = sorted(col_set & forbidden)
    if leaked:
        raise ValueError(
            f"Data leakage detected! Forbidden columns present in features: {leaked}"
        )


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Drop identifiers/leakage columns and compute physics-based features.

    Engineered features:
      - Type_Quality: Ordinal encoding of Type (L=0, M=1, H=2)
      - Temp_Diff_K: Process temperature [K] - Air temperature [K]
      - Mechanical_Power_W: Torque [Nm] * (Rotational speed [rpm] * 2 * pi / 60)
      - Tool_Strain_Nm_min: Torque [Nm] * Tool wear [min]
    """
    missing_raw = [col for col in RAW_SENSOR_COLUMNS if col not in df.columns]
    if missing_raw:
        raise ValueError(f"Missing required raw sensor columns: {missing_raw}")

    work = df.copy()

    # Explicitly strip target, identifiers, and post-failure diagnostic flags.
    cols_to_drop = [
        c for c in (*ID_COLUMNS, *LEAKAGE_COLUMNS, TARGET_COLUMN) if c in work.columns
    ]
    if cols_to_drop:
        work = work.drop(columns=cols_to_drop)

    unknown_types = set(work["Type"].astype(str).unique()) - set(TYPE_QUALITY_MAP)
    if unknown_types:
        raise ValueError(
            f"Unexpected Type values {sorted(unknown_types)}; expected one of {list(TYPE_QUALITY_MAP)}"
        )

    air_temp = work["Air temperature [K]"].astype(float)
    process_temp = work["Process temperature [K]"].astype(float)
    rpm = work["Rotational speed [rpm]"].astype(float)
    torque = work["Torque [Nm]"].astype(float)
    tool_wear = work["Tool wear [min]"].astype(float)

    features = pd.DataFrame(
        {
            "Type_Quality": work["Type"].astype(str).map(TYPE_QUALITY_MAP).astype(int),
            "Air_Temp_K": air_temp,
            "Process_Temp_K": process_temp,
            "Rotational_Speed_rpm": rpm,
            "Torque_Nm": torque,
            "Tool_Wear_min": tool_wear,
            "Temp_Diff_K": process_temp - air_temp,
            "Mechanical_Power_W": torque * (rpm * 2.0 * math.pi / 60.0),
            "Tool_Strain_Nm_min": torque * tool_wear,
        },
        index=df.index,
    )

    validate_no_leakage(features.columns)
    return features[list(MODEL_FEATURES)]


def build_single_reading_df(
    machine_type: str,
    air_temp_k: float,
    process_temp_k: float,
    rotational_speed_rpm: float,
    torque_nm: float,
    tool_wear_min: float,
) -> pd.DataFrame:
    """Construct a single-row DataFrame in raw sensor format and engineer features."""
    raw = pd.DataFrame(
        [
            {
                "Type": machine_type,
                "Air temperature [K]": float(air_temp_k),
                "Process temperature [K]": float(process_temp_k),
                "Rotational speed [rpm]": float(rotational_speed_rpm),
                "Torque [Nm]": float(torque_nm),
                "Tool wear [min]": float(tool_wear_min),
            }
        ]
    )
    return engineer_features(raw)
