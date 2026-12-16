"""Exploratory Data Analysis (EDA) and diagnostic visual generation for UCI AI4I 2020."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.features import (
    FEATURE_DISPLAY_NAMES,
    LEAKAGE_COLUMNS,
    MODEL_FEATURES,
    TARGET_COLUMN,
    engineer_features,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "ai4i2020.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
EDA_PLOTS_DIR = ARTIFACTS_DIR / "eda"


def compute_iqr_outliers(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """Compute IQR-based outlier statistics for numeric features."""
    rows: list[dict[str, Any]] = []
    for col in columns:
        series = df[col].astype(float)
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (series < lower) | (series > upper)
        count = int(outlier_mask.sum())
        rows.append(
            {
                "feature": col,
                "min": float(series.min()),
                "q1": q1,
                "median": float(series.median()),
                "q3": q3,
                "max": float(series.max()),
                "iqr": float(iqr),
                "lower_fence": float(lower),
                "upper_fence": float(upper),
                "outlier_count": count,
                "outlier_pct": float(count / len(series) * 100.0),
            }
        )
    return rows


def run_eda(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Run full EDA on UCI AI4I 2020 and save charts + summary JSON."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    X_eng = engineer_features(df)
    eda_df = X_eng.copy()
    eda_df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    EDA_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    numeric_raw = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    numeric_eng = [
        "Temp_Diff_K",
        "Mechanical_Power_W",
        "Tool_Strain_Nm_min",
    ]

    # 1. Class imbalance & sub-failure mode breakdown
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    axes[0].bar(
        ["Normal (0)", "Machine Failure (1)"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=["#2563eb", "#dc2626"],
    )
    axes[0].set_title("Target Imbalance: Machine Failure (3.39% Positive)")
    axes[0].set_ylabel("Cycle Count")
    for idx, val in enumerate([counts.get(0, 0), counts.get(1, 0)]):
        axes[0].text(
            idx,
            val + 150,
            f"{val:,} ({val / len(df) * 100:.2f}%)",
            ha="center",
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(counts) * 1.15)

    flag_sums = df[list(LEAKAGE_COLUMNS)].sum().sort_values(ascending=True)
    axes[1].barh(flag_sums.index, flag_sums.values, color="#ea580c")
    axes[1].set_title("Failure Mode Breakdown (Leakage Columns — Dropped Before Training)")
    axes[1].set_xlabel("Occurrences in 10,000 Cycles")
    for idx, val in enumerate(flag_sums.values):
        axes[1].text(val + 2, idx, f"{int(val)}", va="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(EDA_PLOTS_DIR / "class_imbalance_and_modes.png", dpi=150)
    plt.close(fig)

    # 2. Sensor & Engineered Physics Distributions by Failure Status
    plot_cols = [
        "Air_Temp_K",
        "Process_Temp_K",
        "Rotational_Speed_rpm",
        "Torque_Nm",
        "Tool_Wear_min",
        "Temp_Diff_K",
        "Mechanical_Power_W",
        "Tool_Strain_Nm_min",
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, col in zip(axes.ravel(), plot_cols):
        normal_vals = eda_df.loc[eda_df[TARGET_COLUMN] == 0, col]
        fail_vals = eda_df.loc[eda_df[TARGET_COLUMN] == 1, col]
        ax.hist(normal_vals, bins=30, density=True, alpha=0.55, color="#2563eb", label="Normal")
        ax.hist(fail_vals, bins=25, density=True, alpha=0.65, color="#dc2626", label="Failure")
        ax.set_title(FEATURE_DISPLAY_NAMES.get(col, col), fontsize=9.5)
        ax.legend(fontsize=7.5)
    fig.suptitle("Sensor & Physics Feature Distributions: Normal vs Failure", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(EDA_PLOTS_DIR / "feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Boxplots for Outlier Inspection
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, col in zip(axes.ravel(), plot_cols):
        sns.boxplot(
            data=eda_df,
            x=TARGET_COLUMN,
            y=col,
            hue=TARGET_COLUMN,
            palette={0: "#93c5fd", 1: "#fca5a5"},
            legend=False,
            ax=ax,
        )
        ax.set_title(col, fontsize=9.5)
        ax.set_xlabel("Failure (0=No, 1=Yes)", fontsize=8)
        ax.set_ylabel("")
    fig.suptitle("Outlier & Regime Separation Analysis (Boxplots by Failure Label)", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(EDA_PLOTS_DIR / "outlier_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Correlation Heatmap
    corr = eda_df[list(MODEL_FEATURES) + [TARGET_COLUMN]].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Matrix: Engineered Physics Features & Machine Failure")
    fig.tight_layout()
    fig.savefig(EDA_PLOTS_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    target_corr = (
        corr[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )

    type_failure_rates = (
        df.groupby("Type")[TARGET_COLUMN]
        .agg(["count", "sum", "mean"])
        .rename(columns={"count": "total_units", "sum": "failures", "mean": "failure_rate"})
        .to_dict(orient="index")
    )

    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values_total": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "failure_count": int(counts.get(1, 0)),
        "normal_count": int(counts.get(0, 0)),
        "failure_rate_pct": float(df[TARGET_COLUMN].mean() * 100.0),
        "failure_mode_counts": {k: int(v) for k, v in df[list(LEAKAGE_COLUMNS)].sum().items()},
        "type_failure_rates": {
            k: {
                "total_units": int(v["total_units"]),
                "failures": int(v["failures"]),
                "failure_rate_pct": float(v["failure_rate"] * 100.0),
            }
            for k, v in type_failure_rates.items()
        },
        "iqr_outliers": compute_iqr_outliers(eda_df, plot_cols),
        "target_correlations": {k: float(v) for k, v in target_corr.items()},
        "summary_stats": eda_df[list(MODEL_FEATURES)].describe().T[
            ["min", "25%", "50%", "75%", "max", "mean", "std"]
        ].round(3).to_dict(orient="index"),
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    eda_res = run_eda()
    print(
        f"EDA complete: {eda_res['rows']} rows, {eda_res['missing_values_total']} missing, "
        f"{eda_res['duplicate_rows']} duplicates, failure rate = {eda_res['failure_rate_pct']:.2f}%"
    )
