"""Streamlit Plant Engineer Dashboard for Factory Machine Predictive Maintenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.explain import (
    build_explainer,
    explain_single_prediction,
    format_shap_table,
    get_shap_space,
)
from src.features import (
    LEAKAGE_COLUMNS,
    RAW_SENSOR_COLUMNS,
    TARGET_COLUMN,
    build_single_reading_df,
    engineer_features,
)
from src.maintenance_advisor import (
    OVERSTRAIN_LIMITS_NM_MIN,
    evaluate_maintenance_plan,
)

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "ai4i2020.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics_summary.json"
EDA_PATH = ARTIFACTS_DIR / "eda_summary.json"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
EDA_PLOTS_DIR = ARTIFACTS_DIR / "eda"

SCENARIO_PRESETS: dict[str, dict[str, Any]] = {
    "Healthy Nominal Run": {
        "machine_type": "M",
        "air_temp": 298.5,
        "process_temp": 309.5,
        "rpm": 1550,
        "torque": 38.0,
        "tool_wear": 65,
    },
    "Heat Dissipation Hazard (HDF)": {
        "machine_type": "L",
        "air_temp": 303.2,
        "process_temp": 311.0,
        "rpm": 1320,
        "torque": 46.0,
        "tool_wear": 110,
    },
    "High Tool Wear & Overstrain (TWF/OSF)": {
        "machine_type": "L",
        "air_temp": 299.5,
        "process_temp": 309.8,
        "rpm": 1380,
        "torque": 56.0,
        "tool_wear": 225,
    },
    "Power Envelope Overload (PWF)": {
        "machine_type": "M",
        "air_temp": 300.0,
        "process_temp": 310.2,
        "rpm": 1450,
        "torque": 64.0,
        "tool_wear": 120,
    },
}

PRIORITY_COLORS: dict[str, str] = {
    "CRITICAL": "#dc2626",
    "HIGH": "#ea580c",
    "MEDIUM": "#d97706",
    "ROUTINE": "#16a34a",
}

RISK_BADGE_STYLES: dict[str, tuple[str, str]] = {
    "CRITICAL": ("#fef2f2", "#b91c1c"),
    "HIGH": ("#fff7ed", "#c2410c"),
    "MODERATE": ("#fffbeb", "#b45309"),
    "LOW": ("#f0fdf4", "#15803d"),
}


st.set_page_config(
    page_title="Factory Machine Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_artifacts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Any, pd.DataFrame]:
    """Load trained model bundle, metrics summary, EDA summary, SHAP explainer, and raw dataset."""
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        st.error(
            "Trained artifacts not found. Run `python -m src.train` first to build "
            "`artifacts/best_model.joblib` and `artifacts/metrics_summary.json`."
        )
        st.stop()

    bundle = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    eda_summary: dict[str, Any] = {}
    if EDA_PATH.exists():
        with open(EDA_PATH, "r", encoding="utf-8") as f:
            eda_summary = json.load(f)

    raw_df = pd.read_csv(DATA_PATH) if DATA_PATH.exists() else pd.DataFrame()
    background = None
    if not raw_df.empty:
        background = engineer_features(raw_df.sample(min(500, len(raw_df)), random_state=42))

    explainer = build_explainer(bundle["model"], bundle["model_name"], background_df=background)
    return bundle, metrics, eda_summary, explainer, raw_df


def apply_preset(preset: dict[str, Any], actual_label: str | None = None) -> None:
    """Update Streamlit session state with preset or sampled sensor values."""
    st.session_state["machine_type"] = preset["machine_type"]
    st.session_state["air_temp"] = float(preset["air_temp"])
    st.session_state["process_temp"] = float(preset["process_temp"])
    st.session_state["rpm"] = int(preset["rpm"])
    st.session_state["torque"] = float(preset["torque"])
    st.session_state["tool_wear"] = int(preset["tool_wear"])
    st.session_state["sampled_ground_truth"] = actual_label


def init_session_state() -> None:
    """Initialize default sidebar inputs once."""
    if "machine_type" not in st.session_state:
        apply_preset(SCENARIO_PRESETS["Healthy Nominal Run"])


def plot_local_shap_bars(shap_df: pd.DataFrame, shap_space: str) -> plt.Figure:
    """Render horizontal bar chart of local SHAP sensor contributions."""
    ordered = shap_df.sort_values("Abs Impact", ascending=True)
    colors = ["#dc2626" if val > 0 else "#2563eb" for val in ordered["SHAP Impact"]]
    unit_label = "Log-Odds" if shap_space == "log_odds" else "Failure Probability"

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    bars = ax.barh(ordered["Sensor / Engineered Driver"], ordered["SHAP Impact"], color=colors)
    ax.axvline(0.0, color="#334155", linewidth=1.0)
    ax.set_xlabel(f"SHAP Contribution to {unit_label} (+ increases risk, − reduces risk)")
    ax.set_title("Local SHAP Sensor Drivers for Current Machine State")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    max_abs = max(float(ordered["Abs Impact"].max()), 0.05)
    ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)
    for bar, val in zip(bars, ordered["SHAP Impact"]):
        offset = max_abs * 0.03 * (1 if val >= 0 else -1)
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.5,
            fontweight="bold",
        )
    fig.tight_layout()
    return fig


def render_live_diagnostics_tab(
    bundle: dict[str, Any],
    explainer: Any,
) -> None:
    """Tab 1: Live single-machine sensor diagnostics, SHAP drivers, cost & actions."""
    model = bundle["model"]
    model_name = bundle["model_name"]
    threshold = float(bundle["threshold"])
    shap_space = bundle.get("shap_space") or get_shap_space(model_name)

    machine_type = st.session_state["machine_type"]
    air_temp = st.session_state["air_temp"]
    process_temp = st.session_state["process_temp"]
    rpm = st.session_state["rpm"]
    torque = st.session_state["torque"]
    tool_wear = st.session_state["tool_wear"]

    features_df = build_single_reading_df(
        machine_type=machine_type,
        air_temp_k=air_temp,
        process_temp_k=process_temp,
        rotational_speed_rpm=rpm,
        torque_nm=torque,
        tool_wear_min=tool_wear,
    )

    prob, base_val, shap_contrib = explain_single_prediction(
        explainer, model, model_name, features_df
    )
    row_dict = {col: float(features_df[col].iloc[0]) for col in features_df.columns}

    assessment = evaluate_maintenance_plan(
        failure_prob=prob,
        threshold=threshold,
        machine_type=machine_type,
        features=row_dict,
        shap_contributions=shap_contrib,
        downtime_hours=st.session_state["downtime_hours"],
        hourly_downtime_cost=st.session_state["hourly_cost"],
        emergency_repair_cost=st.session_state["repair_cost"],
        preventive_cost=st.session_state["preventive_cost"],
    )

    bg_color, fg_color = RISK_BADGE_STYLES[assessment.risk_tier]
    gt_banner = ""
    if st.session_state.get("sampled_ground_truth"):
        gt_banner = f" | Historical Test Label: <b>{st.session_state['sampled_ground_truth']}</b>"

    st.markdown(
        f"""
        <div style="background:{bg_color}; border-left:6px solid {fg_color}; padding:14px 18px; border-radius:8px; margin-bottom:14px;">
            <span style="color:{fg_color}; font-weight:700; font-size:1.1rem;">
                RISK TIER: {assessment.risk_tier}
            </span>
            <span style="color:#1e293b; margin-left:12px;">
                Model: <b>{model_name}</b> | Alert Threshold: <b>{threshold*100:.1f}%</b>
                | Action Recommended: <b>{'YES — Schedule PM' if assessment.action_recommended else 'NO — Routine Monitoring'}</b>{gt_banner}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        label="Failure Risk %",
        value=f"{assessment.failure_probability * 100:.1f}%",
        delta=f"{(assessment.failure_probability - threshold) * 100:+.1f}% vs threshold",
        delta_color="inverse",
    )
    k2.metric(
        label="Estimated Downtime Cost at Risk",
        value=f"${assessment.expected_cost_at_risk:,.0f}",
        delta=f"Net savings if PM acted: ${assessment.net_expected_savings:+,.0f}",
        delta_color="normal" if assessment.net_expected_savings > 0 else "off",
    )
    power_w = row_dict["Mechanical_Power_W"]
    power_ok = 3500.0 <= power_w <= 9000.0
    k3.metric(
        label="Mechanical Power",
        value=f"{power_w:,.0f} W",
        delta="Nominal (3.5–9.0 kW)" if power_ok else "Outside 3.5–9.0 kW Envelope",
        delta_color="normal" if power_ok else "inverse",
    )
    temp_diff = row_dict["Temp_Diff_K"]
    strain = row_dict["Tool_Strain_Nm_min"]
    strain_limit = OVERSTRAIN_LIMITS_NM_MIN[machine_type]
    k4.metric(
        label="ΔT & Tool Strain",
        value=f"{temp_diff:.1f} K | {strain:,.0f}",
        delta=f"Strain {strain / strain_limit * 100:.0f}% of Tier-{machine_type} limit",
        delta_color="inverse" if (temp_diff < 8.6 or strain >= strain_limit * 0.85) else "normal",
    )

    st.divider()
    left_col, right_col = st.columns([1.15, 1.0])

    with left_col:
        st.subheader("SHAP Sensor Drivers")
        shap_df = format_shap_table(features_df, shap_contrib)
        fig = plot_local_shap_bars(shap_df, shap_space)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        with st.expander("View Exact SHAP Breakdown & Engineered Feature Values"):
            display_df = shap_df[
                ["Sensor / Engineered Driver", "Current Reading", "SHAP Impact", "Direction"]
            ].copy()
            display_df["Current Reading"] = display_df["Current Reading"].map(lambda v: f"{v:,.2f}")
            display_df["SHAP Impact"] = display_df["SHAP Impact"].map(lambda v: f"{v:+.4f}")
            st.dataframe(display_df, width="stretch", hide_index=True)
            space_txt = "log-odds" if shap_space == "log_odds" else "probability"
            st.caption(
                f"Base expected {space_txt}: {base_val:+.4f}. "
                f"Base + sum(SHAP values) reconstructs the model output in {space_txt} space."
            )

    with right_col:
        st.subheader("Exact Preventive Maintenance Actions")
        st.caption(
            f"Unplanned Failure Exposure: **${assessment.unplanned_failure_cost:,.0f}** "
            f"| Preventive Action Cost: **${assessment.preventive_maintenance_cost:,.0f}**"
        )
        for action in assessment.actions:
            border_color = PRIORITY_COLORS.get(action.priority, "#475569")
            st.markdown(
                f"""
                <div style="border:1px solid #e2e8f0; border-left:5px solid {border_color};
                            border-radius:8px; padding:12px 14px; margin-bottom:10px; background:#ffffff;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                        <span style="font-weight:700; color:#0f172a;">[{action.code}] {action.subsystem}</span>
                        <span style="background:{border_color}; color:white; font-size:0.75rem;
                                     font-weight:700; padding:2px 8px; border-radius:12px;">{action.priority}</span>
                    </div>
                    <div style="font-size:0.88rem; color:#334155; margin-bottom:6px;">
                        <b>Trigger:</b> {action.trigger_reason}
                    </div>
                    <div style="font-size:0.9rem; color:#0f172a;">
                        <b>Recommended Action:</b> {action.action_steps}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_batch_tab(bundle: dict[str, Any], raw_df: pd.DataFrame) -> None:
    """Tab 2: Fleet-wide screening on held-out test set or uploaded CSV."""
    st.subheader("Fleet-Wide Failure Screening & Work-Order Prioritization")
    model = bundle["model"]
    threshold = float(bundle["threshold"])
    unplanned_cost = (
        st.session_state["downtime_hours"] * st.session_state["hourly_cost"]
        + st.session_state["repair_cost"]
    )

    source_choice = st.radio(
        "Select Fleet Telemetry Source",
        ["Held-Out Test Fleet (2,000 unseen machines)", "Upload Custom Sensor CSV"],
        horizontal=True,
    )

    if source_choice.startswith("Held-Out"):
        if raw_df.empty:
            st.warning("Dataset `data/ai4i2020.csv` not found.")
            return
        fleet_raw = raw_df.iloc[bundle["test_indices"]].copy().reset_index(drop=True)
    else:
        uploaded = st.file_uploader("Upload CSV with raw AI4I sensor columns", type=["csv"])
        if uploaded is None:
            st.info(
                f"Required columns: `{', '.join(RAW_SENSOR_COLUMNS)}` "
                "(optional `UDI`, `Product ID`, `Machine failure`)."
            )
            return
        fleet_raw = pd.read_csv(uploaded)

    try:
        fleet_features = engineer_features(fleet_raw)
    except ValueError as exc:
        st.error(f"Invalid input schema: {exc}")
        return

    probs = model.predict_proba(fleet_features)[:, 1]
    fleet_out = pd.DataFrame(
        {
            "Product ID": fleet_raw["Product ID"] if "Product ID" in fleet_raw.columns else fleet_raw.index,
            "Type": fleet_raw["Type"],
            "Air Temp [K]": fleet_raw["Air temperature [K]"],
            "Process Temp [K]": fleet_raw["Process temperature [K]"],
            "RPM": fleet_raw["Rotational speed [rpm]"],
            "Torque [Nm]": fleet_raw["Torque [Nm]"],
            "Tool Wear [min]": fleet_raw["Tool wear [min]"],
            "Power [W]": fleet_features["Mechanical_Power_W"].round(0),
            "Temp Diff [K]": fleet_features["Temp_Diff_K"].round(2),
            "Tool Strain [Nm·min]": fleet_features["Tool_Strain_Nm_min"].round(0),
            "Failure Risk %": np.round(probs * 100, 2),
            "Cost at Risk ($)": np.round(probs * unplanned_cost, 0),
            "Predicted Alert": np.where(probs >= threshold, "ALERT", "OK"),
        }
    )
    if TARGET_COLUMN in fleet_raw.columns:
        fleet_out["Actual Failure"] = fleet_raw[TARGET_COLUMN].astype(int)

    flagged = fleet_out[fleet_out["Predicted Alert"] == "ALERT"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Machines Screened", f"{len(fleet_out):,}")
    c2.metric("Machines Flagged for PM", f"{len(flagged):,}")
    c3.metric("Total Fleet Cost at Risk", f"${fleet_out['Cost at Risk ($)'].sum():,.0f}")
    if "Actual Failure" in fleet_out.columns:
        actual_pos = int((fleet_out["Actual Failure"] == 1).sum())
        caught = int(((fleet_out["Actual Failure"] == 1) & (fleet_out["Predicted Alert"] == "ALERT")).sum())
        c4.metric("Failures Caught (Recall)", f"{caught}/{actual_pos} ({caught / max(actual_pos, 1) * 100:.1f}%)")
    else:
        c4.metric("Avg Failure Risk", f"{fleet_out['Failure Risk %'].mean():.2f}%")

    min_risk = st.slider("Filter Minimum Failure Risk (%)", 0.0, 100.0, 20.0, 5.0)
    filtered = (
        fleet_out[fleet_out["Failure Risk %"] >= min_risk]
        .sort_values("Failure Risk %", ascending=False)
        .reset_index(drop=True)
    )
    st.dataframe(filtered, width="stretch", height=400)
    st.download_button(
        label="Download Prioritized Maintenance Work Orders (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="maintenance_work_orders.csv",
        mime="text/csv",
    )


def render_eda_tab(eda_summary: dict[str, Any]) -> None:
    """Tab 3: Industry Problem Analysis & Exploratory Data Analysis."""
    st.subheader("Industry Relevance & Exploratory Data Analysis (UCI AI4I 2020)")

    with st.expander("Industry Problem, Stakeholders & Expected Outcomes", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                """
                - **Industry Domain:** Manufacturing (Industrial CNC & Rotating Machinery).
                - **Problem & Significance:** Unplanned machine breakdowns halt production lines, costing plants thousands of dollars per hour in lost output and emergency repairs, while overly frequent fixed-interval maintenance wastes tool life.
                - **Intended Users & Stakeholders:** Plant Reliability Engineers, Maintenance Technicians, Shift Supervisors, and Operations Managers.
                """
            )
        with col2:
            st.markdown(
                """
                - **Proposed ML Solution:** Leakage-free sensor & physics-engineered classification pipeline predicting failure probability before breakdown, paired with SHAP root-cause attribution and cost-at-risk decision support.
                - **Expected Benefits & Measurable Outcomes:** High failure recall on rare breakdown events (3.39% base rate), prioritized work orders ranked by Expected Downtime Cost at Risk, and targeted subsystem maintenance actions.
                """
            )

    if not eda_summary:
        st.info("Run `python -m src.eda` to populate EDA statistics and visualizations.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Dataset Rows", f"{eda_summary['rows']:,}")
    k2.metric("Raw Columns", f"{eda_summary['columns']}")
    k3.metric("Missing / Duplicates", f"{eda_summary['missing_values_total']} / {eda_summary['duplicate_rows']}")
    k4.metric("Failure Rate", f"{eda_summary['failure_rate_pct']:.2f}% ({eda_summary['failure_count']} cases)")

    imbalance_img = EDA_PLOTS_DIR / "class_imbalance_and_modes.png"
    dist_img = EDA_PLOTS_DIR / "feature_distributions.png"
    box_img = EDA_PLOTS_DIR / "outlier_boxplots.png"
    corr_img = EDA_PLOTS_DIR / "correlation_heatmap.png"

    c_left, c_right = st.columns(2)
    if imbalance_img.exists():
        c_left.image(str(imbalance_img), caption="Target Imbalance & Dropped Sub-Failure Flags", width="stretch")
    if corr_img.exists():
        c_right.image(str(corr_img), caption="Correlation Matrix (Engineered Features vs Failure)", width="stretch")

    if dist_img.exists():
        st.image(str(dist_img), caption="Sensor & Physics Distributions: Normal vs Failure", width="stretch")
    if box_img.exists():
        st.image(str(box_img), caption="IQR Outlier & Failure Regime Separation Boxplots", width="stretch")

    with st.expander("View IQR Outlier Analysis & Feature Summary Statistics"):
        st.dataframe(pd.DataFrame(eda_summary["iqr_outliers"]).round(2), width="stretch", hide_index=True)


def render_model_insights_tab(metrics: dict[str, Any]) -> None:
    """Tab 4: 11-Model Benchmark, 3-Model Tuning, Leakage Proof, and SHAP."""
    st.subheader("Benchmark Across 6 Algorithm Families, Hyperparameter Tuning & Leakage Proof")

    ds = metrics["dataset"]
    naive = metrics["naive_majority_baseline"]
    leak = metrics["leakage_experiment"]
    best_name = metrics["best_model_name"]
    best_test = metrics["models"][best_name]["test_metrics_tuned"]

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### 1. The Accuracy Trap (3.39% Failures)")
        st.write(
            f"Out of **{ds['rows']:,}** cycles, only **{ds['failure_count']}** (**{ds['failure_rate']*100:.2f}%**) fail. "
            f"A naive model predicting **0 always** gets **{naive['accuracy']*100:.2f}% Accuracy** yet "
            f"**{naive['recall']*100:.1f}% Recall**—missing every breakdown. Thus PR-AUC, Recall, F1, MCC, and ROC-AUC govern selection."
        )
    with c2:
        st.markdown("#### 2. Built-In Data Leakage Prevention")
        leaked_m = leak["leaked_model_test_metrics"]
        st.write(
            f"The raw CSV contains 5 post-failure diagnostic flags (`{', '.join(LEAKAGE_COLUMNS)}`). "
            f"Leaving them in yields deceptive **{leaked_m['roc_auc']*100:.2f}% ROC-AUC** and "
            f"**{leaked_m['f1']*100:.2f}% F1**, where **{leak['leaked_flag_importance_share']*100:.1f}%** "
            "of splits cheat off post-failure flags. Dropping them + fitting scalers strictly inside CV prevents leakage."
        )
    with c3:
        st.markdown("#### 3. Final Model Justification")
        st.write(
            f"**{best_name}** won 5-fold CV PR-AUC selection and achieved **{best_test['pr_auc']:.3f} PR-AUC**, "
            f"**{best_test['roc_auc']:.3f} ROC-AUC**, **{best_test['f1']:.3f} F1**, **{best_test['recall']*100:.1f}% Recall**, "
            f"and **{best_test['mcc']:.3f} MCC** on the 2,000 unseen test machines."
        )

    st.divider()
    st.subheader("Held-Out Test Set Benchmark (All Models Across 6 Algorithm Families)")
    comp_rows = [
        {
            "Model": "Naive Majority Baseline (Always 0)",
            "Algorithm Family": "Dummy Baseline",
            "Threshold": 0.500,
            "PR-AUC": naive["pr_auc"],
            "ROC-AUC": naive["roc_auc"],
            "F1": naive["f1"],
            "Recall": naive["recall"],
            "Precision": naive["precision"],
            "MCC": naive["mcc"],
            "Accuracy": naive["accuracy"],
        },
        {
            "Model": "Leaked XGBoost (CHEATING - with 5 flags)",
            "Algorithm Family": "Leakage Demonstration",
            "Threshold": 0.500,
            "PR-AUC": leak["leaked_model_test_metrics"]["pr_auc"],
            "ROC-AUC": leak["leaked_model_test_metrics"]["roc_auc"],
            "F1": leak["leaked_model_test_metrics"]["f1"],
            "Recall": leak["leaked_model_test_metrics"]["recall"],
            "Precision": leak["leaked_model_test_metrics"]["precision"],
            "MCC": leak["leaked_model_test_metrics"]["mcc"],
            "Accuracy": leak["leaked_model_test_metrics"]["accuracy"],
        },
    ]
    for m_name, info in metrics["models"].items():
        tm = info["test_metrics_tuned"]
        label = f"{m_name} {'★ (Winner)' if m_name == best_name else ''}"
        comp_rows.append(
            {
                "Model": label,
                "Algorithm Family": info["family"],
                "Threshold": tm["threshold"],
                "PR-AUC": tm["pr_auc"],
                "ROC-AUC": tm["roc_auc"],
                "F1": tm["f1"],
                "Recall": tm["recall"],
                "Precision": tm["precision"],
                "MCC": tm["mcc"],
                "Accuracy": tm["accuracy"],
            }
        )

    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(
        comp_df.style.format(
            {
                "Threshold": "{:.3f}",
                "PR-AUC": "{:.3f}",
                "ROC-AUC": "{:.3f}",
                "F1": "{:.3f}",
                "Recall": "{:.3f}",
                "Precision": "{:.3f}",
                "MCC": "{:.3f}",
                "Accuracy": "{:.3f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    if "tuning_comparison" in metrics:
        st.divider()
        st.subheader("Hyperparameter Tuning: Before vs After Optimization (3 Selected Models)")
        tune_rows = []
        for m_name, t_info in metrics["tuning_comparison"].items():
            b = t_info["before_test_metrics"]
            a = t_info["after_test_metrics"]
            tune_rows.append(
                {
                    "Model": m_name,
                    "CV PR-AUC (Before -> After)": f"{t_info['before_cv_pr_auc']:.3f} → {t_info['after_cv_pr_auc']:.3f}",
                    "Test PR-AUC (Before -> After)": f"{b['pr_auc']:.3f} → {a['pr_auc']:.3f}",
                    "Test ROC-AUC (Before -> After)": f"{b['roc_auc']:.3f} → {a['roc_auc']:.3f}",
                    "Test F1 (Before -> After)": f"{b['f1']:.3f} → {a['f1']:.3f}",
                    "Test Recall (Before -> After)": f"{b['recall']:.3f} → {a['recall']:.3f}",
                    "Best Hyperparameters": json.dumps(t_info["best_params"]),
                }
            )
        st.dataframe(pd.DataFrame(tune_rows), width="stretch", hide_index=True)

    st.divider()
    col_a, col_b = st.columns(2)
    for path, target_col, cap in [
        (PLOTS_DIR / "model_comparison.png", col_a, "All-Model Benchmark Across 6 Algorithm Families"),
        (PLOTS_DIR / "tuning_comparison.png", col_b, "Before vs After Hyperparameter Tuning (3 Models)"),
        (PLOTS_DIR / "roc_pr_curves.png", col_a, "ROC & Precision-Recall Curves (Top 5 Models)"),
        (PLOTS_DIR / "shap_global_importance.png", col_b, f"Global SHAP Feature Importance ({best_name})"),
    ]:
        if path.exists():
            target_col.image(str(path), caption=cap, width="stretch")

    cm_plot = PLOTS_DIR / "confusion_matrix.png"
    if cm_plot.exists():
        st.image(str(cm_plot), caption=f"Confusion Matrix — {best_name}", width=520)


def main() -> None:
    init_session_state()
    bundle, metrics, eda_summary, explainer, raw_df = load_artifacts()

    st.title("⚙️ Factory Machine Predictive Maintenance System")
    st.caption(
        "UCI AI4I 2020 Dataset (10,000 cycles, 3.39% failures) • Leakage-Free Physics Features • "
        "11+ Models Across 6 Families • SHAP Explainability • Downtime Cost-at-Risk Advisory"
    )

    with st.sidebar:
        st.header("🎛️ Machine Telemetry Controls")
        preset_choice = st.selectbox(
            "Load Engineering Scenario",
            list(SCENARIO_PRESETS.keys()),
        )
        if st.button("Apply Scenario Preset", width="stretch"):
            apply_preset(SCENARIO_PRESETS[preset_choice])
            st.rerun()

        if not raw_df.empty:
            test_df = raw_df.iloc[bundle["test_indices"]]
            b1, b2 = st.columns(2)
            if b1.button("Sample Test Failure", width="stretch"):
                row = test_df[test_df[TARGET_COLUMN] == 1].sample(1).iloc[0]
                apply_preset(
                    {
                        "machine_type": row["Type"],
                        "air_temp": row["Air temperature [K]"],
                        "process_temp": row["Process temperature [K]"],
                        "rpm": row["Rotational speed [rpm]"],
                        "torque": row["Torque [Nm]"],
                        "tool_wear": row["Tool wear [min]"],
                    },
                    actual_label=f"FAILURE (Product {row['Product ID']})",
                )
                st.rerun()
            if b2.button("Sample Test Normal", width="stretch"):
                row = test_df[test_df[TARGET_COLUMN] == 0].sample(1).iloc[0]
                apply_preset(
                    {
                        "machine_type": row["Type"],
                        "air_temp": row["Air temperature [K]"],
                        "process_temp": row["Process temperature [K]"],
                        "rpm": row["Rotational speed [rpm]"],
                        "torque": row["Torque [Nm]"],
                        "tool_wear": row["Tool wear [min]"],
                    },
                    actual_label=f"NORMAL (Product {row['Product ID']})",
                )
                st.rerun()

        st.divider()
        st.selectbox("Product Quality Tier (Type)", ["L", "M", "H"], key="machine_type")
        st.slider("Air Temperature [K]", 295.0, 305.0, step=0.1, key="air_temp")
        st.slider("Process Temperature [K]", 305.0, 314.5, step=0.1, key="process_temp")
        st.slider("Rotational Speed [rpm]", 1150, 2900, step=10, key="rpm")
        st.slider("Torque [Nm]", 3.0, 78.0, step=0.5, key="torque")
        st.slider("Tool Wear [min]", 0, 255, step=1, key="tool_wear")

        st.divider()
        with st.expander("💰 Plant Downtime Cost Parameters", expanded=False):
            st.number_input("Unplanned Downtime (hrs)", min_value=0.5, max_value=48.0, value=4.0, step=0.5, key="downtime_hours")
            st.number_input("Production Loss ($/hr)", min_value=100.0, max_value=25000.0, value=2500.0, step=250.0, key="hourly_cost")
            st.number_input("Emergency Repair Parts ($)", min_value=0.0, max_value=50000.0, value=1500.0, step=250.0, key="repair_cost")
            st.number_input("Planned PM Cost ($)", min_value=50.0, max_value=10000.0, value=450.0, step=50.0, key="preventive_cost")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔧 Live Sensor Diagnostics",
            "🏭 Fleet Batch Screening",
            "🔍 Dataset & EDA Explorer",
            "📊 Model Benchmark, Tuning & Leakage",
        ]
    )

    with tab1:
        render_live_diagnostics_tab(bundle, explainer)
    with tab2:
        render_batch_tab(bundle, raw_df)
    with tab3:
        render_eda_tab(eda_summary)
    with tab4:
        render_model_insights_tab(metrics)


if __name__ == "__main__":
    main()
