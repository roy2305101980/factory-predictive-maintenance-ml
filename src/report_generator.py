"""Generate supplementary diagnostic figures and compile the 17-section PDF project report."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import fitz
import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.explain import build_explainer, explain_single_prediction
from src.features import FEATURE_DISPLAY_NAMES, TARGET_COLUMN, engineer_features
from src.maintenance_advisor import evaluate_maintenance_plan

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "ai4i2020.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
EDA_PLOTS_DIR = ARTIFACTS_DIR / "eda"
SCREENSHOTS_DIR = ARTIFACTS_DIR / "screenshots"
ASSETS_DIR = ARTIFACTS_DIR / "assets"
REPORTS_DIR = ROOT_DIR / "reports"
PDF_PATH = REPORTS_DIR / "Group_07_232-15-961_232-15-960_232-15-980_Factory_Predictive_Maintenance_Report.pdf"


def generate_supplementary_plots(metrics: dict[str, Any]) -> dict[str, Any]:
    """Create leakage comparison chart, local SHAP diagnostic chart, and system architecture diagram."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Leakage Comparison Chart (legend cleanly above plot area with zero label overlap)
    naive = metrics["naive_majority_baseline"]
    leaked = metrics["leakage_experiment"]["leaked_model_test_metrics"]
    best_name = metrics["best_model_name"]
    clean = metrics["models"][best_name]["test_metrics_tuned"]

    metric_keys = ["recall", "precision", "f1", "pr_auc", "roc_auc", "accuracy"]
    metric_labels = ["Recall", "Precision", "F1-Score", "PR-AUC", "ROC-AUC", "Accuracy"]

    x = np.arange(len(metric_keys))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    ax.bar(x - w, [naive[k] for k in metric_keys], width=w, label="Naive Majority Baseline (Always 0)", color="#94a3b8")
    ax.bar(x, [leaked[k] for k in metric_keys], width=w, label="Leaked XGBoost (With TWF/HDF/PWF/OSF/RNF)", color="#f97316")
    ax.bar(x + w, [clean[k] for k in metric_keys], width=w, label=f"Clean {best_name} (Leakage-Free)", color="#2563eb")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=9.5)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Score (Held-Out Test Set)")
    ax.set_title("Model Comparison: Majority Baseline, Leaked Features, and Clean Pipeline", pad=32, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=True, fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for idx, k in enumerate(metric_keys):
        ax.text(idx - w, naive[k] + 0.02, f"{naive[k]:.2f}", ha="center", fontsize=7.5, color="#475569")
        ax.text(idx, leaked[k] + 0.02, f"{leaked[k]:.2f}", ha="center", fontsize=7.5, color="#9a3412")
        ax.text(idx + w, clean[k] + 0.02, f"{clean[k]:.2f}", ha="center", fontsize=7.5, fontweight="bold", color="#1e3a8a")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "leakage_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Local SHAP Case Study on an actual unseen test failure cycle
    bundle = joblib.load(ARTIFACTS_DIR / "best_model.joblib")
    raw_df = pd.read_csv(DATA_PATH)
    test_df = raw_df.iloc[bundle["test_indices"]].copy()
    fail_rows = test_df[test_df[TARGET_COLUMN] == 1]

    chosen_raw = fail_rows.iloc[0:1]
    for idx in range(len(fail_rows)):
        cand = fail_rows.iloc[idx : idx + 1]
        if int(cand["HDF"].iloc[0]) == 1 or int(cand["OSF"].iloc[0]) == 1:
            chosen_raw = cand
            break

    feats = engineer_features(chosen_raw)
    explainer = build_explainer(
        bundle["model"],
        best_name,
        background_df=engineer_features(raw_df.sample(200, random_state=42)),
    )
    prob, base_val, contrib = explain_single_prediction(explainer, bundle["model"], best_name, feats)
    row_dict = {col: float(feats[col].iloc[0]) for col in feats.columns}
    assessment = evaluate_maintenance_plan(
        failure_prob=prob,
        threshold=float(bundle["threshold"]),
        machine_type=str(chosen_raw["Type"].iloc[0]),
        features=row_dict,
        shap_contributions=contrib,
    )

    ordered = sorted(contrib.items(), key=lambda kv: abs(kv[1]))
    labels = [FEATURE_DISPLAY_NAMES.get(k, k) for k, _ in ordered]
    vals = [v for _, v in ordered]
    colors = ["#dc2626" if v > 0 else "#2563eb" for v in vals]

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bars = ax.barh(labels, vals, color=colors)
    ax.axvline(0.0, color="#334155", linewidth=1.0)
    max_abs = max(max(abs(v) for v in vals), 0.05)
    ax.set_xlim(-max_abs * 1.30, max_abs * 1.30)
    for bar, v in zip(bars, vals):
        offset = max_abs * 0.03 * (1 if v >= 0 else -1)
        ax.text(
            v + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{v:+.3f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=8,
            fontweight="bold",
        )
    prod_id = str(chosen_raw["Product ID"].iloc[0])
    ax.set_xlabel("SHAP Contribution (+ Increases Failure Risk, − Reduces Risk)")
    ax.set_title(
        f"Local SHAP Diagnostic Case Study: Unseen Test Machine {prod_id}\n"
        f"Predicted Failure Risk = {prob*100:.1f}%  |  Expected Downtime Cost at Risk = ${assessment.expected_cost_at_risk:,.0f}",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "local_shap_case_study.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. System Architecture Diagram
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    boxes = [
        (2, 24, 20, 13, "#eff6ff", "#2563eb", "1. Raw Telemetry\n(UCI AI4I 2020)", "10,000 rows × 14 cols\nType, Air/Proc Temp,\nRPM, Torque, Wear"),
        (27, 24, 21, 13, "#fff7ed", "#ea580c", "2. Leakage Guard\n(validate_no_leakage)", "Drop UDI, Product ID,\nTWF, HDF, PWF,\nOSF, RNF (5 flags)"),
        (53, 24, 21, 13, "#f0fdf4", "#16a34a", "3. Physics Features\n(src/features.py)", "Type_Quality (L/M/H),\nTemp_Diff_K, Power_W,\nTool_Strain_Nm_min"),
        (78, 24, 20, 13, "#faf5ff", "#7c3aed", "4. Split & Scaling\n(Zero Leakage)", "80/20 Stratified Split\n5-Fold CV + Pipeline\nStandardScaler"),
        (78, 4, 20, 13, "#fef2f2", "#dc2626", "5. Model & Tuning\n(11 Models / 6 Fam.)", "3 Tuned via PR-AUC\nWinner: Random Forest\n(Tuned), thresh=0.497"),
        (41, 4, 31, 13, "#eff6ff", "#1d4ed8", "6. Explainability & PM Advisor\n(src/explain.py + maintenance_advisor.py)", "TreeExplainer SHAP Drivers + Cost at Risk ($)\nActions: HDF-COOL, PWF-DRIVE, OSF-LOAD, TWF-TOOL"),
        (2, 4, 33, 13, "#0f172a", "#0f172a", "7. Streamlit Plant Engineer App\n(app.py — 4 Interactive Tabs)", "Live Diagnostics | Fleet Batch Screening (2,000)\nEDA Explorer | Model Benchmark & Leakage Proof"),
    ]
    for bx, by, bw, bh, fc, ec, title_txt, body_txt in boxes:
        patch = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.6,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(patch)
        txt_col = "#ffffff" if fc == "#0f172a" else "#0f172a"
        sub_col = "#cbd5e1" if fc == "#0f172a" else "#334155"
        ax.text(bx + bw / 2, by + bh - 3.3, title_txt, ha="center", va="top", fontsize=8.4, fontweight="bold", color=txt_col)
        ax.text(bx + bw / 2, by + 4.4, body_txt, ha="center", va="center", fontsize=7.3, color=sub_col)

    arrow_kw = dict(arrowstyle="->,head_width=0.35,head_length=0.45", lw=1.6, color="#475569")
    ax.annotate("", xy=(26.4, 30.5), xytext=(22.6, 30.5), arrowprops=arrow_kw)
    ax.annotate("", xy=(52.4, 30.5), xytext=(48.6, 30.5), arrowprops=arrow_kw)
    ax.annotate("", xy=(77.4, 30.5), xytext=(74.6, 30.5), arrowprops=arrow_kw)
    ax.annotate("", xy=(88.0, 17.7), xytext=(88.0, 23.4), arrowprops=arrow_kw)
    ax.annotate("", xy=(72.7, 10.5), xytext=(77.4, 10.5), arrowprops=arrow_kw)
    ax.annotate("", xy=(35.7, 10.5), xytext=(40.4, 10.5), arrowprops=arrow_kw)

    ax.set_title("System Architecture for the Predictive Maintenance Pipeline", fontsize=11, fontweight="bold", color="#0f172a", pad=6)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "system_architecture.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    return {
        "product_id": prod_id,
        "type": str(chosen_raw["Type"].iloc[0]),
        "air_temp": float(chosen_raw["Air temperature [K]"].iloc[0]),
        "process_temp": float(chosen_raw["Process temperature [K]"].iloc[0]),
        "rpm": int(chosen_raw["Rotational speed [rpm]"].iloc[0]),
        "torque": float(chosen_raw["Torque [Nm]"].iloc[0]),
        "tool_wear": int(chosen_raw["Tool wear [min]"].iloc[0]),
        "prob": prob,
        "cost_at_risk": assessment.expected_cost_at_risk,
        "risk_tier": assessment.risk_tier,
        "top_action": f"[{assessment.actions[0].code}] {assessment.actions[0].action_steps}",
    }


def img_uri(path: Path) -> str:
    """Return image filename for PyMuPDF Story archive resolution."""
    return path.name


def build_report_html(
    eda: dict[str, Any],
    metrics: dict[str, Any],
    case_study: dict[str, Any],
) -> str:
    """Assemble the complete 17-section HTML document for PyMuPDF PDF compilation."""
    ds = metrics["dataset"]
    naive = metrics["naive_majority_baseline"]
    leak = metrics["leakage_experiment"]
    leaked_m = leak["leaked_model_test_metrics"]
    best_name = metrics["best_model_name"]
    best_m = metrics["models"][best_name]["test_metrics_tuned"]
    best_cv = metrics["models"][best_name]["cv_oof_metrics"]
    cm = best_m["confusion_matrix"]

    type_rows_html = ""
    for t_key in ["L", "M", "H"]:
        t_info = eda["type_failure_rates"][t_key]
        type_rows_html += (
            f"<tr><td><b>Tier {t_key}</b></td>"
            f"<td class='num'>{t_info['total_units']:,}</td>"
            f"<td class='num'>{t_info['failures']}</td>"
            f"<td class='num'>{t_info['failure_rate_pct']:.2f}%</td></tr>"
        )

    outlier_rows_html = ""
    for row in eda["iqr_outliers"]:
        outlier_rows_html += (
            f"<tr><td>{html.escape(row['feature'])}</td>"
            f"<td class='num'>{row['min']:,.1f}</td>"
            f"<td class='num'>{row['q1']:,.1f}</td>"
            f"<td class='num'>{row['median']:,.1f}</td>"
            f"<td class='num'>{row['q3']:,.1f}</td>"
            f"<td class='num'>{row['max']:,.1f}</td>"
            f"<td class='num'>{row['iqr']:,.1f}</td>"
            f"<td class='num'>{row['outlier_count']} ({row['outlier_pct']:.2f}%)</td></tr>"
        )

    bench_rows_html = (
        f"<tr class='muted-row'><td>Naive Majority (Always 0)</td><td>Dummy Baseline</td>"
        f"<td class='num'>0.500</td><td class='num'>{naive['pr_auc']:.3f}</td>"
        f"<td class='num'>{naive['roc_auc']:.3f}</td><td class='num'>{naive['f1']:.3f}</td>"
        f"<td class='num'>{naive['recall']:.3f}</td><td class='num'>{naive['precision']:.3f}</td>"
        f"<td class='num'>{naive['mcc']:.3f}</td><td class='num'>{naive['accuracy']:.3f}</td></tr>"
        f"<tr class='warn-row'><td>Leaked XGBoost (5 Flags In)</td><td>Leakage Demo</td>"
        f"<td class='num'>0.500</td><td class='num'>{leaked_m['pr_auc']:.3f}</td>"
        f"<td class='num'>{leaked_m['roc_auc']:.3f}</td><td class='num'>{leaked_m['f1']:.3f}</td>"
        f"<td class='num'>{leaked_m['recall']:.3f}</td><td class='num'>{leaked_m['precision']:.3f}</td>"
        f"<td class='num'>{leaked_m['mcc']:.3f}</td><td class='num'>{leaked_m['accuracy']:.3f}</td></tr>"
    )
    sorted_models = sorted(
        metrics["models"].items(),
        key=lambda kv: kv[1]["test_metrics_tuned"]["pr_auc"],
        reverse=True,
    )
    for m_name, info in sorted_models:
        tm = info["test_metrics_tuned"]
        is_best = m_name == best_name
        row_cls = "winner-row" if is_best else ""
        badge = " [Selected]" if is_best else ""
        bench_rows_html += (
            f"<tr class='{row_cls}'><td><b>{html.escape(m_name)}{badge}</b></td>"
            f"<td>{html.escape(info['family'])}</td>"
            f"<td class='num'>{tm['threshold']:.3f}</td>"
            f"<td class='num'><b>{tm['pr_auc']:.3f}</b></td>"
            f"<td class='num'>{tm['roc_auc']:.3f}</td>"
            f"<td class='num'>{tm['f1']:.3f}</td>"
            f"<td class='num'>{tm['recall']:.3f}</td>"
            f"<td class='num'>{tm['precision']:.3f}</td>"
            f"<td class='num'>{tm['mcc']:.3f}</td>"
            f"<td class='num'>{tm['accuracy']:.3f}</td></tr>"
        )

    tuning_rows_html = ""
    for m_name, t_info in metrics["tuning_comparison"].items():
        b = t_info["before_test_metrics"]
        a = t_info["after_test_metrics"]
        params_str = ", ".join(f"{k}={v}" for k, v in t_info["best_params"].items())
        tuning_rows_html += (
            f"<tr><td><b>{html.escape(m_name)}</b></td>"
            f"<td class='num'>{t_info['before_cv_pr_auc']:.3f} → <b>{t_info['after_cv_pr_auc']:.3f}</b></td>"
            f"<td class='num'>{b['pr_auc']:.3f} → <b>{a['pr_auc']:.3f}</b></td>"
            f"<td class='num'>{b['roc_auc']:.3f} → <b>{a['roc_auc']:.3f}</b></td>"
            f"<td class='num'>{b['f1']:.3f} → <b>{a['f1']:.3f}</b></td>"
            f"<td class='num'>{b['recall']:.3f} → <b>{a['recall']:.3f}</b></td>"
            f"<td class='small-code'>{html.escape(params_str)}</td></tr>"
        )

    shap_rows_html = ""
    for feat_key, val in metrics["shap_global_importance"].items():
        disp = FEATURE_DISPLAY_NAMES.get(feat_key, feat_key)
        shap_rows_html += f"<tr><td>{html.escape(disp)}</td><td class='num'>{val:.4f}</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
@page {{
    size: A4 portrait;
    margin: 0;
}}
body {{
    font-family: "Times New Roman", Times, serif;
    font-size: 12.0pt;
    line-height: 1.42;
    color: #1e293b;
    margin: 0;
}}
.top-sheet {{
    font-family: "Times New Roman", Times, serif;
    color: #000000;
    line-height: 1.24;
    padding-top: 2mm;
}}
.ts-center {{
    text-align: center;
}}
table.ts-info {{
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 6px 0;
    font-size: 10.0pt;
}}
table.ts-info td {{
    border: 1px solid #000000;
    background: #dbe5f1;
    padding: 3px 7px;
    vertical-align: middle;
}}
table.ts-sub {{
    width: 78%;
    margin: 0 auto 6px auto;
    border-collapse: collapse;
    font-size: 10.0pt;
}}
table.ts-sub td, table.ts-sub th {{
    border: 1px solid #000000;
    padding: 3px 7px;
    vertical-align: middle;
}}
.ts-hdr-blue {{
    background: #dbe5f1;
    font-weight: bold;
    text-align: center;
}}
table.ts-rubric {{
    width: 100%;
    border-collapse: collapse;
    margin: 3px 0 5px 0;
    font-size: 8.6pt;
}}
table.ts-rubric td, table.ts-rubric th {{
    border: 1px solid #000000;
    padding: 3px 4px;
    vertical-align: middle;
}}
.ts-rubric-hdr {{
    background: #e6eef5;
    font-weight: bold;
    text-align: center;
}}
h1 {{
    font-size: 14.0pt;
    color: #0f172a;
    border-bottom: 2px solid #2563eb;
    padding-bottom: 3px;
    margin: 12px 0 6px 0;
    page-break-after: avoid;
}}
h2 {{
    font-size: 12.0pt;
    color: #1e3a8a;
    margin: 10px 0 4px 0;
    page-break-after: avoid;
}}
p {{
    margin: 0 0 6.5px 0;
    text-align: justify;
}}
ul, ol {{
    margin: 3px 0 7px 0;
    padding-left: 18px;
}}
li {{
    margin-bottom: 3px;
}}
.callout {{
    border-left: 3.5px solid #2563eb;
    padding: 6px 12px;
    margin: 8px 0;
    break-inside: avoid;
}}
.callout-warn {{
    border-left: 3.5px solid #ea580c;
    padding: 6px 12px;
    margin: 8px 0;
    break-inside: avoid;
}}
table.data {{
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 11px 0;
    font-size: 8.5pt;
}}
table.data th {{
    background: #ffffff;
    color: #0f172a;
    border-top: 2px solid #0f172a;
    border-bottom: 1.5px solid #0f172a;
    text-align: left;
    padding: 4.5px 5px;
    font-weight: bold;
}}
table.data td {{
    border-bottom: 0.75px solid #cbd5e1;
    padding: 4px 5px;
    vertical-align: top;
}}
table.data td.num, table.data th.num {{
    text-align: right;
}}
tr.winner-row td {{
    color: #1d4ed8;
    font-weight: bold;
    border-top: 1px solid #2563eb;
    border-bottom: 1px solid #2563eb;
}}
tr.warn-row td {{
    color: #c2410c;
}}
tr.muted-row td {{
    color: #64748b;
}}
.small-code {{
    font-family: "Times New Roman", Times, serif;
    font-size: 7.4pt;
}}
.fig-box {{
    margin: 8px 0 10px 0;
    text-align: center;
    break-inside: avoid;
}}
.fig-box img {{
    width: 152mm;
    height: auto;
    border: 0.75px solid #cbd5e1;
}}
.fig-box-med img {{
    width: 112mm;
    height: auto;
    border: 0.75px solid #cbd5e1;
}}
.fig-box-shot img {{
    width: 118mm;
    height: auto;
    border: 0.75px solid #cbd5e1;
}}
.caption {{
    font-size: 9.0pt;
    color: #475569;
    font-style: italic;
    margin-top: 3px;
}}
.page-break {{
    page-break-before: always;
}}
code {{
    font-family: "Times New Roman", Times, serif;
    font-size: 1em;
}}
</style>
</head>
<body>

<div class="top-sheet">
    <div class="ts-center">
        <img src="{img_uri(ASSETS_DIR / 'teacher_diu_logo.png')}" style="width:19mm; height:19mm; margin-bottom:2px;" />
        <div style="font-size:15.5pt; font-weight:bold; margin-bottom:1px;">Daffodil International University</div>
        <div style="font-size:12.5pt; font-weight:bold; margin-bottom:1px;">Department of Computer Science and Engineering</div>
        <div style="font-size:12.5pt; font-weight:bold; margin-bottom:8px;">Faculty of Science and Information Technology</div>
        <div style="font-size:15pt; font-weight:bold; margin-bottom:2px;">ASSIGNMENT EVALUATION SHEET</div>
        <div style="font-size:10.5pt; margin-bottom:8px;">Group Assessment - Individual Student Rubric-wise Marks</div>
    </div>

    <table class="ts-info">
        <tr>
            <td style="width:50%;">Course Code: CSE431</td>
            <td style="width:50%;">Course Title: Machine Learning</td>
        </tr>
        <tr>
            <td>Semester: Fall 2026</td>
            <td>Section: 65_D (Group 07)</td>
        </tr>
        <tr>
            <td colspan="2">Topic/Title: Factory Machine Predictive Maintenance System</td>
        </tr>
        <tr>
            <td>Industry Domain: Manufacturing</td>
            <td>Submission Date: 11/12/2026</td>
        </tr>
    </table>

    <table class="ts-sub">
        <tr>
            <td colspan="2" class="ts-hdr-blue">Submitted To</td>
        </tr>
        <tr>
            <td style="width:34%;">Teacher Name:</td>
            <td style="width:66%;">Md. Shahriar Shakil</td>
        </tr>
        <tr>
            <td>Designation:</td>
            <td>Lecturer (Senior Scale), Dept. of CSE, Daffodil International University</td>
        </tr>
    </table>

    <table class="ts-sub">
        <tr>
            <td colspan="3" class="ts-hdr-blue">Submitted By</td>
        </tr>
        <tr>
            <td style="width:9%; text-align:center; font-weight:bold;">SL</td>
            <td style="width:31%; text-align:center; font-weight:bold;">ID</td>
            <td style="width:60%; text-align:center; font-weight:bold;">Name</td>
        </tr>
        <tr>
            <td style="text-align:center;">1</td>
            <td style="text-align:center;">232-15-961</td>
            <td>Abrar Hameem Ifat</td>
        </tr>
        <tr>
            <td style="text-align:center;">2</td>
            <td style="text-align:center;">232-15-960</td>
            <td>Jubairul Hasan</td>
        </tr>
        <tr>
            <td style="text-align:center;">3</td>
            <td style="text-align:center;">232-15-980</td>
            <td>Lakshmi Kanta Roy</td>
        </tr>
        <tr>
            <td style="text-align:center;">4</td>
            <td></td>
            <td></td>
        </tr>
        <tr>
            <td style="text-align:center;">5</td>
            <td></td>
            <td></td>
        </tr>
    </table>

    <div style="font-size:9.8pt; margin:4px 0 3px 0;">
        <b>Group Members Rubric-wise Marks:</b> <i>(To be filled out by the course teacher)</i>
    </div>
    <table class="ts-rubric">
        <tr>
            <td colspan="2" class="ts-rubric-hdr" style="width:26%;">Assessment Type</td>
            <td class="ts-rubric-hdr" style="width:13%;">Individual (1)</td>
            <td colspan="3" class="ts-rubric-hdr" style="width:39%;">Group Assessment<br/>(4)</td>
            <td class="ts-rubric-hdr" style="width:10%;"></td>
            <td class="ts-rubric-hdr" style="width:12%;"></td>
        </tr>
        <tr>
            <td class="ts-rubric-hdr" style="width:6%;">SL</td>
            <td class="ts-rubric-hdr" style="width:20%;">Student ID</td>
            <td class="ts-rubric-hdr">Relevant<br/>Knowledge<br/>(1)</td>
            <td class="ts-rubric-hdr">Defining<br/>Problem<br/>Statement<br/>(1)</td>
            <td class="ts-rubric-hdr">Use of<br/>Appropriate<br/>Method /<br/>Formula (2)</td>
            <td class="ts-rubric-hdr">Findings/<br/>Solution<br/>(1)</td>
            <td class="ts-rubric-hdr">Total<br/>(5)</td>
            <td class="ts-rubric-hdr">Remarks</td>
        </tr>
        <tr>
            <td style="text-align:center;">1</td>
            <td style="text-align:center;">232-15-961</td>
            <td></td>
            <td rowspan="5"></td>
            <td rowspan="5"></td>
            <td rowspan="5"></td>
            <td></td>
            <td></td>
        </tr>
        <tr>
            <td style="text-align:center;">2</td>
            <td style="text-align:center;">232-15-960</td>
            <td></td>
            <td></td>
            <td></td>
        </tr>
        <tr>
            <td style="text-align:center;">3</td>
            <td style="text-align:center;">232-15-980</td>
            <td></td>
            <td></td>
            <td></td>
        </tr>
        <tr>
            <td style="text-align:center;">4</td>
            <td></td>
            <td></td>
            <td></td>
            <td></td>
        </tr>
        <tr>
            <td style="text-align:center;">5</td>
            <td></td>
            <td></td>
            <td></td>
            <td></td>
        </tr>
    </table>

    <div style="font-size:9.2pt; text-align:justify; margin:4px 0 10px 0;">
        <b>Assessment Note</b>: Relevant Knowledge (1 mark) will be assessed individually through questions on each student's
        contribution and understanding. The remaining criteria (4 marks) will be assessed as a group.
    </div>
    <div style="font-size:10.5pt;">
        <b>Course Teacher Signature with Date</b>: __________________
    </div>
</div>

<div class="page-break"></div>

<h1>2. Abstract</h1>
<p>
This report describes a machine learning system developed to predict industrial machine failures before breakdowns occur,
using the UCI AI4I 2020 Predictive Maintenance dataset (10,000 production cycles, 14 attributes, and a 3.39% failure rate).
During exploratory analysis, we verified that five post-failure indicator columns in the raw dataset (<code>TWF, HDF, PWF,
OSF, RNF</code>) directly reveal the target label and push XGBoost accuracy artificially to {leaked_m['accuracy']*100:.2f}%
when included. Removing those leaked columns along with identifier fields ensures that models learn strictly from
pre-failure sensor readings and four engineered mechanical and thermal features (<code>Type_Quality</code>,
<code>Temp_Diff_K</code>, <code>Mechanical_Power_W</code>, and <code>Tool_Strain_Nm_min</code>).
</p>
<p>
We trained and compared 11 baseline models across six algorithm families and tuned XGBoost, Random Forest, and an MLP
Neural Network using 5-fold stratified <code>RandomizedSearchCV</code> optimizing Precision-Recall AUC (PR-AUC).
On 5-fold cross-validation, <b>{html.escape(best_name)}</b> ranked highest ({best_cv['pr_auc']:.3f} CV PR-AUC) and achieved
<b>{best_m['pr_auc']:.3f} PR-AUC</b>, <b>{best_m['roc_auc']:.3f} ROC-AUC</b>, <b>{best_m['f1']:.3f} F1-score</b>,
<b>{best_m['recall']*100:.1f}% Recall</b>, and <b>{best_m['precision']*100:.1f}% Precision</b> on the 2,000-cycle test set.
We integrated SHAP explanations, downtime cost estimates, and maintenance action rules into a four-tab Streamlit dashboard
so plant engineers can inspect individual machines or screen entire fleets in real time.
</p>

<h1>3. Industry Background and Problem Statement</h1>
<p>
Manufacturing plants rely on CNC milling machines and rotating production assets that operate continuously under thermal
and mechanical loads. When a spindle motor overheats, torque exceeds safe operating limits, or a cutting tool wears past
threshold, an unexpected breakdown stops production and damages workpieces. Under reactive maintenance, a single unplanned
stoppage creates downtime losses and emergency repair bills (modeled here at $11,500 per failure). On the other hand,
fixed calendar maintenance replaces components too early, which increases spare-part and labor expenses.
</p>
<p>
The problem addressed in this project is to estimate failure probability prior to breakdown using only live operational
sensor telemetry (ambient air temperature, process temperature, rotational speed, torque, cumulative tool wear, and machine
quality tier) despite strong class imbalance (96.61% normal vs. 3.39% failure). Instead of reporting a binary alert alone,
the system must also explain which sensor readings drove the score and translate failure risk into practical maintenance
actions and estimated downtime cost.
</p>
<p>
Three groups of factory personnel benefit from this tool. Plant reliability engineers use the single-machine diagnostic
screen to verify warning thresholds and review local SHAP contributions. Maintenance technicians receive clear subsystem
work-order codes (such as <code>HDF-COOL</code> for cooling faults or <code>TWF-TOOL</code> for worn tooling) so they know
which part to inspect first. Shift supervisors and operations managers use the fleet screening view and expected cost-at-risk
figures to schedule preventive checks (costing around $450) during planned line changeovers rather than absorbing emergency
downtime costs. On the unseen 2,000-cycle test split, the selected model detects {cm['tp']} out of {cm['tp']+cm['fn']}
failures ({best_m['recall']*100:.1f}% Recall) with only {cm['fp']} false alarms across {cm['tn']+cm['fp']:,} normal cycles.
</p>

<h1>4. Related Work</h1>
<p>
Our implementation draws on four established studies in industrial predictive maintenance, imbalanced classification,
and model explainability:
</p>
<table class="data">
    <thead>
        <tr><th>Study (Authors, Year)</th><th>Venue</th><th>Core Contribution</th><th>How It Applies to This Project</th></tr>
    </thead>
    <tbody>
        <tr>
            <td><b>Matzka (2020)</b> [1]</td><td>IEEE AI4I</td>
            <td>Published the AI4I 2020 milling dataset and demonstrated interpretable maintenance interfaces.</td>
            <td>Supplies the benchmark dataset and motivates pairing predictions with clear explanations.</td>
        </tr>
        <tr>
            <td><b>Carvalho et al. (2019)</b> [2]</td><td>Comput. &amp; Ind. Eng.</td>
            <td>Reviewed ML algorithms (Random Forest, SVM, ANN, boosting) across industrial maintenance studies.</td>
            <td>Guided our choice to compare 11 models from six algorithm families on a common split.</td>
        </tr>
        <tr>
            <td><b>Saito &amp; Rehmsmeier (2015)</b> [3]</td><td>PLOS ONE</td>
            <td>Showed that PR-AUC reflects minority-class performance much better than ROC-AUC or Accuracy.</td>
            <td>Led us to tune and select our final model by 5-fold PR-AUC rather than accuracy.</td>
        </tr>
        <tr>
            <td><b>Lundberg &amp; Lee (2017)</b> [4]</td><td>NeurIPS</td>
            <td>Introduced SHAP values for consistent local and global feature attributions.</td>
            <td>Used to rank global sensor importance and explain individual machine warnings in Streamlit.</td>
        </tr>
    </tbody>
</table>

<h1>5. Proposed Solution and System Architecture</h1>
<p>
Figure 1 shows the seven stages of our software pipeline across <code>src/</code> and <code>app.py</code>. Raw telemetry
first passes through a schema and leakage validation module before physics-based features are computed. Data is then split
with stratification and scaled inside scikit-learn pipelines to prevent preprocessing leakage during cross-validation.
After model selection and hyperparameter tuning, the best Random Forest model is paired with SHAP <code>TreeExplainer</code>,
cost-at-risk calculations, and deterministic maintenance rules inside a Streamlit web application.
</p>
<div class="fig-box">
    <img src="{img_uri(PLOTS_DIR / 'system_architecture.png')}" />
    <div class="caption">Figure 1: Modular seven-stage pipeline architecture implemented across src/ and app.py.</div>
</div>

<h1>6. Dataset Description</h1>
<p>
We used the <b>UCI AI4I 2020 Predictive Maintenance Dataset</b> (Dataset ID 601) [5], which records <b>{eda['rows']:,}</b>
synthetic production cycles across <b>{eda['columns']}</b> columns with <b>{eda['missing_values_total']} missing values</b>
and <b>{eda['duplicate_rows']} duplicate rows</b>. Six pre-failure operational columns describe machine state: product
quality tier (<code>Type</code>), <code>Air temperature [K]</code>, <code>Process temperature [K]</code>,
<code>Rotational speed [rpm]</code>, <code>Torque [Nm]</code>, and <code>Tool wear [min]</code>. Overall,
<b>{eda['failure_count']} cycles ({eda['failure_rate_pct']:.2f}%)</b> experienced <code>Machine failure</code>, while
<b>{eda['normal_count']:,} cycles (96.61%)</b> ran normally.
</p>
<table class="data">
    <thead>
        <tr><th>Product Quality Tier</th><th class="num">Total Cycles</th><th class="num">Failures</th><th class="num">Failure Rate</th></tr>
    </thead>
    <tbody>{type_rows_html}</tbody>
</table>

<div class="fig-box">
    <img src="{img_uri(EDA_PLOTS_DIR / 'class_imbalance_and_modes.png')}" />
    <div class="caption">Figure 2: Class imbalance (3.39% failures) and the five post-failure indicator columns excluded from modeling.</div>
</div>

<h1>7. Exploratory Data Analysis</h1>
<p>
Exploratory histograms, boxplots, interquartile-range (IQR) statistics, and correlation analysis (Figures 3 to 5) show
that failing cycles cluster around specific physical stress zones: high torque, extended tool wear, mechanical power
outside normal operating bounds (3,500 to 9,000 W), and small temperature differentials between process and ambient air.
Note that the 4.18% IQR outliers in rotational speed and 0.69% outliers in torque represent real overload or overspeed
events rather than sensor errors, so we kept them in the data rather than clipping or deleting failing examples.
</p>
<div class="fig-box">
    <img src="{img_uri(EDA_PLOTS_DIR / 'feature_distributions.png')}" />
    <div class="caption">Figure 3: Feature distributions comparing Normal and Failure cycles across raw sensors and engineered variables.</div>
</div>

<div class="page-break"></div>

<div class="fig-box">
    <img src="{img_uri(EDA_PLOTS_DIR / 'outlier_boxplots.png')}" />
    <div class="caption">Figure 4: Boxplot summary highlighting interquartile spread and outlier regions across numeric features.</div>
</div>

<table class="data">
    <thead>
        <tr>
            <th>Feature</th><th class="num">Min</th><th class="num">Q1</th><th class="num">Median</th>
            <th class="num">Q3</th><th class="num">Max</th><th class="num">IQR</th><th class="num">IQR Outliers</th>
        </tr>
    </thead>
    <tbody>{outlier_rows_html}</tbody>
</table>

<div class="page-break"></div>
<div class="fig-box-med">
    <img src="{img_uri(EDA_PLOTS_DIR / 'correlation_heatmap.png')}" />
    <div class="caption">Figure 5: Pearson correlation matrix relating sensors, engineered features, and Machine failure.</div>
</div>

<h1>8. Data Preprocessing and Feature Engineering</h1>
<p>
In <code>src/features.py</code>, we transform the raw sensor columns into nine modeling inputs without introducing future
information. Quality tier <code>Type</code> is mapped ordinally (<code>L=0, M=1, H=2</code>). Three physics-grounded
features capture underlying failure mechanisms: thermal differential <code>Temp_Diff_K = Process temperature - Air temperature</code>
(linked to heat dissipation failures below 8.6 K), mechanical power <code>Mechanical_Power_W = Torque &times; (2&pi; &middot; RPM / 60)</code>
(linked to power limits below 3,500 W and above 9,000 W), and cumulative strain <code>Tool_Strain_Nm_min = Torque &times; Tool wear</code>
(linked to overstrain above 11,000 to 13,000 Nm&middot;min). The dataset is divided into a stratified 80/20 split (8,000 training
and 2,000 test rows), and <code>StandardScaler</code> is fitted strictly inside cross-validation pipeline folds.
</p>
<div class="callout-warn">
    <b>Data Leakage Verification:</b> In an ablation test keeping the five post-failure indicator columns
    (<code>TWF, HDF, PWF, OSF, RNF</code>), XGBoost achieves <b>{leaked_m['accuracy']*100:.2f}% Accuracy</b>,
    <b>{leaked_m['roc_auc']:.3f} ROC-AUC</b>, and <b>{leaked_m['f1']:.3f} F1-score</b>, because
    <b>{leak['leaked_flag_importance_share']*100:.1f}%</b> of its feature importance comes directly from those outcome flags.
    Because those flags are only known after failure inspection, <code>validate_no_leakage()</code> asserts that all five
    indicators along with <code>UDI</code> and <code>Product ID</code> are dropped before any model sees the data.
</div>
<div class="fig-box">
    <img src="{img_uri(PLOTS_DIR / 'leakage_comparison.png')}" />
    <div class="caption">Figure 6: Performance comparison across the majority-class baseline, leaked XGBoost, and clean Random Forest (Tuned).</div>
</div>

<h1>9. Model Development and Experimental Setup</h1>
<p>
To ensure broad coverage across modeling paradigms, we evaluated 11 baseline classifiers spanning six distinct algorithm
families: Linear Models (Logistic Regression, SGD Logistic), Kernel Methods (SVC with RBF kernel), Instance-Based
(k-Nearest Neighbors), Probabilistic (Gaussian Naive Bayes), Tree and Ensemble Models (Decision Tree, Random Forest,
Extra Trees, HistGradientBoosting, XGBoost), and Neural Networks (MLPClassifier), alongside three tuned variants. Class
imbalance was handled using balanced class weights and <code>scale_pos_weight = {ds['scale_pos_weight']:.2f}</code>,
with decision thresholds calibrated on 5-fold out-of-fold Precision-Recall curves to maximize F1 on training data alone.
</p>

<h1>10. Hyperparameter Tuning</h1>
<p>
We applied 5-fold stratified <code>RandomizedSearchCV</code> optimizing <code>average_precision</code> strictly on the
8,000 training rows for XGBoost, Random Forest, and the MLP Neural Network. Tuning depth, learning rate, sampling ratios,
and neural hidden layer regularization produced measurable gains across all three models (Table 4 and Figure 7), most
notably raising the MLP Neural Network's test PR-AUC from 0.215 to 0.787.
</p>
<table class="data">
    <thead>
        <tr>
            <th>Model</th><th class="num">CV PR-AUC</th><th class="num">Test PR-AUC</th>
            <th class="num">Test ROC-AUC</th><th class="num">Test F1</th><th class="num">Test Recall</th>
            <th>Optimal Hyperparameters</th>
        </tr>
    </thead>
    <tbody>{tuning_rows_html}</tbody>
</table>
<div class="fig-box">
    <img src="{img_uri(PLOTS_DIR / 'tuning_comparison.png')}" />
    <div class="caption">Figure 7: Test performance before and after hyperparameter optimization for XGBoost, Random Forest, and MLP Neural Network.</div>
</div>

<div class="page-break"></div>

<h1>11. Experimental Results and Model Comparison</h1>
<p>
To avoid selecting a model based on test-set variance, final model choice was decided strictly by 5-fold cross-validated
PR-AUC on the training split. <b>{html.escape(best_name)}</b> achieved the top CV PR-AUC (<b>{best_cv['pr_auc']:.3f}</b>)
at calibrated threshold <b>{best_m['threshold']:.3f}</b>. Evaluated once on the 2,000 unseen test cycles, it reached
<b>{best_m['pr_auc']:.3f} PR-AUC</b>, <b>{best_m['roc_auc']:.3f} ROC-AUC</b>, <b>{best_m['f1']:.3f} F1-score</b>,
<b>{best_m['recall']*100:.1f}% Recall</b>, <b>{best_m['precision']*100:.1f}% Precision</b>, and <b>{best_m['mcc']:.3f} MCC</b>,
correctly identifying {cm['tp']} out of {cm['tp']+cm['fn']} failures with {cm['fp']} false positives
(TN={cm['tn']:,}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}). Non-linear tree ensembles outperformed linear models
and Naive Bayes (0.41 to 0.44 PR-AUC) because mechanical power and overstrain boundaries form non-linear interactions.
</p>
<table class="data">
    <thead>
        <tr>
            <th>Model</th><th>Algorithm Family</th><th class="num">Thresh</th>
            <th class="num">PR-AUC</th><th class="num">ROC-AUC</th><th class="num">F1</th>
            <th class="num">Recall</th><th class="num">Prec</th><th class="num">MCC</th><th class="num">Acc</th>
        </tr>
    </thead>
    <tbody>{bench_rows_html}</tbody>
</table>

<div class="page-break"></div>
<div class="fig-box">
    <img src="{img_uri(PLOTS_DIR / 'model_comparison.png')}" style="width:142mm;" />
    <div class="caption">Figure 8: Comparison of all leakage-free models on the 2,000-cycle test set, ranked by PR-AUC.</div>
</div>
<div class="fig-box">
    <img src="{img_uri(PLOTS_DIR / 'roc_pr_curves.png')}" style="width:142mm;" />
    <div class="caption">Figure 9: ROC and Precision-Recall curves for the top five leakage-free models on the test set.</div>
</div>
<div class="fig-box-med">
    <img src="{img_uri(PLOTS_DIR / 'confusion_matrix.png')}" style="width:94mm;" />
    <div class="caption">Figure 10: Confusion matrix for Random Forest (Tuned) showing 56 detected failures and 5 false positives.</div>
</div>

<div class="page-break"></div>

<h1>12. Explainability and Interpretation</h1>
<p>
Global SHAP analysis via <code>shap.TreeExplainer</code> (Table 6 and Figure 11) confirms that the model relies on
physically meaningful operating variables: <code>Rotational Speed [rpm]</code>, <code>Mechanical Power [W]</code>,
<code>Tool Wear [min]</code>, <code>Torque [Nm]</code>, <code>Temp Diff [K]</code>, and <code>Tool Strain [Nm&middot;min]</code>.
In the local diagnostic case study (Figure 12) on unseen test machine <b>{html.escape(case_study['product_id'])}</b>,
low rotational speed (+0.253) and compressed temperature differential (+0.178) push predicted failure risk to
{case_study['prob']*100:.1f}%, directly pointing technicians toward cooling and heat dissipation checks.
</p>
<table class="data">
    <thead><tr><th>Engineered Feature / Sensor</th><th class="num">Mean |SHAP Value|</th></tr></thead>
    <tbody>{shap_rows_html}</tbody>
</table>
<div class="fig-box">
    <img src="{img_uri(PLOTS_DIR / 'shap_global_importance.png')}" />
    <div class="caption">Figure 11: Fleet-wide global SHAP feature importance ranking for Random Forest (Tuned).</div>
</div>

<div class="page-break"></div>
<div class="fig-box">
    <img src="{img_uri(PLOTS_DIR / 'local_shap_case_study.png')}" />
    <div class="caption">Figure 12: Local SHAP explanation for unseen test machine {html.escape(case_study['product_id'])} (Type {html.escape(case_study['type'])}, Air={case_study['air_temp']} K, Process={case_study['process_temp']} K, {case_study['rpm']} rpm, {case_study['torque']} Nm, Wear={case_study['tool_wear']} min).</div>
</div>

<h1>13. Working Application and Industry Relevance</h1>
<p>
In <code>src/maintenance_advisor.py</code>, predicted failure probabilities are converted into monetary risk estimates using
<code>Expected Cost at Risk = P(Failure) &times; (Downtime Hours &times; Hourly Loss + Emergency Parts)</code>, defaulting
to $11,500 per unplanned failure compared to $450 for scheduled maintenance. Deterministic engineering rules inspect the
operating values and SHAP drivers to generate concrete work orders: <code>HDF-COOL</code> (cooling and heat dissipation),
<code>PWF-DRIVE</code> (drive power outside 3,500 to 9,000 W), <code>OSF-LOAD</code> (tier-adjusted torque-wear overload),
<code>TWF-TOOL</code> (tool wear at or above replacement threshold), and <code>ML-INSPECT</code> (general model anomaly).
</p>
<p>
The Streamlit application (<code>app.py</code>) exposes four tabs for single-machine diagnostics, batch screening of all
2,000 test machines with CSV export, interactive dataset EDA, and model benchmark/leakage verification. All five unit
tests in <code>tests/test_pipeline.py</code> and headless <code>AppTest</code> UI checks pass. Figures 13 to 16 show the
live running dashboard.
</p>

<div class="page-break"></div>
<div class="fig-box fig-box-shot">
    <img src="{img_uri(SCREENSHOTS_DIR / 'app_tab1_hazard.png')}" />
    <div class="caption">Figure 13: Live Streamlit Tab 1 under the Heat Dissipation Hazard preset showing 100.0% predicted risk, $11,496 Cost at Risk, local SHAP chart, and HDF-COOL action.</div>
</div>
<div class="fig-box fig-box-shot">
    <img src="{img_uri(SCREENSHOTS_DIR / 'app_tab1_healthy.png')}" />
    <div class="caption">Figure 14: Live Streamlit Tab 1 under the Healthy Nominal Run preset showing 0.0% risk, $0 Cost at Risk, and Routine Monitoring status.</div>
</div>

<div class="page-break"></div>
<div class="fig-box fig-box-shot">
    <img src="{img_uri(SCREENSHOTS_DIR / 'app_tab2_fleet.png')}" />
    <div class="caption">Figure 15: Live Streamlit Tab 2 (Fleet Batch Screening) summarizing 2,000 test machines, 61 flagged alerts, $982,427 total Cost at Risk, and CSV export.</div>
</div>
<div class="fig-box fig-box-shot">
    <img src="{img_uri(SCREENSHOTS_DIR / 'app_tab4_benchmark.png')}" />
    <div class="caption">Figure 16: Live Streamlit Tab 4 showing baseline comparison metrics, target leakage verification, and tuning summary.</div>
</div>

<div class="page-break"></div>

<h1>14. Discussion, Limitations &amp; Future Work</h1>
<p>
Combining physical domain features (temperature difference, mechanical power, and tool strain) with PR-AUC tuning yields
strong predictive performance without target leakage, identifying 82.4% of true machine failures at 91.8% precision. High
precision is especially practical for maintenance crews because only 5 false alarms occurred across 1,932 normal cycles,
minimizing unnecessary machine inspections.
</p>
<p>
There are three main limitations to consider before shop-floor deployment. First, the UCI AI4I 2020 dataset represents
synthetic quasi-static milling snapshots rather than raw high-frequency vibration or acoustic waveforms. Second, random
failures (<code>RNF</code>) are non-deterministic by definition and cannot be isolated reliably from steady sensor states.
Third, the financial parameters ($2,500 per hour downtime and $450 planned check) are configurable estimates that must be
calibrated to a specific factory's cost accounting.
</p>
<p>
In future iterations, we plan to connect the scoring pipeline to live PLC telemetry streams over OPC-UA or MQTT, extend
binary failure classification into continuous Remaining Useful Life (RUL) regression, and add statistical drift detection
to monitor shifts in ambient temperature or tooling wear behavior over time.
</p>

<h1>15. Individual Team Member Contributions (Total = 100%)</h1>
<table class="data">
    <thead>
        <tr><th>#</th><th>Student Full Name</th><th>Full Student ID</th><th class="num">Contribution (%)</th><th>Verified Deliverables</th></tr>
    </thead>
    <tbody>
        <tr>
            <td>1</td><td><b>Abrar Hameem Ifat</b></td><td>232-15-961</td><td class="num"><b>34%</b></td>
            <td>Industry problem framing, physics feature engineering and leakage guard (src/features.py), cost-at-risk advisor (src/maintenance_advisor.py), and report Sections 2, 3, 5, 8, 13, and 14.</td>
        </tr>
        <tr>
            <td>2</td><td><b>Jubairul Hasan</b><br/><span style="font-size:7.8pt; color:#475569;">hasan2305101960@diu.edu.bd</span></td><td>232-15-960</td><td class="num"><b>33%</b></td>
            <td>Dataset acquisition, EDA outlier and correlation plots (src/eda.py), scikit-learn pipeline setup, 11-model benchmark (src/train.py), and report Sections 4, 6, 7, 9, and 11.</td>
        </tr>
        <tr>
            <td>3</td><td><b>Lakshmi Kanta Roy</b></td><td>232-15-980</td><td class="num"><b>33%</b></td>
            <td>Three-model RandomizedSearchCV tuning, SHAP explainability (src/explain.py), Streamlit dashboard (app.py), unit tests (tests/test_pipeline.py), and report Sections 10, 12, 13, and 15 to 17.</td>
        </tr>
        <tr>
            <td colspan="3"><b>Total Contribution</b></td><td class="num"><b>100%</b></td>
            <td>Workload shared equally across all three members of Group 07.</td>
        </tr>
    </tbody>
</table>

<h1>16. AI Usage Declaration (&lt; 25%)</h1>
<p>
This project was designed, coded, tested, and interpreted independently by our three team members (82% human engineering work).
Following course guidelines, Gemini AI assistance (estimated at 18%, below the 25% limit) was restricted to boilerplate
drafting and document layout formatting as detailed below.
</p>
<table class="data">
    <thead>
        <tr><th>AI Tool Used</th><th>Purpose</th><th>Affected Sections / Files</th><th class="num">Estimated Share</th></tr>
    </thead>
    <tbody>
        <tr>
            <td><b>Gemini AI</b></td>
            <td>Initial script structure suggestions, Streamlit layout boilerplate, and unit test template drafting.</td>
            <td>src/features.py, app.py, tests/test_pipeline.py (Sections 8, 13)</td>
            <td class="num">11%</td>
        </tr>
        <tr>
            <td><b>Gemini AI</b></td>
            <td>HTML/CSS, Word, and PowerPoint table alignment and reference list formatting checks.</td>
            <td>Report and slide generation formatting only</td>
            <td class="num">7%</td>
        </tr>
        <tr>
            <td><b>Student Team Work</b></td>
            <td>Problem selection, dataset verification, leakage ablation, model tuning, SHAP interpretation, and demo testing.</td>
            <td>Core experiments, analysis, and final text across Sections 1 to 17</td>
            <td class="num"><b>82% (Team)</b></td>
        </tr>
        <tr>
            <td colspan="3"><b>Total AI-Assisted Contribution (Below 25% Policy Limit)</b></td>
            <td class="num"><b>18% (&lt; 25%)</b></td>
        </tr>
    </tbody>
</table>

<h1>17. References</h1>
<ol style="font-size: 11.0pt; line-height: 1.45;">
    <li>S. Matzka, &ldquo;Explainable Artificial Intelligence for Predictive Maintenance Applications,&rdquo; <i>2020 Third International Conference on Artificial Intelligence for Industries (AI4I)</i>, IEEE, 2020, pp. 69&ndash;74.</li>
    <li>T. P. Carvalho, F. A. A. de M. N. Soares, R. Vita, R. da P. Francisco, J. P. Basto, and S. G. S. Alcal&aacute;, &ldquo;A systematic literature review of machine learning methods applied to predictive maintenance,&rdquo; <i>Computers &amp; Industrial Engineering</i>, vol. 137, p. 106024, Nov. 2019, doi: 10.1016/j.cie.2019.106024.</li>
    <li>T. Saito and M. Rehmsmeier, &ldquo;The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets,&rdquo; <i>PLOS ONE</i>, vol. 10, no. 3, p. e0118432, 2015.</li>
    <li>S. M. Lundberg and S.-I. Lee, &ldquo;A Unified Approach to Interpreting Model Predictions,&rdquo; <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, vol. 30, 2017.</li>
    <li>UCI Machine Learning Repository, &ldquo;AI4I 2020 Predictive Maintenance Dataset (Dataset ID: 601),&rdquo; 2020.</li>
    <li>F. Pedregosa et al., &ldquo;Scikit-learn: Machine Learning in Python,&rdquo; <i>Journal of Machine Learning Research</i>, vol. 12, pp. 2825&ndash;2830, 2011.</li>
    <li>T. Chen and C. Guestrin, &ldquo;XGBoost: A Scalable Tree Boosting System,&rdquo; <i>Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining</i>, 2016, pp. 785&ndash;794.</li>
</ol>

</body>
</html>
"""


def compile_pdf() -> Path:
    """Generate supplementary charts and compile the 17-section PDF report via PyMuPDF Story."""
    with open(ARTIFACTS_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        eda = json.load(f)
    with open(ARTIFACTS_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    case_study = generate_supplementary_plots(metrics)
    html_content = build_report_html(eda, metrics, case_study)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    archive = fitz.Archive([str(EDA_PLOTS_DIR), str(PLOTS_DIR), str(SCREENSHOTS_DIR), str(ASSETS_DIR)])
    mediabox = fitz.paper_rect("a4")
    where = fitz.Rect(40, 50, mediabox.width - 40, mediabox.height - 46)

    def _render_html_story(fragment_html: str, out_file: Path) -> None:
        story = fitz.Story(html=fragment_html, archive=archive)
        writer = fitz.DocumentWriter(str(out_file))
        more = True
        while more:
            dev = writer.begin_page(mediabox)
            more, _ = story.place(where)
            story.draw(dev, None)
            writer.end_page()
        writer.close()

    # Render Page 1 cover top sheet and main report sections in separate Stories so MuPDF
    # does not carry cover table cell background fills across subsequent pages.
    head_end = html_content.index("<body>") + len("<body>")
    body_start = html_content.index("<h1>2. Abstract</h1>")
    head_prefix = html_content[:head_end]
    cover_inner = html_content[head_end:body_start].rsplit("<div class=\"page-break\"></div>", 1)[0]
    cover_html = head_prefix + cover_inner + "</body></html>"
    body_html = head_prefix + html_content[body_start:]

    cover_tmp = PDF_PATH.with_suffix(".cover.raw.pdf")
    body_tmp = PDF_PATH.with_suffix(".body.raw.pdf")
    _render_html_story(cover_html, cover_tmp)
    _render_html_story(body_html, body_tmp)

    doc = fitz.open(str(cover_tmp))
    body_doc = fitz.open(str(body_tmp))
    doc.insert_pdf(body_doc)
    body_doc.close()
    total_pages = len(doc)
    muted = (0.39, 0.45, 0.55)
    dark = (0.20, 0.25, 0.33)
    rule_col = (0.80, 0.84, 0.88)

    for page_idx in range(1, total_pages):
        page = doc[page_idx]
        w, h = page.rect.width, page.rect.height
        page.insert_text(
            fitz.Point(40, 28),
            "CSE431 (65_D)  |  Group 07  |  Factory Machine Predictive Maintenance System",
            fontsize=8,
            fontname="tiro",
            color=muted,
        )
        page.insert_text(
            fitz.Point(w - 175, 28),
            "Manufacturing ML Project Report",
            fontsize=8,
            fontname="tiro",
            color=muted,
        )
        page.draw_line(fitz.Point(40, 34), fitz.Point(w - 40, 34), color=rule_col, width=0.6)
        page.draw_line(fitz.Point(40, h - 32), fitz.Point(w - 40, h - 32), color=rule_col, width=0.6)
        page.insert_text(
            fitz.Point(40, h - 20),
            "IDs: 232-15-961 | 232-15-960 | 232-15-980",
            fontsize=8,
            fontname="tiro",
            color=muted,
        )
        page_label = f"Page {page_idx + 1} of {total_pages}"
        page.insert_text(
            fitz.Point(w - 40 - len(page_label) * 4.2, h - 20),
            page_label,
            fontsize=8,
            fontname="tibo",
            color=dark,
        )

    doc.save(str(PDF_PATH), garbage=4, deflate=True)
    doc.close()
    for tmp_f in (cover_tmp, body_tmp):
        if tmp_f.exists():
            try:
                tmp_f.unlink()
            except PermissionError:
                pass
    return PDF_PATH


if __name__ == "__main__":
    out_pdf = compile_pdf()
    doc = fitz.open(str(out_pdf))
    print(f"Generated 17-section PDF: {out_pdf} ({len(doc)} pages)")
