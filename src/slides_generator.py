"""Build a 12-slide PowerPoint presentation (.pptx) with all IDs in footers and speaker notes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
EDA_PLOTS_DIR = ARTIFACTS_DIR / "eda"
SCREENSHOTS_DIR = ARTIFACTS_DIR / "screenshots"
ASSETS_DIR = ARTIFACTS_DIR / "assets"
REPORTS_DIR = ROOT_DIR / "reports"
PPTX_PATH = REPORTS_DIR / "Factory_Predictive_Maintenance_Presentation.pptx"

NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ORANGE = RGBColor(0xEA, 0x58, 0x0C)
GREEN = RGBColor(0x16, 0xA3, 0x4A)

TEAM_IDS_FOOTER = "Student IDs: 232-15-961 (Abrar)  |  232-15-960 (Jubairul)  |  232-15-980 (Lakshmi)    •    Group 07 • CSE431 (65_D)"


def add_run_text(paragraph: Any, text: str) -> Any:
    """Create a pptx run and assign its text cleanly."""
    run = paragraph.add_run()
    run.text = text
    return run


def add_header_and_footer(
    slide: Any,
    title: str,
    speaker: str,
    slide_num: int,
    total_slides: int,
) -> None:
    """Stamp consistent slide header bar, speaker badge, and mandatory all-IDs footer."""
    # Top accent line
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    # Slide title (full width across top header bar)
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(12.23), Inches(0.62))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = add_run_text(p, title)
    r.font.name = "Times New Roman"
    r.font.size = Pt(23)
    r.font.bold = True
    r.font.color.rgb = NAVY

    # Divider line above footer
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(6.98), Inches(12.23), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    line.line.fill.background()

    # Mandatory Footer with ALL team member student IDs on EVERY slide
    fb = slide.shapes.add_textbox(Inches(0.55), Inches(7.04), Inches(10.5), Inches(0.35))
    fp = fb.text_frame.paragraphs[0]
    fr = add_run_text(fp, TEAM_IDS_FOOTER)
    fr.font.name = "Times New Roman"
    fr.font.size = Pt(10.5)
    fr.font.bold = True
    fr.font.color.rgb = SLATE

    # Slide number
    sb = slide.shapes.add_textbox(Inches(11.4), Inches(7.04), Inches(1.38), Inches(0.35))
    sp = sb.text_frame.paragraphs[0]
    sp.alignment = PP_ALIGN.RIGHT
    sr = add_run_text(sp, f"Slide {slide_num} / {total_slides}")
    sr.font.name = "Times New Roman"
    sr.font.size = Pt(10.5)
    sr.font.bold = True
    sr.font.color.rgb = NAVY


def add_bullets(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: float = 14.0,
) -> None:
    """Add crisp formatted bullet list with bold lead-ins."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        if lead:
            rl = add_run_text(p, f"• {lead} ")
            rl.font.name = "Times New Roman"
            rl.font.size = Pt(font_size)
            rl.font.bold = True
            rl.font.color.rgb = NAVY
            rb = add_run_text(p, body)
        else:
            rb = add_run_text(p, f"• {body}")
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(font_size)
        rb.font.color.rgb = SLATE


def set_notes(slide: Any, notes_text: str) -> None:
    slide.notes_slide.notes_text_frame.text = notes_text


def build_presentation() -> Path:
    """Compile the 12-slide presentation matching all PDF numbers and charts."""
    with open(ARTIFACTS_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        eda = json.load(f)
    with open(ARTIFACTS_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    ds = metrics["dataset"]
    best_name = metrics["best_model_name"]
    best_m = metrics["models"][best_name]["test_metrics_tuned"]
    best_cv = metrics["models"][best_name]["cv_oof_metrics"]
    leak = metrics["leakage_experiment"]
    leaked_m = leak["leaked_model_test_metrics"]
    cm = best_m["confusion_matrix"]
    total_slides = 12

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # ---------- SLIDE 1: TITLE SLIDE ----------
    s1 = prs.slides.add_slide(blank_layout)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    pill = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(0.85), Inches(5.6), Inches(0.45))
    pill.fill.solid()
    pill.fill.fore_color.rgb = BLUE
    pill.line.fill.background()
    pp = pill.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.CENTER
    pr = add_run_text(pp, "CSE431  •  SECTION 65_D  •  GROUP 07  •  DIU")
    pr.font.name = "Times New Roman"
    pr.font.size = Pt(12)
    pr.font.bold = True
    pr.font.color.rgb = WHITE

    logo_path = ASSETS_DIR / "diu_official_logo.png"
    if logo_path.exists():
        logo_card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.35), Inches(0.55), Inches(3.25), Inches(0.95))
        logo_card.fill.solid()
        logo_card.fill.fore_color.rgb = WHITE
        logo_card.line.fill.background()
        s1.shapes.add_picture(str(logo_path), Inches(9.50), Inches(0.63), width=Inches(2.95))

    tb_t = s1.shapes.add_textbox(Inches(0.8), Inches(1.55), Inches(11.7), Inches(1.6))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    pt = tf_t.paragraphs[0]
    rt = add_run_text(pt, "Factory Machine Predictive Maintenance System")
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(38)
    rt.font.bold = True
    rt.font.color.rgb = WHITE

    ps = tf_t.add_paragraph()
    ps.space_before = Pt(8)
    rs = add_run_text(
        ps,
        "Manufacturing Domain (UCI AI4I 2020)  |  11 Models Across 6 Families  |  SHAP Explainability  |  Streamlit App\nInstructor: Md. Shahriar Shakil, Lecturer (Senior Scale), Dept. of CSE, DIU  |  Date: 11/12/2026",
    )
    rs.font.name = "Times New Roman"
    rs.font.size = Pt(16)
    rs.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # Team Member Cards on Title Slide (Mandatory Full Names & Full Student IDs)
    team_cards = [
        ("Abrar Hameem Ifat", "ID: 232-15-961", "34% • Problem Framing, Physics Features, Leakage Guard & PM Advisor"),
        ("Jubairul Hasan", "ID: 232-15-960\nhasan2305101960@diu.edu.bd", "33% • UCI AI4I 2020 EDA, Zero-Leakage Pipelines & 11-Model Benchmark"),
        ("Lakshmi Kanta Roy", "ID: 232-15-980", "33% • 3-Model Tuning, SHAP Explainability, Streamlit App & Tests"),
    ]
    for idx, (name, sid, role) in enumerate(team_cards):
        cx = 0.8 + idx * 4.0
        card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(cx), Inches(3.85), Inches(3.75), Inches(2.15))
        card.fill.solid()
        card.fill.fore_color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        card.line.color.rgb = BLUE
        ctf = card.text_frame
        ctf.word_wrap = True
        ctf.margin_left = Inches(0.2)
        ctf.margin_right = Inches(0.2)
        ctf.margin_top = Inches(0.22)
        p1 = ctf.paragraphs[0]
        r1 = add_run_text(p1, name)
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(16)
        r1.font.bold = True
        r1.font.color.rgb = WHITE
        p2 = ctf.add_paragraph()
        p2.space_before = Pt(4)
        r2 = add_run_text(p2, sid)
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(14)
        r2.font.bold = True
        r2.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)
        p3 = ctf.add_paragraph()
        p3.space_before = Pt(8)
        r3 = add_run_text(p3, role)
        r3.font.name = "Times New Roman"
        r3.font.size = Pt(11.5)
        r3.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    # Title Slide Footer with all IDs
    fb1 = s1.shapes.add_textbox(Inches(0.8), Inches(6.95), Inches(11.8), Inches(0.35))
    fp1 = fb1.text_frame.paragraphs[0]
    fr1 = add_run_text(fp1, f"{TEAM_IDS_FOOTER}    •    Slide 1 / {total_slides}")
    fr1.font.name = "Times New Roman"
    fr1.font.size = Pt(11)
    fr1.font.bold = True
    fr1.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    set_notes(s1, "Speaker: Abrar Hameem Ifat (232-15-961). Introduce project title, course CSE431 Section 65_D, all three team members and IDs, and the manufacturing predictive maintenance objective.")

    # ---------- SLIDE 2: INDUSTRY PROBLEM & STAKEHOLDERS ----------
    s2 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s2, "Industry Problem, Stakeholders & Expected Outcomes", "Abrar", 2, total_slides)
    add_bullets(
        s2, 0.6, 1.15, 6.0, 5.5,
        [
            ("Unplanned Downtime Impact", "CNC & rotating equipment breakdowns halt production lines ($2,500/hr downtime + $1,500 emergency parts = $11,500 total exposure)."),
            ("Calendar Maintenance Cost", "Fixed-interval tool swaps discard healthy tooling early; reactive repair incurs full outage costs."),
            ("Intended Users", "Plant Reliability Engineers, Maintenance Technicians, Shift Supervisors, and Operations Managers."),
            ("Observed Test Performance", f"Detects {cm['tp']}/{cm['tp']+cm['fn']} unseen failures ({best_m['recall']*100:.1f}% Recall) with {cm['fp']} false positives ({best_m['precision']*100:.1f}% Precision)."),
            ("Maintenance Cost Comparison", "Compares Expected Downtime Cost at Risk ($) vs Planned Check ($450) to prioritize inspections."),
        ],
        font_size=14.5,
    )
    s2.shapes.add_picture(str(PLOTS_DIR / "system_architecture.png"), Inches(6.75), Inches(1.45), width=Inches(6.0))
    set_notes(s2, "Speaker: Abrar Hameem Ifat (232-15-961). Explain why reactive vs scheduled maintenance fails in manufacturing, who uses the system, and walk briefly through the 7-stage architecture.")

    # ---------- SLIDE 3: RELATED WORK ----------
    s3 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s3, "Related Work & Research Gap Addressed", "Jubairul", 3, total_slides)

    tbl_shape = s3.shapes.add_table(5, 4, Inches(0.55), Inches(1.12), Inches(12.23), Inches(4.55))
    tbl = tbl_shape.table
    col_w = [2.35, 2.15, 3.85, 3.88]
    for ci, cw in enumerate(col_w):
        tbl.columns[ci].width = Inches(cw)
    rw_headers = ["Study (Authors, Year)", "Publication Venue", "Core Contribution", "How It Applies to Our Project"]
    rw_rows = [
        ["Matzka (2020)", "IEEE AI4I", "Published the AI4I 2020 milling dataset (10,000 cycles) & XAI concepts.", "Provides our benchmark dataset and motivates coupling scores with explanations."],
        ["Carvalho et al. (2019)", "Comput. & Ind. Eng.", "Surveyed ML algorithms used in industrial predictive maintenance.", "Guided our comparison of 11 models from six families on one test split."],
        ["Saito & Rehmsmeier (2015)", "PLOS ONE", "Showed PR-AUC reflects rare-class behavior better than ROC-AUC or Accuracy.", "Guided CV tuning and model selection using PR-AUC rather than accuracy."],
        ["Lundberg & Lee (2017)", "NeurIPS", "Introduced SHAP additive game-theoretic feature attributions.", "Used for global feature importance and per-machine explanations in Streamlit."],
    ]
    for ci, htxt in enumerate(rw_headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        r = add_run_text(p, htxt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12.5)
        r.font.bold = True
        r.font.color.rgb = WHITE
    for ri, rvals in enumerate(rw_rows, start=1):
        for ci, val in enumerate(rvals):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT_BG if ri % 2 == 1 else WHITE
            p = cell.text_frame.paragraphs[0]
            r = add_run_text(p, val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(11.8)
            r.font.bold = (ci == 0)
            r.font.color.rgb = NAVY if ci == 0 else SLATE

    gap_bar = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(5.88), Inches(12.23), Inches(0.85))
    gap_bar.fill.solid()
    gap_bar.fill.fore_color.rgb = RGBColor(0xEF, 0xF6, 0xFF)
    gap_bar.line.color.rgb = BLUE
    gp = gap_bar.text_frame.paragraphs[0]
    gp.alignment = PP_ALIGN.CENTER
    gr = add_run_text(
        gp,
        "Project Scope: Pre-Failure Physics Features  •  11-Model Comparison (6 Families)  •  PR-AUC Tuning  •  SHAP Explanations  •  Streamlit Cost-at-Risk Tool",
    )
    gr.font.name = "Times New Roman"
    gr.font.size = Pt(13.0)
    gr.font.bold = True
    gr.font.color.rgb = BLUE
    set_notes(s3, "Speaker: Abrar Hameem Ifat (232-15-961). Summarize the 4 peer-reviewed studies and explain how our pipeline addresses class imbalance, leakage, and explainability gaps, then hand over to Jubairul Hasan.")

    # ---------- SLIDE 4: DATASET & EDA ----------
    s4 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s4, "Dataset & Exploratory Data Analysis (UCI AI4I 2020)", "Jubairul", 4, total_slides)
    add_bullets(
        s4, 0.55, 1.1, 5.3, 5.6,
        [
            ("Scale & Quality:", f"{eda['rows']:,} cycles, {eda['columns']} raw columns, {eda['missing_values_total']} missing values, {eda['duplicate_rows']} duplicates."),
            ("Severe Imbalance:", f"{eda['normal_count']:,} normal (96.61%) vs {eda['failure_count']} failures (3.39%)."),
            ("Quality Tier Risk:", "Tier L = 3.92% failure rate, Tier M = 2.77%, Tier H = 2.09%."),
            ("Key Correlations:", "Torque (+0.19), Tool Strain (+0.19), Power (+0.18), Temp Diff (-0.11)."),
            ("IQR Outliers:", "Rotational Speed (4.18%) and Torque (0.69%) reflect genuine extreme operating regimes."),
        ],
        font_size=13.5,
    )
    s4.shapes.add_picture(str(EDA_PLOTS_DIR / "class_imbalance_and_modes.png"), Inches(5.95), Inches(1.08), width=Inches(6.8))
    s4.shapes.add_picture(str(EDA_PLOTS_DIR / "correlation_heatmap.png"), Inches(7.40), Inches(3.78), width=Inches(3.85))
    set_notes(s4, "Speaker: Jubairul Hasan (232-15-960). Highlight 0 missing values, 3.39% imbalance, and why Torque/Strain/Power/Temp Diff drive failure separation.")

    # ---------- SLIDE 5: DATA LEAKAGE STORY ----------
    s5 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s5, "Data Leakage Verification & Accuracy Paradox", "Abrar", 5, total_slides)
    add_bullets(
        s5, 0.55, 1.15, 5.2, 5.5,
        [
            ("Accuracy Paradox", "Predicting 'Normal (0)' always yields 96.60% Accuracy and 0.000 Recall, missing every failure."),
            ("Post-Failure Leakage", "Raw CSV contains 5 sub-failure flags (TWF, HDF, PWF, OSF, RNF) recorded after a failure occurs."),
            ("Leaked XGBoost Baseline", f"Keeping those 5 flags inflates accuracy to {leaked_m['accuracy']*100:.2f}% and ROC-AUC to {leaked_m['roc_auc']:.3f} ({leak['leaked_flag_importance_share']*100:.1f}% tree share on outcome flags)."),
            ("Leakage Guard", "validate_no_leakage() drops all 5 outcome flags plus UDI and Product ID before scaling inside CV folds."),
        ],
        font_size=13.8,
    )
    s5.shapes.add_picture(str(PLOTS_DIR / "leakage_comparison.png"), Inches(5.85), Inches(1.45), width=Inches(6.9))
    set_notes(s5, "Speaker: Jubairul Hasan (232-15-960). Emphasize dropping TWF/HDF/PWF/OSF/RNF prevents 99.80% leaked accuracy and forces genuine physics learning.")

    # ---------- SLIDE 6: PHYSICS FEATURE ENGINEERING ----------
    s6 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s6, "Domain-Physics Feature Engineering & Zero-Leakage Splits", "Abrar", 6, total_slides)
    add_bullets(
        s6, 0.6, 1.15, 6.2, 5.5,
        [
            ("Type_Quality (Ordinal):", "Encodes product quality tier L → 0, M → 1, H → 2."),
            ("Temp_Diff_K:", "Process temp [K] − Air temp [K]; governs Heat Dissipation Failure (HDF < 8.6 K)."),
            ("Mechanical_Power_W:", "Torque [Nm] × (2π × RPM / 60); governs Power Failure (PWF outside 3,500–9,000 W)."),
            ("Tool_Strain_Nm_min:", "Torque [Nm] × Tool wear [min]; governs Overstrain Failure (OSF > 11k–13k Nm·min)."),
            ("Stratified Splitting:", "80/20 stratified split (8,000 train / 2,000 unseen test) + 5-fold CV F1 threshold tuning."),
        ],
        font_size=14.0,
    )
    s6.shapes.add_picture(str(EDA_PLOTS_DIR / "feature_distributions.png"), Inches(6.9), Inches(1.55), width=Inches(5.9))
    set_notes(s6, "Speaker: Jubairul Hasan (232-15-960). Walk through the exact physical formulas engineered in src/features.py and how they map directly to machine failure modes.")

    # ---------- SLIDE 7: 11-MODEL BENCHMARK ----------
    s7 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s7, "Model Benchmark: 11 Algorithms Across 6 Families", "Jubairul", 7, total_slides)
    add_bullets(
        s7, 0.55, 1.15, 5.1, 5.5,
        [
            ("6 Algorithm Families:", "Linear (LogReg, SGD), Kernel (SVC-RBF), Neighbors (KNN), Bayesian (GaussianNB), Trees/Ensembles (DT, RF, ExtraTrees, HistGB, XGBoost), Neural Net (MLP)."),
            ("Imbalance Strategy:", f"class_weight='balanced' / scale_pos_weight={ds['scale_pos_weight']:.2f} + OOF PR-curve thresholding."),
            ("Top Test Performers:", "HistGradientBoosting (PR-AUC 0.893), XGBoost Tuned (0.892), Random Forest Tuned (0.885)."),
            ("Non-Linear Advantage:", "Linear & Naive Bayes models plateau at 0.41–0.44 PR-AUC because failure boundaries are non-linear."),
        ],
        font_size=13.5,
    )
    s7.shapes.add_picture(str(PLOTS_DIR / "model_comparison.png"), Inches(5.75), Inches(1.20), width=Inches(7.0))
    set_notes(s7, "Speaker: Jubairul Hasan (232-15-960). Compare the 6 families and explain why ensemble and tuned neural models outperform linear baselines on PR-AUC, then hand over to Lakshmi Kanta Roy.")

    # ---------- SLIDE 8: HYPERPARAMETER TUNING ----------
    s8 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s8, "Hyperparameter Tuning: Before vs After (5-Fold CV PR-AUC)", "Lakshmi", 8, total_slides)
    add_bullets(
        s8, 0.55, 1.15, 5.3, 5.5,
        [
            ("Search Strategy:", "5-fold Stratified RandomizedSearchCV optimizing average_precision strictly on training data."),
            ("MLP Neural Network:", "PR-AUC jumped 0.215 → 0.787 (+0.572), ROC-AUC 0.789 → 0.983, F1 0.212 → 0.735, Recall 0.132 → 0.794."),
            ("Random Forest:", "CV PR-AUC improved 0.886 → 0.897; Test PR-AUC improved 0.864 → 0.885 (ROC-AUC 0.961 → 0.973)."),
            ("XGBoost:", "CV PR-AUC improved 0.851 → 0.862; Test PR-AUC improved 0.888 → 0.892."),
        ],
        font_size=13.8,
    )
    s8.shapes.add_picture(str(PLOTS_DIR / "tuning_comparison.png"), Inches(5.95), Inches(1.55), width=Inches(6.8))
    set_notes(s8, "Speaker: Lakshmi Kanta Roy (232-15-980). Highlight the massive MLP Neural Network improvement (+0.572 PR-AUC) and Random Forest's top CV PR-AUC of 0.897.")

    # ---------- SLIDE 9: EVALUATION & SELECTION ----------
    s9 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s9, f"Final Selection: {best_name} (Unbiased CV Winner)", "Jubairul", 9, total_slides)
    add_bullets(
        s9, 0.55, 1.15, 4.9, 5.5,
        [
            ("No Test-Set Peeking:", f"Selected strictly by highest 5-fold CV PR-AUC ({best_cv['pr_auc']:.3f}) at threshold {best_m['threshold']:.3f}."),
            ("Held-Out Test Metrics:", f"PR-AUC = {best_m['pr_auc']:.3f}, ROC-AUC = {best_m['roc_auc']:.3f}, F1 = {best_m['f1']:.3f}, MCC = {best_m['mcc']:.3f}."),
            ("Confusion Matrix:", f"TP = {cm['tp']}, FN = {cm['fn']} ({best_m['recall']*100:.1f}% Recall); TN = {cm['tn']:,}, FP = {cm['fp']} ({best_m['precision']*100:.1f}% Precision)."),
            ("Operational Fit:", "High precision avoids technician alert fatigue while catching >82% of rare breakdowns."),
        ],
        font_size=13.5,
    )
    s9.shapes.add_picture(str(PLOTS_DIR / "roc_pr_curves.png"), Inches(5.55), Inches(1.08), width=Inches(7.2))
    s9.shapes.add_picture(str(PLOTS_DIR / "confusion_matrix.png"), Inches(7.25), Inches(4.15), width=Inches(3.30))
    set_notes(s9, "Speaker: Lakshmi Kanta Roy (232-15-980). Walk through the ROC/PR curves and confusion matrix (56 caught failures vs 5 false alarms out of 2,000 unseen machines).")

    # ---------- SLIDE 10: SHAP EXPLAINABILITY ----------
    s10 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s10, "SHAP Explainability: Global & Local Sensor Drivers", "Lakshmi", 10, total_slides)
    s10.shapes.add_picture(str(PLOTS_DIR / "shap_global_importance.png"), Inches(0.55), Inches(1.25), width=Inches(6.0))
    s10.shapes.add_picture(str(PLOTS_DIR / "local_shap_case_study.png"), Inches(6.70), Inches(1.30), width=Inches(6.05))
    add_bullets(
        s10, 0.65, 5.15, 12.0, 1.7,
        [
            ("Global Physics Alignment:", "Rotational Speed, Mechanical Power, Tool Wear, Torque, Temp Diff, and Tool Strain top fleet-wide SHAP importance."),
            ("Local Actionability (Machine L52031):", "Explains exactly why risk reached 58.3% ($6,708 Cost at Risk): low RPM (+0.253) and low Temp Diff (+0.178)."),
        ],
        font_size=13.5,
    )
    set_notes(s10, "Speaker: Lakshmi Kanta Roy (232-15-980). Explain how TreeExplainer turns black-box predictions into transparent engineering diagnostics for maintenance technicians.")

    # ---------- SLIDE 11: LIVE STREAMLIT APP ----------
    s11 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s11, "Live Industry Application: 4-Tab Streamlit Dashboard", "Lakshmi", 11, total_slides)
    s11.shapes.add_picture(str(SCREENSHOTS_DIR / "app_tab1_hazard.png"), Inches(1.05), Inches(1.10), height=Inches(4.25))
    s11.shapes.add_picture(str(SCREENSHOTS_DIR / "app_tab2_fleet.png"), Inches(7.45), Inches(1.10), height=Inches(4.25))
    add_bullets(
        s11, 0.65, 5.52, 12.0, 1.35,
        [
            ("Live Demo Cue (python -m streamlit run app.py):", "Contrast Healthy Nominal Run (0.0%, $0) vs HDF Hazard (100.0%, $11,496, HDF-COOL) → Fleet Screening (2,000 machines, $982,427 at risk, CSV export)."),
            ("4 Interactive Tabs:", "Tab 1 Live Diagnostics & SHAP  •  Tab 2 Fleet Batch Screening  •  Tab 3 Dataset & EDA Explorer  •  Tab 4 Benchmark, Tuning & Leakage Proof."),
        ],
        font_size=12.8,
    )
    set_notes(s11, "Speaker: Lakshmi Kanta Roy (232-15-980). REHEARSAL CUE: Switch to live terminal running `python -m streamlit run app.py`, apply Heat Dissipation Hazard preset, then show Fleet Batch Screening CSV export.")

    # ---------- SLIDE 12: BENEFITS, LIMITATIONS, CONTRIBUTIONS & AI USAGE ----------
    s12 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s12, "Benefits, Limitations, Team Contributions & AI Declaration", "Abrar", 12, total_slides)

    # Left card: Benefits & Limitations
    c_left = s12.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(1.12), Inches(5.85), Inches(4.55))
    c_left.fill.solid()
    c_left.fill.fore_color.rgb = LIGHT_BG
    c_left.line.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    add_bullets(
        s12, 0.75, 1.28, 5.45, 4.25,
        [
            ("Industry Benefits", "Drops leaked outcome flags and tunes PR-AUC to detect 82.4% of real breakdowns at 91.8% precision ($11,500 risk vs $450 check)."),
            ("Current Limitations", "AI4I 2020 provides quasi-static cycle snapshots rather than high-frequency vibration or acoustic waveforms."),
            ("Future Work", "Connect live OPC-UA/MQTT PLC telemetry, add Remaining Useful Life (RUL) survival modeling, and monitor sensor drift."),
        ],
        font_size=13.2,
    )

    # Right top table: Team Contributions (100%)
    t_contrib = s12.shapes.add_table(5, 3, Inches(6.65), Inches(1.12), Inches(6.13), Inches(2.45)).table
    for ci, cw in enumerate([2.15, 1.25, 2.73]):
        t_contrib.columns[ci].width = Inches(cw)
    for ci, htxt in enumerate(["Team Member", "ID / Share", "Key Ownership"]):
        cell = t_contrib.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        r = add_run_text(cell.text_frame.paragraphs[0], htxt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)
        r.font.bold = True
        r.font.color.rgb = WHITE
    c_rows = [
        ["Abrar Hameem Ifat", "232-15-961 (34%)", "Framing, Physics, Leakage, PM Advisor"],
        ["Jubairul Hasan", "232-15-960 (33%)", "Dataset, EDA, Pipelines, 11-Model Bench"],
        ["Lakshmi Kanta Roy", "232-15-980 (33%)", "Tuning, SHAP, Streamlit App, Tests"],
        ["Total Contribution", "100%", "Balanced 3-Member Team (Group 07)"],
    ]
    for ri, rvals in enumerate(c_rows, start=1):
        for ci, val in enumerate(rvals):
            cell = t_contrib.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xDB, 0xEA, 0xFE) if ri == 4 else (WHITE if ri % 2 == 1 else LIGHT_BG)
            r = add_run_text(cell.text_frame.paragraphs[0], val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(10.5)
            r.font.bold = (ri == 4 or ci == 0)
            r.font.color.rgb = NAVY if (ri == 4 or ci == 0) else SLATE

    # Right bottom box: AI Usage Declaration (< 25%)
    ai_box = s12.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.65), Inches(3.82), Inches(6.13), Inches(1.85))
    ai_box.fill.solid()
    ai_box.fill.fore_color.rgb = RGBColor(0xFF, 0xF7, 0xED)
    ai_box.line.color.rgb = ORANGE
    add_bullets(
        s12, 6.82, 3.92, 5.80, 1.65,
        [
            ("AI Usage Declaration (18% < 25% Limit)", "Gemini AI (11%: script/Streamlit layout boilerplate) + Gemini AI (7%: report/slide table formatting)."),
            ("Independent Student Work (82%)", "Dataset audit, leakage experiments, tuning, SHAP interpretation & live application testing."),
        ],
        font_size=12.0,
    )

    # Bottom Demo & Q&A Banner
    qa_bar = s12.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(5.88), Inches(12.23), Inches(0.85))
    qa_bar.fill.solid()
    qa_bar.fill.fore_color.rgb = NAVY
    qa_bar.line.fill.background()
    qp = qa_bar.text_frame.paragraphs[0]
    qp.alignment = PP_ALIGN.CENTER
    qr = add_run_text(qp, "Ready for Live Demo (python -m streamlit run app.py)  •  Thank You & Questions (Group 07)")
    qr.font.name = "Times New Roman"
    qr.font.size = Pt(14.0)
    qr.font.bold = True
    qr.font.color.rgb = WHITE
    set_notes(s12, "Speaker: Lakshmi Kanta Roy (232-15-980). Cover industry benefits, limitations, explicit 34%/33%/33% team contributions, and <25% (18%) Gemini AI usage declaration, then open live Streamlit Q&A.")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(PPTX_PATH))
    return PPTX_PATH


if __name__ == "__main__":
    out_pptx = build_presentation()
    print(f"Generated 12-slide presentation: {out_pptx}")
