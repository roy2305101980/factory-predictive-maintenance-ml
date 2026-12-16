"""Generate the 17-section Word (.docx) project report matching the final PDF."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor

from src.features import FEATURE_DISPLAY_NAMES
from src.report_generator import generate_supplementary_plots

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
EDA_PLOTS_DIR = ARTIFACTS_DIR / "eda"
SCREENSHOTS_DIR = ARTIFACTS_DIR / "screenshots"
ASSETS_DIR = ARTIFACTS_DIR / "assets"
REPORTS_DIR = ROOT_DIR / "reports"
DOCX_PATH = REPORTS_DIR / "Factory_Predictive_Maintenance_Report.docx"

NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BODY = RGBColor(0x1E, 0x29, 0x3B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_cell_shading(cell: Any, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell: Any, top: int = 75, bottom: int = 75, left: int = 100, right: int = 100) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table: Any, border_color: str = "CBD5E1") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f"""
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>
            <w:bottom w:val="single" w:sz="8" w:space="0" w:color="0F172A"/>
            <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>
            <w:left w:val="none"/>
            <w:right w:val="none"/>
            <w:insideV w:val="none"/>
        </w:tblBorders>
        """
    )
    tblPr.append(borders)


def mark_header_row(row: Any) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))


def prevent_row_split(row: Any) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def add_bottom_border(paragraph: Any, color_hex: str = "2563EB", sz: str = "12") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color_hex}"/></w:pBdr>'
    )
    pPr.append(pBdr)


def add_callout_box(doc: Document, title: str, text: str, fill_hex: str = "F8FAFC", accent_hex: str = "2563EB") -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.85)
    set_cell_shading(cell, fill_hex)
    set_cell_margins(cell, top=120, bottom=120, left=160, right=150)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f"""
            <w:tcBorders {nsdecls("w")}>
                <w:left w:val="single" w:sz="24" w:space="0" w:color="{accent_hex}"/>
                <w:top w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>
                <w:right w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>
                <w:bottom w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>
            </w:tcBorders>
            """
        )
    )
    prevent_row_split(tbl.rows[0])

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.18
    r_title = p.add_run(title)
    r_title.bold = True
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(10)
    r_title.font.color.rgb = NAVY

    r_body = p.add_run(text)
    r_body.font.name = "Times New Roman"
    r_body.font.size = Pt(10)
    r_body.font.color.rgb = BODY

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def add_field(run: Any, field_name: str) -> None:
    fld_begin = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> %s </w:instrText>' % (nsdecls("w"), field_name))
    fld_sep = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fld_end = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def add_h1(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(13)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    add_bottom_border(p, "2563EB", "12")
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(14.0)
    r.font.color.rgb = NAVY


def add_h2(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(12.0)
    r.font.color.rgb = BLUE


def add_body(doc: Document, text: str, bold_prefix: str = "") -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(5.5)
    p.paragraph_format.line_spacing = 1.16
    if bold_prefix:
        rp = p.add_run(bold_prefix)
        rp.bold = True
        rp.font.name = "Times New Roman"
        rp.font.size = Pt(12.0)
        rp.font.color.rgb = NAVY
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12.0)
    r.font.color.rgb = BODY


def add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.14
    if bold_prefix:
        rp = p.add_run(bold_prefix)
        rp.bold = True
        rp.font.name = "Times New Roman"
        rp.font.size = Pt(10.0)
        rp.font.color.rgb = NAVY
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.0)
    r.font.color.rgb = BODY


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.5) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(7)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(8.8)
    rc.font.color.rgb = MUTED


def add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    right_align_cols: set[int] | None = None,
    highlight_rows: dict[int, str] | None = None,
    font_size: float = 8.4,
) -> None:
    right_cols = right_align_cols or set()
    highlights = highlight_rows or {}

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    hdr_row = tbl.rows[0]
    mark_header_row(hdr_row)
    for col_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[col_idx]
        cell.width = Inches(col_widths[col_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "0F172A")
        set_cell_margins(cell, top=80, bottom=80, left=75, right=75)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        if col_idx in right_cols:
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = p.add_run(h_text)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.color.rgb = WHITE

    for row_idx, row_vals in enumerate(rows):
        row = tbl.rows[row_idx + 1]
        prevent_row_split(row)
        bg = highlights.get(row_idx)
        if bg is None and row_idx % 2 == 1:
            bg = "F8FAFC"
        for col_idx, val in enumerate(row_vals):
            cell = row.cells[col_idx]
            cell.width = Inches(col_widths[col_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if bg:
                set_cell_shading(cell, bg)
            set_cell_margins(cell, top=60, bottom=60, left=75, right=75)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            if col_idx in right_cols:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            r = p.add_run(val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.color.rgb = BODY
            if bg == "DBEAFE" or (col_idx == 0 and row_idx in highlights):
                r.bold = True

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def fill_template_cell(
    cell: Any,
    text: str,
    font_size: float = 11.5,
    bold: bool = False,
    align: WD_ALIGN_PARAGRAPH | None = None,
) -> None:
    """Populate a pre-styled template cell in Times New Roman cleanly."""
    p = cell.paragraphs[0]
    p.text = ""
    if align is not None:
        p.alignment = align
    r = p.add_run(text)
    r.bold = bold
    r.font.name = "Times New Roman"
    r.font.size = Pt(font_size)


def build_docx_report() -> Path:
    """Build the 17-section Word (.docx) report starting from the official DIU rubric top sheet."""
    with open(ARTIFACTS_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        eda = json.load(f)
    with open(ARTIFACTS_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    case_study = generate_supplementary_plots(metrics)

    ds = metrics["dataset"]
    naive = metrics["naive_majority_baseline"]
    leak = metrics["leakage_experiment"]
    leaked_m = leak["leaked_model_test_metrics"]
    best_name = metrics["best_model_name"]
    best_m = metrics["models"][best_name]["test_metrics_tuned"]
    best_cv = metrics["models"][best_name]["cv_oof_metrics"]
    cm = best_m["confusion_matrix"]

    template_path = ASSETS_DIR / "Assignment_Top_Sheet_Template.docx"
    doc = Document(str(template_path))
    for tp in doc.paragraphs:
        for tr in tp.runs:
            tr.font.name = "Times New Roman"
    for ttbl in doc.tables:
        for trow in ttbl.rows:
            for tcell in trow.cells:
                for tp in tcell.paragraphs:
                    for tr in tp.runs:
                        tr.font.name = "Times New Roman"

    # Populate Table 0: Course Code / Title / Semester / Section / Topic
    t0 = doc.tables[0]
    fill_template_cell(t0.cell(0, 0), "Course Code: CSE431", font_size=11.5)
    fill_template_cell(t0.cell(0, 1), "Course Title: Machine Learning", font_size=11.5)
    fill_template_cell(t0.cell(1, 0), "Semester: Fall 2026", font_size=11.5)
    fill_template_cell(t0.cell(1, 1), "Section: 65_D (Group 07)", font_size=11.5)
    fill_template_cell(
        t0.cell(2, 0),
        "Topic/Title: Factory Machine Predictive Maintenance System",
        font_size=11.0,
    )
    row_date = t0.add_row()
    for ci, dtxt in enumerate(("Industry Domain: Manufacturing", "Submission Date: 11/12/2026")):
        dcell = row_date.cells[ci]
        dcell.width = Inches(3.33)
        set_cell_shading(dcell, "DBE5F1")
        fill_template_cell(dcell, dtxt, font_size=11.0)
    # Trim oversized blank spacer above signature so the extra date row fits cleanly on Page 1
    if len(doc.paragraphs) > 13:
        for sp_p in (doc.paragraphs[9], doc.paragraphs[13]):
            if not sp_p.text.strip():
                sp_p.paragraph_format.space_before = Pt(0)
                sp_p.paragraph_format.space_after = Pt(2)
                for sp_r in sp_p.runs:
                    sp_r.font.size = Pt(6)

    # Populate Table 1: Submitted To
    t1 = doc.tables[1]
    fill_template_cell(t1.cell(1, 1), "Md. Shahriar Shakil", font_size=11.5)
    fill_template_cell(t1.cell(2, 1), "Lecturer (Senior Scale), Dept. of CSE, Daffodil International University", font_size=10.5)

    # Populate Table 2: Submitted By (rows 2..4 = SL 1..3; rows 5..6 stay blank)
    t2 = doc.tables[2]
    members_top = [
        ("232-15-961", "Abrar Hameem Ifat"),
        ("232-15-960", "Jubairul Hasan"),
        ("232-15-980", "Lakshmi Kanta Roy"),
    ]
    for offset, (sid, sname) in enumerate(members_top):
        row_idx = 2 + offset
        fill_template_cell(t2.cell(row_idx, 1), sid, font_size=11.0, align=WD_ALIGN_PARAGRAPH.CENTER)
        fill_template_cell(t2.cell(row_idx, 2), sname, font_size=10.5 if len(sname) > 25 else 11.0)

    # Populate Table 3: Student IDs in the rubric grading grid (marks left blank for instructor)
    t3 = doc.tables[3]
    for offset, (sid, _) in enumerate(members_top):
        fill_template_cell(t3.cell(2 + offset, 1), sid, font_size=10.0, align=WD_ALIGN_PARAGRAPH.CENTER)

    # Start main report content on Page 2 in a new section with clean margins & headers
    section = doc.add_section(WD_SECTION.NEW_PAGE)
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Mm(18)
    section.bottom_margin = Mm(18)
    section.left_margin = Mm(18)
    section.right_margin = Mm(18)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12.0)
    normal_style.font.color.rgb = BODY

    hdr = section.header
    hdr.is_linked_to_previous = False
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run("CSE431 (65_D)  |  Group 07  |  Factory Machine Predictive Maintenance System")
    hr.font.name = "Times New Roman"
    hr.font.size = Pt(8.5)
    hr.font.color.rgb = MUTED
    add_bottom_border(hp, "CBD5E1", "4")

    ftr = section.footer
    ftr.is_linked_to_previous = False
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fr1 = fp.add_run("IDs: 232-15-961 | 232-15-960 | 232-15-980          Page ")
    fr1.font.name = "Times New Roman"
    fr1.font.size = Pt(8.5)
    fr1.font.color.rgb = MUTED
    r_pg = fp.add_run()
    r_pg.font.name = "Times New Roman"
    r_pg.font.size = Pt(8.5)
    r_pg.font.bold = True
    r_pg.font.color.rgb = NAVY
    add_field(r_pg, "PAGE")
    fr2 = fp.add_run(" of ")
    fr2.font.name = "Times New Roman"
    fr2.font.size = Pt(8.5)
    fr2.font.color.rgb = MUTED
    r_num = fp.add_run()
    r_num.font.name = "Times New Roman"
    r_num.font.size = Pt(8.5)
    r_num.font.bold = True
    r_num.font.color.rgb = NAVY
    add_field(r_num, "NUMPAGES")

    # ================= SECTIONS 2-4 =================
    add_h1(doc, "2. Abstract")
    add_body(
        doc,
        f"This report describes a machine learning system developed to predict industrial machine failures before breakdowns occur, "
        f"using the UCI AI4I 2020 Predictive Maintenance dataset ({ds['rows']:,} production cycles, 14 attributes, and a "
        f"{ds['failure_rate']*100:.2f}% failure rate). During exploratory analysis, we verified that five post-failure indicator "
        f"columns in the raw dataset (TWF, HDF, PWF, OSF, RNF) directly reveal the target label and push XGBoost accuracy "
        f"artificially to {leaked_m['accuracy']*100:.2f}% when included. Removing those leaked columns along with identifier fields "
        f"ensures that models learn strictly from pre-failure sensor readings and four engineered mechanical and thermal features "
        f"(Type_Quality, Temp_Diff_K, Mechanical_Power_W, and Tool_Strain_Nm_min).",
    )
    add_body(
        doc,
        f"We trained and compared 11 baseline models across six algorithm families and tuned XGBoost, Random Forest, and an MLP "
        f"Neural Network using 5-fold stratified RandomizedSearchCV optimizing Precision-Recall AUC (PR-AUC). On 5-fold "
        f"cross-validation, {best_name} ranked highest ({best_cv['pr_auc']:.3f} CV PR-AUC) and achieved {best_m['pr_auc']:.3f} PR-AUC, "
        f"{best_m['roc_auc']:.3f} ROC-AUC, {best_m['f1']:.3f} F1-score, {best_m['recall']*100:.1f}% Recall, and "
        f"{best_m['precision']*100:.1f}% Precision on the 2,000-cycle test set. We integrated SHAP explanations, downtime cost "
        f"estimates, and maintenance action rules into a four-tab Streamlit dashboard so plant engineers can inspect individual "
        f"machines or screen entire fleets in real time.",
    )

    add_h1(doc, "3. Industry Background and Problem Statement")
    add_body(
        doc,
        "Manufacturing plants rely on CNC milling machines and rotating production assets that operate continuously under thermal "
        "and mechanical loads. When a spindle motor overheats, torque exceeds safe operating limits, or a cutting tool wears past "
        "threshold, an unexpected breakdown stops production and damages workpieces. Under reactive maintenance, a single unplanned "
        "stoppage creates downtime losses and emergency repair bills (modeled here at $11,500 per failure). On the other hand, "
        "fixed calendar maintenance replaces components too early, which increases spare-part and labor expenses.",
    )
    add_body(
        doc,
        "The problem addressed in this project is to estimate failure probability prior to breakdown using only live operational "
        "sensor telemetry (ambient air temperature, process temperature, rotational speed, torque, cumulative tool wear, and "
        "machine quality tier) despite strong class imbalance (96.61% normal vs. 3.39% failure). Instead of reporting a binary "
        "alert alone, the system must also explain which sensor readings drove the score and translate failure risk into "
        "practical maintenance actions and estimated downtime cost.",
    )
    add_body(
        doc,
        f"Three groups of factory personnel benefit from this tool. Plant reliability engineers use the single-machine diagnostic "
        f"screen to verify warning thresholds and review local SHAP contributions. Maintenance technicians receive clear subsystem "
        f"work-order codes (such as HDF-COOL for cooling faults or TWF-TOOL for worn tooling) so they know which part to inspect "
        f"first. Shift supervisors and operations managers use the fleet screening view and expected cost-at-risk figures to "
        f"schedule preventive checks (costing around $450) during planned line changeovers rather than absorbing emergency "
        f"downtime costs. On the unseen 2,000-cycle test split, the selected model detects {cm['tp']} out of {cm['tp']+cm['fn']} "
        f"failures ({best_m['recall']*100:.1f}% Recall) with only {cm['fp']} false alarms across {cm['tn']+cm['fp']:,} normal cycles.",
    )

    add_h1(doc, "4. Related Work")
    add_body(doc, "Our implementation draws on four established studies in industrial predictive maintenance, imbalanced classification, and model explainability:")
    add_styled_table(
        doc,
        headers=["Study (Authors, Year)", "Venue", "Core Contribution", "How It Applies to This Project"],
        rows=[
            ["Matzka (2020) [1]", "IEEE AI4I", "Published the AI4I 2020 milling dataset and demonstrated interpretable maintenance interfaces.", "Supplies the benchmark dataset and motivates pairing predictions with clear explanations."],
            ["Carvalho et al. (2019) [2]", "Comput. & Ind. Eng.", "Reviewed ML algorithms (Random Forest, SVM, ANN, boosting) across industrial maintenance studies.", "Guided our choice to compare 11 models from six algorithm families on a common split."],
            ["Saito & Rehmsmeier (2015) [3]", "PLOS ONE", "Showed that PR-AUC reflects minority-class performance much better than ROC-AUC or Accuracy.", "Led us to tune and select our final model by 5-fold PR-AUC rather than accuracy."],
            ["Lundberg & Lee (2017) [4]", "NeurIPS", "Introduced SHAP values for consistent local and global feature attributions.", "Used to rank global sensor importance and explain individual machine warnings in Streamlit."],
        ],
        col_widths=[1.30, 1.00, 2.25, 2.30],
        font_size=8.2,
    )

    doc.add_page_break()

    # ================= SECTION 5, 6 & 7 =================
    add_h1(doc, "5. Proposed Solution and System Architecture")
    add_body(
        doc,
        "Figure 1 shows the seven stages of our software pipeline across src/ and app.py. Raw telemetry first passes through a "
        "schema and leakage validation module before physics-based features are computed. Data is then split with stratification "
        "and scaled inside scikit-learn pipelines to prevent preprocessing leakage during cross-validation. After model selection "
        "and hyperparameter tuning, the best Random Forest model is paired with SHAP TreeExplainer, cost-at-risk calculations, "
        "and deterministic maintenance rules inside a Streamlit web application.",
    )
    add_figure(doc, PLOTS_DIR / "system_architecture.png", "Figure 1: Modular seven-stage pipeline architecture implemented across src/ and app.py.", width_in=6.5)

    add_h1(doc, "6. Dataset Description")
    add_body(
        doc,
        f"We used the UCI AI4I 2020 Predictive Maintenance Dataset (Dataset ID 601) [5], which records {eda['rows']:,} synthetic "
        f"production cycles across {eda['columns']} columns with {eda['missing_values_total']} missing values and "
        f"{eda['duplicate_rows']} duplicate rows. Six pre-failure operational columns describe machine state: product quality tier "
        f"(Type), Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], and Tool wear [min]. Overall, "
        f"{eda['failure_count']} cycles ({eda['failure_rate_pct']:.2f}%) experienced Machine failure, while {eda['normal_count']:,} "
        f"cycles (96.61%) ran normally.",
    )
    add_styled_table(
        doc,
        headers=["Product Quality Tier", "Total Cycles", "Failures", "Failure Rate"],
        rows=[
            [f"Tier {t}", f"{eda['type_failure_rates'][t]['total_units']:,}", str(eda["type_failure_rates"][t]["failures"]), f"{eda['type_failure_rates'][t]['failure_rate_pct']:.2f}%"]
            for t in ("L", "M", "H")
        ],
        col_widths=[2.0, 1.6, 1.6, 1.65],
        right_align_cols={1, 2, 3},
        font_size=8.8,
    )
    add_figure(doc, EDA_PLOTS_DIR / "class_imbalance_and_modes.png", "Figure 2: Class imbalance (3.39% failures) and the five post-failure indicator columns excluded from modeling.", width_in=6.4)

    add_h1(doc, "7. Exploratory Data Analysis")
    add_body(
        doc,
        "Exploratory histograms, boxplots, interquartile-range (IQR) statistics, and correlation analysis (Figures 3 to 5) show "
        "that failing cycles cluster around specific physical stress zones: high torque, extended tool wear, mechanical power "
        "outside normal operating bounds (3,500 to 9,000 W), and small temperature differentials between process and ambient air. "
        "Note that the 4.18% IQR outliers in rotational speed and 0.69% outliers in torque represent real overload or overspeed "
        "events rather than sensor errors, so we kept them in the data rather than clipping or deleting failing examples.",
    )
    add_figure(doc, EDA_PLOTS_DIR / "feature_distributions.png", "Figure 3: Feature distributions comparing Normal and Failure cycles across raw sensors and engineered variables.", width_in=6.4)
    add_figure(doc, EDA_PLOTS_DIR / "outlier_boxplots.png", "Figure 4: Boxplot summary highlighting interquartile spread and outlier regions across numeric features.", width_in=6.4)

    iqr_rows = [
        [r["feature"], f"{r['min']:,.1f}", f"{r['q1']:,.1f}", f"{r['median']:,.1f}", f"{r['q3']:,.1f}", f"{r['max']:,.1f}", f"{r['iqr']:,.1f}", f"{r['outlier_count']} ({r['outlier_pct']:.2f}%)"]
        for r in eda["iqr_outliers"]
    ]
    add_styled_table(
        doc,
        headers=["Feature", "Min", "Q1", "Median", "Q3", "Max", "IQR", "IQR Outliers"],
        rows=iqr_rows,
        col_widths=[1.65, 0.65, 0.65, 0.70, 0.65, 0.70, 0.70, 1.15],
        right_align_cols={1, 2, 3, 4, 5, 6, 7},
        font_size=8.1,
    )
    add_figure(doc, EDA_PLOTS_DIR / "correlation_heatmap.png", "Figure 5: Pearson correlation matrix relating sensors, engineered features, and Machine failure.", width_in=5.0)

    doc.add_page_break()

    # ================= SECTIONS 8-13 =================
    add_h1(doc, "8. Data Preprocessing and Feature Engineering")
    add_body(
        doc,
        "In src/features.py, we transform the raw sensor columns into nine modeling inputs without introducing future "
        "information. Quality tier Type is mapped ordinally (L=0, M=1, H=2). Three physics-grounded features capture underlying "
        "failure mechanisms: thermal differential Temp_Diff_K = Process temperature - Air temperature (linked to heat dissipation "
        "failures below 8.6 K), mechanical power Mechanical_Power_W = Torque × (2π·RPM/60) (linked to power limits below 3,500 W "
        "and above 9,000 W), and cumulative strain Tool_Strain_Nm_min = Torque × Tool wear (linked to overstrain above 11,000 to "
        "13,000 Nm·min). The dataset is divided into a stratified 80/20 split (8,000 training and 2,000 test rows), and "
        "StandardScaler is fitted strictly inside cross-validation pipeline folds.",
    )
    add_callout_box(
        doc,
        "Data Leakage Verification: ",
        (
            f"In an ablation test keeping the five post-failure indicator columns (TWF, HDF, PWF, OSF, RNF), XGBoost achieves "
            f"{leaked_m['accuracy']*100:.2f}% Accuracy, {leaked_m['roc_auc']:.3f} ROC-AUC, and {leaked_m['f1']:.3f} F1-score, "
            f"because {leak['leaked_flag_importance_share']*100:.1f}% of its feature importance comes directly from those outcome flags. "
            f"Because those flags are only known after failure inspection, validate_no_leakage() asserts that all five indicators "
            f"along with UDI and Product ID are dropped before any model sees the data."
        ),
        fill_hex="FFF7ED",
        accent_hex="EA580C",
    )
    add_figure(doc, PLOTS_DIR / "leakage_comparison.png", "Figure 6: Performance comparison across the majority-class baseline, leaked XGBoost, and clean Random Forest (Tuned).", width_in=6.4)

    add_h1(doc, "9. Model Development and Experimental Setup")
    add_body(
        doc,
        f"To ensure broad coverage across modeling paradigms, we evaluated 11 baseline classifiers spanning six distinct algorithm "
        f"families: Linear Models (Logistic Regression, SGD Logistic), Kernel Methods (SVC with RBF kernel), Instance-Based "
        f"(k-Nearest Neighbors), Probabilistic (Gaussian Naive Bayes), Tree and Ensemble Models (Decision Tree, Random Forest, "
        f"Extra Trees, HistGradientBoosting, XGBoost), and Neural Networks (MLPClassifier), alongside three tuned variants. Class "
        f"imbalance was handled using balanced class weights and scale_pos_weight = {ds['scale_pos_weight']:.2f}, with decision "
        f"thresholds calibrated on 5-fold out-of-fold Precision-Recall curves to maximize F1 on training data alone.",
    )

    add_h1(doc, "10. Hyperparameter Tuning")
    add_body(
        doc,
        "We applied 5-fold stratified RandomizedSearchCV optimizing average_precision strictly on the 8,000 training rows for "
        "XGBoost, Random Forest, and the MLP Neural Network. Tuning depth, learning rate, sampling ratios, and neural hidden layer "
        "regularization produced measurable gains across all three models (Table 4 and Figure 7), most notably raising the MLP "
        "Neural Network's test PR-AUC from 0.215 to 0.787.",
    )
    tune_rows = []
    for m_name, t_info in metrics["tuning_comparison"].items():
        b, a = t_info["before_test_metrics"], t_info["after_test_metrics"]
        tune_rows.append([
            m_name,
            f"{t_info['before_cv_pr_auc']:.3f} → {t_info['after_cv_pr_auc']:.3f}",
            f"{b['pr_auc']:.3f} → {a['pr_auc']:.3f}",
            f"{b['roc_auc']:.3f} → {a['roc_auc']:.3f}",
            f"{b['f1']:.3f} → {a['f1']:.3f}",
            f"{b['recall']:.3f} → {a['recall']:.3f}",
            ", ".join(f"{k}={v}" for k, v in t_info["best_params"].items()),
        ])
    add_styled_table(
        doc,
        headers=["Model", "CV PR-AUC", "Test PR-AUC", "Test ROC-AUC", "Test F1", "Test Recall", "Optimal Hyperparameters"],
        rows=tune_rows,
        col_widths=[1.05, 0.85, 0.85, 0.88, 0.80, 0.82, 1.60],
        right_align_cols={1, 2, 3, 4, 5},
        font_size=7.7,
    )
    add_figure(doc, PLOTS_DIR / "tuning_comparison.png", "Figure 7: Test performance before and after hyperparameter optimization for XGBoost, Random Forest, and MLP Neural Network.", width_in=6.3)

    add_h1(doc, "11. Experimental Results and Model Comparison")
    add_body(
        doc,
        f"To avoid selecting a model based on test-set variance, final model choice was decided strictly by 5-fold cross-validated "
        f"PR-AUC on the training split. {best_name} achieved the top CV PR-AUC ({best_cv['pr_auc']:.3f}) at calibrated threshold "
        f"{best_m['threshold']:.3f}. Evaluated once on the 2,000 unseen test cycles, it reached {best_m['pr_auc']:.3f} PR-AUC, "
        f"{best_m['roc_auc']:.3f} ROC-AUC, {best_m['f1']:.3f} F1-score, {best_m['recall']*100:.1f}% Recall, "
        f"{best_m['precision']*100:.1f}% Precision, and {best_m['mcc']:.3f} MCC, correctly identifying {cm['tp']} out of "
        f"{cm['tp']+cm['fn']} failures with {cm['fp']} false positives (TN={cm['tn']:,}, FP={cm['fp']}, FN={cm['fn']}, "
        f"TP={cm['tp']}). Non-linear tree ensembles outperformed linear models and Naive Bayes (0.41 to 0.44 PR-AUC) because "
        f"mechanical power and overstrain boundaries form non-linear interactions.",
    )
    bench_rows: list[list[str]] = [
        ["Naive Majority (Always 0)", "Dummy Baseline", "0.500", f"{naive['pr_auc']:.3f}", f"{naive['roc_auc']:.3f}", f"{naive['f1']:.3f}", f"{naive['recall']:.3f}", f"{naive['precision']:.3f}", f"{naive['mcc']:.3f}", f"{naive['accuracy']:.3f}"],
        ["Leaked XGBoost (5 Flags In)", "Leakage Demo", "0.500", f"{leaked_m['pr_auc']:.3f}", f"{leaked_m['roc_auc']:.3f}", f"{leaked_m['f1']:.3f}", f"{leaked_m['recall']:.3f}", f"{leaked_m['precision']:.3f}", f"{leaked_m['mcc']:.3f}", f"{leaked_m['accuracy']:.3f}"],
    ]
    highlight_map: dict[int, str] = {0: "F1F5F9", 1: "FFEDD5"}
    for m_name, info in sorted(metrics["models"].items(), key=lambda kv: kv[1]["test_metrics_tuned"]["pr_auc"], reverse=True):
        tm = info["test_metrics_tuned"]
        idx = len(bench_rows)
        is_best = m_name == best_name
        if is_best:
            highlight_map[idx] = "DBEAFE"
        bench_rows.append([
            f"{m_name}{' [Selected]' if is_best else ''}", info["family"], f"{tm['threshold']:.3f}",
            f"{tm['pr_auc']:.3f}", f"{tm['roc_auc']:.3f}", f"{tm['f1']:.3f}", f"{tm['recall']:.3f}",
            f"{tm['precision']:.3f}", f"{tm['mcc']:.3f}", f"{tm['accuracy']:.3f}",
        ])
    add_styled_table(
        doc,
        headers=["Model", "Algorithm Family", "Thresh", "PR-AUC", "ROC-AUC", "F1", "Recall", "Prec", "MCC", "Acc"],
        rows=bench_rows,
        col_widths=[1.48, 1.37, 0.50, 0.52, 0.55, 0.45, 0.50, 0.48, 0.50, 0.50],
        right_align_cols={2, 3, 4, 5, 6, 7, 8, 9},
        highlight_rows=highlight_map,
        font_size=7.7,
    )
    add_figure(doc, PLOTS_DIR / "model_comparison.png", "Figure 8: Comparison of all leakage-free models on the 2,000-cycle test set, ranked by PR-AUC.", width_in=6.4)
    add_figure(doc, PLOTS_DIR / "roc_pr_curves.png", "Figure 9: ROC and Precision-Recall curves for the top five leakage-free models on the test set.", width_in=6.4)
    add_figure(doc, PLOTS_DIR / "confusion_matrix.png", "Figure 10: Confusion matrix for Random Forest (Tuned) showing 56 detected failures and 5 false positives.", width_in=4.3)

    add_h1(doc, "12. Explainability and Interpretation")
    add_body(
        doc,
        f"Global SHAP analysis via shap.TreeExplainer (Table 6 and Figure 11) confirms that the model relies on physically "
        f"meaningful operating variables: Rotational Speed [rpm], Mechanical Power [W], Tool Wear [min], Torque [Nm], Temp Diff [K], "
        f"and Tool Strain [Nm·min]. In the local diagnostic case study (Figure 12) on unseen test machine "
        f"{case_study['product_id']}, low rotational speed (+0.253) and compressed temperature differential (+0.178) push "
        f"predicted failure risk to {case_study['prob']*100:.1f}%, directly pointing technicians toward cooling and heat "
        f"dissipation checks.",
    )
    add_styled_table(
        doc,
        headers=["Engineered Feature / Sensor", "Mean |SHAP Value|"],
        rows=[[FEATURE_DISPLAY_NAMES.get(k, k), f"{v:.4f}"] for k, v in metrics["shap_global_importance"].items()],
        col_widths=[4.85, 2.0],
        right_align_cols={1},
        font_size=8.6,
    )
    add_figure(doc, PLOTS_DIR / "shap_global_importance.png", "Figure 11: Fleet-wide global SHAP feature importance ranking for Random Forest (Tuned).", width_in=6.0)
    add_figure(
        doc,
        PLOTS_DIR / "local_shap_case_study.png",
        f"Figure 12: Local SHAP explanation for unseen test machine {case_study['product_id']} (Type {case_study['type']}, Air={case_study['air_temp']} K, Process={case_study['process_temp']} K, {case_study['rpm']} rpm, {case_study['torque']} Nm, Wear={case_study['tool_wear']} min).",
        width_in=6.3,
    )

    add_h1(doc, "13. Working Application and Industry Relevance")
    add_body(
        doc,
        "In src/maintenance_advisor.py, predicted failure probabilities are converted into monetary risk estimates using "
        "Expected Cost at Risk = P(Failure) × (Downtime Hours × Hourly Loss + Emergency Parts), defaulting to $11,500 per "
        "unplanned failure compared to $450 for scheduled maintenance. Deterministic engineering rules inspect the operating "
        "values and SHAP drivers to generate concrete work orders: HDF-COOL (cooling and heat dissipation), PWF-DRIVE (drive "
        "power outside 3,500 to 9,000 W), OSF-LOAD (tier-adjusted torque-wear overload), TWF-TOOL (tool wear at or above "
        "replacement threshold), and ML-INSPECT (general model anomaly).",
    )
    add_body(
        doc,
        "The Streamlit application (app.py) exposes four tabs for single-machine diagnostics, batch screening of all 2,000 test "
        "machines with CSV export, interactive dataset EDA, and model benchmark/leakage verification. All five unit tests in "
        "tests/test_pipeline.py and headless AppTest UI checks pass. Figures 13 to 16 show the live running dashboard.",
    )
    add_figure(doc, SCREENSHOTS_DIR / "app_tab1_hazard.png", "Figure 13: Live Streamlit Tab 1 under the Heat Dissipation Hazard preset showing 100.0% predicted risk, $11,496 Cost at Risk, local SHAP chart, and HDF-COOL action.", width_in=6.2)
    add_figure(doc, SCREENSHOTS_DIR / "app_tab1_healthy.png", "Figure 14: Live Streamlit Tab 1 under the Healthy Nominal Run preset showing 0.0% risk, $0 Cost at Risk, and Routine Monitoring status.", width_in=6.2)
    add_figure(doc, SCREENSHOTS_DIR / "app_tab2_fleet.png", "Figure 15: Live Streamlit Tab 2 (Fleet Batch Screening) summarizing 2,000 test machines, 61 flagged alerts, $982,427 total Cost at Risk, and CSV export.", width_in=6.2)
    add_figure(doc, SCREENSHOTS_DIR / "app_tab4_benchmark.png", "Figure 16: Live Streamlit Tab 4 showing baseline comparison metrics, target leakage verification, and tuning summary.", width_in=6.2)

    # ================= SECTIONS 14-17 =================
    add_h1(doc, "14. Discussion, Limitations & Future Work")
    add_body(
        doc,
        "Combining physical domain features (temperature difference, mechanical power, and tool strain) with PR-AUC tuning yields "
        "strong predictive performance without target leakage, identifying 82.4% of true machine failures at 91.8% precision. "
        "High precision is especially practical for maintenance crews because only 5 false alarms occurred across 1,932 normal "
        "cycles, minimizing unnecessary machine inspections.",
    )
    add_body(
        doc,
        "There are three main limitations to consider before shop-floor deployment. First, the UCI AI4I 2020 dataset represents "
        "synthetic quasi-static milling snapshots rather than raw high-frequency vibration or acoustic waveforms. Second, random "
        "failures (RNF) are non-deterministic by definition and cannot be isolated reliably from steady sensor states. Third, the "
        "financial parameters ($2,500 per hour downtime and $450 planned check) are configurable estimates that must be calibrated "
        "to a specific factory's cost accounting.",
    )
    add_body(
        doc,
        "In future iterations, we plan to connect the scoring pipeline to live PLC telemetry streams over OPC-UA or MQTT, extend "
        "binary failure classification into continuous Remaining Useful Life (RUL) regression, and add statistical drift detection "
        "to monitor shifts in ambient temperature or tooling wear behavior over time.",
    )

    add_h1(doc, "15. Individual Team Member Contributions (Total = 100%)")
    add_styled_table(
        doc,
        headers=["#", "Student Full Name", "Full Student ID", "Contribution (%)", "Verified Deliverables"],
        rows=[
            ["1", "Abrar Hameem Ifat", "232-15-961", "34%", "Industry problem framing, physics feature engineering and leakage guard (src/features.py), cost-at-risk advisor (src/maintenance_advisor.py), and report Sections 2, 3, 5, 8, 13, and 14."],
            ["2", "Jubairul Hasan (hasan2305101960@diu.edu.bd)", "232-15-960", "33%", "Dataset acquisition, EDA outlier and correlation plots (src/eda.py), scikit-learn pipeline setup, 11-model benchmark (src/train.py), and report Sections 4, 6, 7, 9, and 11."],
            ["3", "Lakshmi Kanta Roy", "232-15-980", "33%", "Three-model RandomizedSearchCV tuning, SHAP explainability (src/explain.py), Streamlit dashboard (app.py), unit tests (tests/test_pipeline.py), and report Sections 10, 12, 13, and 15 to 17."],
            ["", "Total Contribution", "", "100%", "Workload shared equally across all three members of Group 07."],
        ],
        col_widths=[0.35, 1.45, 0.95, 0.95, 3.15],
        right_align_cols={3},
        highlight_rows={3: "F1F5F9"},
        font_size=8.4,
    )

    add_h1(doc, "16. AI Usage Declaration (< 25%)")
    add_body(
        doc,
        "This project was designed, coded, tested, and interpreted independently by our three team members (82% human engineering work). "
        "Following course guidelines, Gemini AI assistance (estimated at 18%, below the 25% limit) was restricted to boilerplate "
        "drafting and document layout formatting as detailed below.",
    )
    add_styled_table(
        doc,
        headers=["AI Tool Used", "Purpose", "Affected Sections / Files", "Estimated Share"],
        rows=[
            ["Gemini AI", "Initial script structure suggestions, Streamlit layout boilerplate, and unit test template drafting.", "src/features.py, app.py, tests/test_pipeline.py (Sections 8, 13)", "11%"],
            ["Gemini AI", "HTML/CSS, Word, and PowerPoint table alignment and reference list formatting checks.", "Report and slide generation formatting only", "7%"],
            ["Student Team Work", "Problem selection, dataset verification, leakage ablation, model tuning, SHAP interpretation, and demo testing.", "Core experiments, analysis, and final text across Sections 1 to 17", "82% (Team)"],
            ["Total AI-Assisted Contribution", "", "Below 25% Policy Limit", "18% (< 25%)"],
        ],
        col_widths=[1.65, 2.30, 1.95, 0.95],
        right_align_cols={3},
        highlight_rows={3: "F1F5F9"},
        font_size=8.3,
    )

    add_h1(doc, "17. References")
    refs = [
        "[1] S. Matzka, 'Explainable Artificial Intelligence for Predictive Maintenance Applications,' 2020 Third International Conference on Artificial Intelligence for Industries (AI4I), IEEE, 2020, pp. 69–74.",
        "[2] T. P. Carvalho, F. A. A. de M. N. Soares, R. Vita, R. da P. Francisco, J. P. Basto, and S. G. S. Alcalá, 'A systematic literature review of machine learning methods applied to predictive maintenance,' Computers & Industrial Engineering, vol. 137, p. 106024, Nov. 2019, doi: 10.1016/j.cie.2019.106024.",
        "[3] T. Saito and M. Rehmsmeier, 'The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets,' PLOS ONE, vol. 10, no. 3, p. e0118432, 2015.",
        "[4] S. M. Lundberg and S.-I. Lee, 'A Unified Approach to Interpreting Model Predictions,' Advances in Neural Information Processing Systems (NeurIPS), vol. 30, 2017.",
        "[5] UCI Machine Learning Repository, 'AI4I 2020 Predictive Maintenance Dataset (Dataset ID: 601),' 2020.",
        "[6] F. Pedregosa et al., 'Scikit-learn: Machine Learning in Python,' Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
        "[7] T. Chen and C. Guestrin, 'XGBoost: A Scalable Tree Boosting System,' Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2016, pp. 785–794.",
    ]
    for ref in refs:
        p_ref = doc.add_paragraph()
        p_ref.paragraph_format.space_before = Pt(0)
        p_ref.paragraph_format.space_after = Pt(3)
        p_ref.paragraph_format.left_indent = Inches(0.25)
        p_ref.paragraph_format.first_line_indent = Inches(-0.25)
        rr = p_ref.add_run(ref)
        rr.font.name = "Times New Roman"
        rr.font.size = Pt(11.0)
        rr.font.color.rgb = BODY

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(str(DOCX_PATH))
    return DOCX_PATH


if __name__ == "__main__":
    out_docx = build_docx_report()
    print(f"Generated 17-section Word report: {out_docx}")
