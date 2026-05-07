"""
Table S5 (combined): Population classification LMM results.

Reads R outputs from data/r_stats/popclass/ and produces ONE combined DOCX
containing all 5 sub-tables:

    S5a: Pairwise state contrasts (primary bs1sd threshold, pooled)
    S5b: Estimated marginal means by state (primary threshold)
    S5c: state x stimulus type-III ANOVA
    S5d: Pairwise state contrasts by stimulus modality
    S5e: Robustness check — p95 threshold contrasts vs bs1sd

Underlying data lives in the R-output CSVs (data/r_stats/popclass/);
this script is a presentation layer that renders the supplementary table.

Inputs:  data/r_stats/popclass/popclass_lmm_contrasts.csv
         data/r_stats/popclass/popclass_lmm_emmeans.csv
         data/r_stats/popclass/popclass_anova_<metric>.csv
Output:  tables/table_s5_popclass.docx
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
R_DIR = REPO_ROOT / "data" / "r_stats" / "popclass"
TABLES_DIR = REPO_ROOT / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = TABLES_DIR / "table_s5_popclass.docx"

# ─── Constants ──────────────────────────────────────────────────────────────
METRICS = ["persister", "newcomer", "early_only", "ongoer"]
METRIC_LABELS = {
    "persister":  "Persister",
    "newcomer":   "Newcomer",
    "early_only": "Early-only",
    "ongoer":     "Ongoer",
}


# ─── Format helpers ─────────────────────────────────────────────────────────
def fmt_p(p):
    if pd.isna(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def fmt_star(p):
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def load_if_exists(path):
    if path.exists():
        return pd.read_csv(path)
    print(f"  Missing: {path.name}")
    return None


def _coerce(values):
    """First non-NA value across alternatives (for ANOVA col-name variation)."""
    for v in values:
        if pd.notna(v):
            return v
    return np.nan


# ─── Sub-table builders ─────────────────────────────────────────────────────
def build_s5a(contrasts):
    primary = contrasts[
        (contrasts["threshold"] == "bs1sd") &
        (~contrasts["model"].str.contains("by_stim")) &
        (~contrasts["model"].str.contains("p95"))
    ].copy()
    rows = [{
        "Population class": METRIC_LABELS.get(r["metric"], r["metric"]),
        "Contrast":         r["contrast"],
        "Estimate":         f"{r['estimate']:.4f}",
        "SE":               f"{r['SE']:.4f}",
        "df":               f"{r['df']:.1f}",
        "t":                f"{r['t.ratio']:.3f}",
        "P":                fmt_p(r["p.value"]),
        "Sig.":             r["star"],
    } for _, r in primary.iterrows()]
    return pd.DataFrame(rows)


def build_s5b(emmeans):
    primary = emmeans[
        (emmeans["threshold"] == "bs1sd") &
        (~emmeans["model"].str.contains("p95"))
    ].copy()
    rows = [{
        "Population class": METRIC_LABELS.get(r["metric"], r["metric"]),
        "State":            r["state"],
        "EMM":              f"{r['emmean']:.4f}",
        "SE":               f"{r['SE']:.4f}",
        "df":               f"{r['df']:.1f}",
        "95% CI lower":     f"{r['lower.CL']:.4f}",
        "95% CI upper":     f"{r['upper.CL']:.4f}",
    } for _, r in primary.iterrows()]
    return pd.DataFrame(rows)


def build_s5c(anova):
    rows = []
    for _, r in anova.iterrows():
        term = str(r.get("Term", "")).strip()
        if not term or "Intercept" in term:
            continue
        met = r.get("metric", "")
        p_raw = _coerce([r.get("Pr(>F)"), r.get("Pr..F.")])
        df1 = _coerce([r.get("NumDF"), r.get("Df")])
        df2 = r.get("DenDF", np.nan)
        f_val = _coerce([r.get("F value"), r.get("F.value")])
        rows.append({
            "Population class": METRIC_LABELS.get(met, met),
            "Term":             term,
            "df₁":              f"{df1:.0f}" if pd.notna(df1) else "—",
            "df₂":              f"{df2:.1f}" if pd.notna(df2) else "—",
            "F":                f"{f_val:.3f}" if pd.notna(f_val) else "—",
            "P":                fmt_p(p_raw),
            "Sig.":             fmt_star(p_raw),
        })
    return pd.DataFrame(rows)


def build_s5d(contrasts):
    by_stim = contrasts[
        (contrasts["threshold"] == "bs1sd") &
        (contrasts["model"].str.contains("by_stim"))
    ].copy()
    rows = [{
        "Population class": METRIC_LABELS.get(r["metric"], r["metric"]),
        "Stimulus":         r.get("stimulus", "—"),
        "Contrast":         r["contrast"],
        "Estimate":         f"{r['estimate']:.4f}",
        "SE":               f"{r['SE']:.4f}",
        "df":               f"{r['df']:.1f}",
        "t":                f"{r['t.ratio']:.3f}",
        "P":                fmt_p(r["p.value"]),
        "Sig.":             r["star"],
    } for _, r in by_stim.iterrows()]
    return pd.DataFrame(rows)


def build_s5e(contrasts):
    p95 = contrasts[
        (contrasts["threshold"] == "p95") &
        (~contrasts["model"].str.contains("by_stim"))
    ].copy()
    primary = contrasts[
        (contrasts["threshold"] == "bs1sd") &
        (~contrasts["model"].str.contains("by_stim")) &
        (~contrasts["model"].str.contains("p95"))
    ]
    primary_lookup = {(r["metric"], r["contrast"]): r["star"]
                      for _, r in primary.iterrows()}
    rows = [{
        "Population class": METRIC_LABELS.get(r["metric"], r["metric"]),
        "Contrast":         r["contrast"],
        "Estimate":         f"{r['estimate']:.4f}",
        "SE":               f"{r['SE']:.4f}",
        "t":                f"{r['t.ratio']:.3f}",
        "P":                fmt_p(r["p.value"]),
        "p95":              r["star"],
        "bs1sd":            primary_lookup.get((r["metric"], r["contrast"]), "—"),
    } for _, r in p95.iterrows()]
    return pd.DataFrame(rows)


# ─── DOCX section helper ────────────────────────────────────────────────────
def add_table_section(doc, table_df, title_bold, title_rest, footnote,
                      left_cols=None, group_col=None, italic_headers=None,
                      add_page_break_before=False):
    """Append one sub-table section (title + table + footnote) to an open doc."""
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    THIN = {"val": "single", "sz": "4", "color": "000000"}
    NONE_B = {"val": "nil"}
    if left_cols is None:
        left_cols = set()
    if italic_headers is None:
        italic_headers = set()

    def set_cell_border(cell, **edges):
        tc = cell._tc
        tcPr = tc.get_or_add_tcPr()
        tcBorders = OxmlElement("w:tcBorders")
        for edge, val in edges.items():
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), val.get("val", "single"))
            el.set(qn("w:sz"), val.get("sz", "4"))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), val.get("color", "000000"))
            tcBorders.append(el)
        tcPr.append(tcBorders)

    if add_page_break_before:
        p = doc.add_paragraph()
        p.add_run().add_break(WD_BREAK.PAGE)

    # Title
    title_p = doc.add_paragraph()
    r1 = title_p.add_run(title_bold)
    r1.bold = True
    r1.font.size = Pt(10)
    title_p.add_run(title_rest).font.size = Pt(10)
    title_p.paragraph_format.space_after = Pt(6)

    if table_df.empty:
        empty_p = doc.add_paragraph()
        empty_p.add_run("(no data available)").italic = True
        return

    ncols = len(table_df.columns)
    nrows = len(table_df) + 1
    doc_table = doc.add_table(rows=nrows, cols=ncols)
    doc_table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header
    for j, col_name in enumerate(table_df.columns):
        cell = doc_table.rows[0].cells[j]
        cell.text = ""
        run = cell.paragraphs[0].add_run(col_name)
        run.bold = True
        run.font.size = Pt(8)
        if col_name in italic_headers:
            run.italic = True
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Body — suppress repeated group_col labels
    prev_group = None
    for i, (_, row_data) in enumerate(table_df.iterrows()):
        for j, col_name in enumerate(table_df.columns):
            cell = doc_table.rows[i + 1].cells[j]
            val = str(row_data[col_name]) if pd.notna(row_data[col_name]) else ""
            if val == "nan":
                val = ""
            if group_col and col_name == group_col:
                if val == prev_group:
                    val = ""
                else:
                    prev_group = val
            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
                p.alignment = (
                    WD_ALIGN_PARAGRAPH.LEFT if col_name in left_cols
                    else WD_ALIGN_PARAGRAPH.CENTER
                )

    # Science-style horizontal rules
    for i, row in enumerate(doc_table.rows):
        for cell in row.cells:
            edges = {"left": NONE_B, "right": NONE_B}
            edges["top"] = THIN if i <= 1 else NONE_B
            edges["bottom"] = THIN if i == 0 or i == nrows - 1 else NONE_B
            set_cell_border(cell, **edges)

    # Thin rule between groups
    if group_col:
        prev_g = None
        for i, (_, row_data) in enumerate(table_df.iterrows()):
            cur_g = row_data[group_col]
            if prev_g is not None and cur_g != prev_g:
                for cell in doc_table.rows[i + 1].cells:
                    set_cell_border(cell, top=THIN)
            prev_g = cur_g

    # Footnote (italic)
    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(6)
    fn_run = fn.add_run(footnote)
    fn_run.font.size = Pt(7.5)
    fn_run.italic = True


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    print(f"Reading from: {R_DIR}")
    contrasts = load_if_exists(R_DIR / "popclass_lmm_contrasts.csv")
    emmeans = load_if_exists(R_DIR / "popclass_lmm_emmeans.csv")

    anova_chunks = []
    for met in METRICS:
        adf = load_if_exists(R_DIR / f"popclass_anova_{met}.csv")
        if adf is not None:
            anova_chunks.append(adf)
    anova = pd.concat(anova_chunks, ignore_index=True) if anova_chunks else None

    if contrasts is not None and "star" in contrasts.columns:
        contrasts["star"] = contrasts["star"].fillna("")

    try:
        from docx import Document
        from docx.shared import Inches, Pt
    except ImportError:
        print("python-docx not installed — run: pip install python-docx")
        return

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(8)

    section = doc.sections[0]
    section.page_width = Inches(11)
    section.page_height = Inches(8.5)
    section.left_margin = Inches(0.5)
    section.right_margin = Inches(0.5)

    common_left = {"Population class"}

    # ── S5a ────────────────────────────────────────────────────────────────
    if contrasts is not None:
        s5a = build_s5a(contrasts)
        add_table_section(
            doc, s5a,
            title_bold="Table S5a. ",
            title_rest=("Pairwise state contrasts for population classification "
                        "fractions (Holm-corrected)."),
            footnote=(
                "LMM: fraction ~ state + (1|subject) + (1|session) + (1|sep) + (1|region). "
                "Classification threshold: baseline + 1 SD (bs1sd). "
                "Persisters, neurons responsive in both wake and the test state. "
                "Newcomers, neurons responsive only in the test state. "
                "Early-only, neurons responsive only in wake. "
                "Ongoers, neurons active across states regardless of responsiveness. "
                "W, Wake; N, NREM; R, REM. "
                "*, P < 0.05; **, P < 0.01; ***, P < 0.001."
            ),
            left_cols=common_left | {"Contrast"},
            group_col="Population class",
            italic_headers={"P", "t"},
        )

    # ── S5b ────────────────────────────────────────────────────────────────
    if emmeans is not None:
        s5b = build_s5b(emmeans)
        add_table_section(
            doc, s5b,
            title_bold="Table S5b. ",
            title_rest=("Estimated marginal means for population classification "
                        "fractions by brain state."),
            footnote=(
                "EMM, estimated marginal mean fraction from the corresponding LMM "
                "(Table S5a). CI, 95% confidence interval. "
                "W, Wake; N, NREM; R, REM."
            ),
            left_cols=common_left | {"State"},
            group_col="Population class",
            add_page_break_before=True,
        )

    # ── S5c ────────────────────────────────────────────────────────────────
    if anova is not None and len(anova) > 0:
        s5c = build_s5c(anova)
        if len(s5c) > 0:
            add_table_section(
                doc, s5c,
                title_bold="Table S5c. ",
                title_rest=("Type III ANOVA for state x stimulus interaction on "
                            "population class fractions."),
                footnote=(
                    "LMM: fraction ~ state x stimulus + random effects (as in Table S5a). "
                    "df₁, numerator degrees of freedom. "
                    "df₂, Satterthwaite denominator degrees of freedom. "
                    "*, P < 0.05; **, P < 0.01; ***, P < 0.001."
                ),
                left_cols=common_left | {"Term"},
                group_col="Population class",
                italic_headers={"P", "F"},
                add_page_break_before=True,
            )

    # ── S5d ────────────────────────────────────────────────────────────────
    if contrasts is not None:
        s5d = build_s5d(contrasts)
        if len(s5d) > 0:
            add_table_section(
                doc, s5d,
                title_bold="Table S5d. ",
                title_rest=("Pairwise state contrasts for population class fractions "
                            "by stimulus modality (Holm-corrected)."),
                footnote=(
                    "Simple effects of state within each stimulus, from the "
                    "state x stimulus interaction model. "
                    "*, P < 0.05; **, P < 0.01; ***, P < 0.001."
                ),
                left_cols=common_left | {"Stimulus", "Contrast"},
                group_col="Population class",
                italic_headers={"P", "t"},
                add_page_break_before=True,
            )

    # ── S5e ────────────────────────────────────────────────────────────────
    if contrasts is not None:
        s5e = build_s5e(contrasts)
        if len(s5e) > 0:
            add_table_section(
                doc, s5e,
                title_bold="Table S5e. ",
                title_rest=("Robustness check: population class contrasts using the "
                            "95th-percentile threshold."),
                footnote=(
                    "Same LMM as Table S5a but with classification threshold set to "
                    "the 95th percentile of the baseline firing rate distribution (p95) "
                    "instead of baseline + 1 SD (bs1sd). The rightmost two columns "
                    "compare significance levels between thresholds; concordance "
                    "confirms results are not driven by threshold choice. "
                    "*, P < 0.05; **, P < 0.01; ***, P < 0.001; n.s., not significant."
                ),
                left_cols=common_left | {"Contrast"},
                group_col="Population class",
                italic_headers={"P", "t"},
                add_page_break_before=True,
            )

    doc.save(OUT_PATH)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()