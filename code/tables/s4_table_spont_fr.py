"""
Table S4: Region-level baseline firing-rate statistics (Fig S8).

Reads the LMM output from 4_spont_fr_lmm.R and formats it into a
publication-ready supplementary table (CSV + DOCX).

Per region per contrast (N-vs-W, R-vs-W, R-vs-N), reports:
    - log2-fold change in firing rate (state-of-interest minus reference)
    - Satterthwaite t-statistic, df, P, BH-FDR q across regions within contrast
    - Median firing rate (Hz) for each state, for interpretive context
    - Flag column noting low-firing-rate caveats (floor_flag) and reduced
      random-effects structure (intercepts-only fallback)

Inputs:
    data/r_stats/pvalues_figS8_fr_region.csv   (from 4_spont_fr_lmm.R)

Outputs:
    tables/table_s4_baseline_fr.csv
    tables/table_s4_baseline_fr.docx

Run after 4_spont_fr_lmm.R.
"""

from pathlib import Path

import pandas as pd

# ─── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
R_STATS_DIR = _cfg.R_STATS
TAB_DIR = _cfg.TAB_DIR

TABLE_NUM = "S4"

# Display labels for contrasts (CSV uses "N vs W" etc.)
CONTRAST_LABELS = {
    "N vs W": "N vs W",
    "R vs W": "R vs W",
    "R vs N": "R vs N",
}
# Display order in the table
CONTRAST_ORDER = ["N vs W", "R vs W", "R vs N"]

# Region-name fallbacks treated as missing (mirrors table_s2 filter)
INVALID_REGION_VALUES = {"", "nan", "na", "null", "none", "n/a"}

# Flag symbols (footnote keyed to these)
FLAG_FLOOR = "\u2020"   # †   low-FR contrast (floor_flag)
FLAG_REINT = "\u2021"   # ‡   intercepts-only RE fallback


# ─── Formatting ───────────────────────────────────────────────────────────
def fmt_p(p):
    if pd.isna(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def is_valid_region(x):
    if pd.isna(x):
        return False
    return str(x).strip().lower() not in INVALID_REGION_VALUES


def collect_flags(row):
    parts = []
    if bool(row.get("floor_flag", False)):
        parts.append(FLAG_FLOOR)
    # Anything that isn't the full "slopes" RE structure is a fallback
    re_struct = str(row.get("re_struct", "")).strip().lower()
    if re_struct and re_struct != "slopes":
        parts.append(FLAG_REINT)
    return "".join(parts)


# ─── Build display table ──────────────────────────────────────────────────
def build_table():
    path = R_STATS_DIR / "pvalues_figS8_fr_region.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run 4_spont_fr_lmm.R first."
        )
    df = pd.read_csv(path)

    # Drop NaN/empty region rows (defensive — mirrors table_s2)
    n_before = len(df)
    df = df[df["region"].map(is_valid_region)].copy()
    if (dropped := n_before - len(df)):
        print(f"⚠ Dropped {dropped} row(s) with NaN/empty region")

    df["stars"] = df["stars"].fillna("")
    print(f"Loaded {len(df)} rows × {df['region'].nunique()} regions × "
          f"{df['contrast'].nunique()} contrasts")

    rows = []
    for _, r in df.iterrows():
        contrast_disp = CONTRAST_LABELS.get(r["contrast"], r["contrast"])
        flags = collect_flags(r)
        rows.append({
            "Contrast":          contrast_disp,
            "Region":            r["region"],
            "n (subjects)":      int(r["n_subjects"]),
            "n (neurons)":       int(r["n_neurons"]),
            "Wake FR (Hz)":      f"{float(r['med_W']):.2f}",
            "NREM FR (Hz)":      f"{float(r['med_N']):.2f}",
            "REM FR (Hz)":       f"{float(r['med_R']):.2f}",
            "log\u2082 fold":    f"{float(r['log2_fold']):+.3f}",
            "SE":                f"{float(r['se']):.3f}",
            "t":                 f"{float(r['t']):.2f}",
            "df":                f"{float(r['df']):.1f}",
            "P":                 fmt_p(r["p_raw"]),
            "q (FDR)":           fmt_p(r["q_fdr"]),
            "Sig.":              str(r["stars"]).strip(),
            "Flags":             flags,
        })

    out = pd.DataFrame(rows)
    out["_csort"] = out["Contrast"].map(
        {c: i for i, c in enumerate(CONTRAST_ORDER)}
    )
    out["_qval"] = pd.to_numeric(
        out["q (FDR)"].replace({"<0.001": 0.0, "—": float("inf")}),
        errors="coerce",
    )
    out = (
        out.sort_values(["_csort", "_qval", "Region"])
           .drop(columns=["_csort", "_qval"])
           .reset_index(drop=True)
    )

    # Tallies for the footnote
    n_floor = int((df["floor_flag"] == True).sum())
    n_reint = int(((df["re_struct"].astype(str).str.strip().str.lower())
                   != "slopes").sum()) if "re_struct" in df.columns else 0
    # n_reint above is per-row; divide by n contrasts for per-region tally
    n_contrasts = max(df["contrast"].nunique(), 1)
    n_reint_regions = n_reint // n_contrasts if n_reint else 0

    return out, {"n_floor": n_floor, "n_reint_regions": n_reint_regions}


# ─── Save outputs ─────────────────────────────────────────────────────────
def save_csv(table, out_path):
    table.to_csv(out_path, index=False)
    print(f"✓ CSV saved: {out_path}")


def save_docx(table, meta, out_path):
    """Science-style DOCX: portrait, hairline borders only, italic t/P/q."""
    try:
        from docx import Document
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Inches, Pt
    except ImportError:
        print("⚠ python-docx not installed — DOCX not saved.")
        return

    THIN = {"val": "single", "sz": "4", "color": "000000"}
    NONE = {"val": "nil"}

    def set_cell_border(cell, **kwargs):
        tc = cell._tc
        tcPr = tc.get_or_add_tcPr()
        tcBorders = OxmlElement("w:tcBorders")
        for edge, val in kwargs.items():
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), val.get("val", "single"))
            el.set(qn("w:sz"), val.get("sz", "4"))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), val.get("color", "000000"))
            tcBorders.append(el)
        tcPr.append(tcBorders)

    italic_lead = {"t": "t", "df": "df", "P": "P", "q (FDR)": "q"}

    def write_header_cell(cell, text):
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if text in italic_lead:
            lead = italic_lead[text]
            r1 = p.add_run(lead)
            r1.bold = True
            r1.italic = True
            r1.font.size = Pt(8)
            rest = text[len(lead):]
            if rest:
                r2 = p.add_run(rest)
                r2.bold = True
                r2.font.size = Pt(8)
        else:
            r = p.add_run(text)
            r.bold = True
            r.font.size = Pt(8)

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(8)

    # Portrait
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.left_margin = Inches(0.5)
    section.right_margin = Inches(0.5)

    # Title
    title_p = doc.add_paragraph()
    tr = title_p.add_run(f"Table {TABLE_NUM}. ")
    tr.bold = True
    tr.font.size = Pt(10)
    title_p.add_run(
        "Region-level changes in baseline (pre-stimulus) firing rate across "
        "brain states (linear mixed-effects model on log\u2082 firing rate)."
    ).font.size = Pt(10)
    title_p.paragraph_format.space_after = Pt(6)

    # Table
    ncols = len(table.columns)
    nrows = len(table) + 1
    doc_table = doc.add_table(rows=nrows, cols=ncols)
    doc_table.alignment = WD_TABLE_ALIGNMENT.CENTER

    center_cols = {
        "n (subjects)", "n (neurons)",
        "Wake FR (Hz)", "NREM FR (Hz)", "REM FR (Hz)",
        "log\u2082 fold", "SE", "t", "df", "P", "q (FDR)", "Sig.", "Flags",
    }

    # Header
    for j, col_name in enumerate(table.columns):
        write_header_cell(doc_table.rows[0].cells[j], col_name)

    # Data rows (suppress repeated Contrast labels for visual grouping)
    prev_contrast = None
    for i, (_, row_data) in enumerate(table.iterrows()):
        for j, col_name in enumerate(table.columns):
            cell = doc_table.rows[i + 1].cells[j]
            val = str(row_data[col_name])
            if col_name == "Contrast":
                if val == prev_contrast:
                    val = ""
                else:
                    prev_contrast = val
            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
                p.alignment = (
                    WD_ALIGN_PARAGRAPH.CENTER if col_name in center_cols
                    else WD_ALIGN_PARAGRAPH.LEFT
                )

    # Borders: header rules + bottom
    for i, row in enumerate(doc_table.rows):
        for cell in row.cells:
            set_cell_border(
                cell,
                left=NONE, right=NONE,
                top=THIN if i <= 1 else NONE,
                bottom=THIN if (i == 0 or i == nrows - 1) else NONE,
            )

    # Thin rule between contrast groups
    prev_check = None
    for i, (_, row_data) in enumerate(table.iterrows()):
        cur = row_data["Contrast"]
        if prev_check is not None and cur and cur != prev_check:
            for cell in doc_table.rows[i + 1].cells:
                set_cell_border(cell, top=THIN)
        if cur:
            prev_check = cur

    # Footnote
    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(6)
    n_floor = meta.get("n_floor", 0)
    n_reint = meta.get("n_reint_regions", 0)
    footnote = (
        "Linear mixed-effects model fit per region on log\u2082-transformed "
        "pre-stimulus firing rate: log\u2082(FR) ~ state + (state | subject) + "
        "(1 | neuron_uid), bobyqa optimizer (lme4 with lmerTest), wake as the "
        "reference level. The by-subject random slope for state ensures that "
        "between-subject heterogeneity in the state effect contributes to the "
        "contrast standard error rather than being treated as residual neuron "
        "variability; the by-neuron random intercept ties each neuron's wake/"
        "NREM/REM rows together. When the maximal random-effects structure was "
        "singular or did not converge, the model fell back to "
        "(1 | subject) + (1 | neuron_uid); regions with this fallback are "
        f"marked '{FLAG_REINT}' in the Flags column (n = {n_reint} region(s)). "
        "Standard errors and degrees of freedom are computed by the "
        "Satterthwaite approximation; t and P are from "
        "lmerTest::contest1D on the corresponding linear contrast. log\u2082 "
        "fold is the contrast estimate on the log\u2082 firing-rate scale "
        "(test state minus reference). q is the Benjamini\u2013Hochberg "
        "FDR-corrected P-value across regions within each contrast "
        "(N-vs-W, R-vs-W, R-vs-N separately). Contrast: N vs W, NREM vs. "
        "wake; R vs W, REM vs. wake; R vs N, REM vs. NREM. *, q < 0.05; **, q < 0.01; "
        "***, q < 0.001; n.s., not significant. Contrasts in which either "
        "involved state had a region-level median firing rate \u22640.05 Hz "
        f"are flagged '{FLAG_FLOOR}' (n = {n_floor} contrast(s)); for these, "
        "the log\u2082 transform amplifies sampling noise and effect sizes "
        "should be interpreted with caution. Pre-stimulus firing rates were "
        "computed in a 1-s baseline window prior to each trial and averaged "
        "per neuron per state before model fitting; a floor of 0.01 Hz was "
        "applied before log\u2082 transformation."
    )
    r = fn.add_run(footnote)
    r.font.size = Pt(7.5)
    r.italic = True

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    print(f"✓ DOCX saved: {out_path}")


# ─── Main ─────────────────────────────────────────────────────────────────
def main():
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    table, meta = build_table()

    save_csv(table, TAB_DIR / "table_s4_spont_fr.csv")
    save_docx(table, meta, TAB_DIR / "table_s4_spont_fr.docx")

    print("\n" + "=" * 100)
    print(f"Table {TABLE_NUM} preview (significant rows only):")
    print("=" * 100)
    sig_only = table[table["Sig."].str.len() > 0]
    sig_only = sig_only[sig_only["Sig."].str.strip().str.lower() != "n.s."]
    with pd.option_context(
        "display.max_colwidth", 20,
        "display.width", 220,
        "display.max_rows", 80,
    ):
        print(sig_only.to_string(index=False))
    print(f"\n{len(sig_only)} significant / {len(table)} total rows "
          f"(across 3 contrasts × regions)")
    if meta["n_floor"]:
        print(f"Floor-flagged contrasts ({FLAG_FLOOR}): {meta['n_floor']}")
    if meta["n_reint_regions"]:
        print(f"RE-fallback regions ({FLAG_REINT}): "
              f"{meta['n_reint_regions']}")


if __name__ == "__main__":
    main()