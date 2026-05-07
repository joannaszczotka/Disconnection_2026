"""
Table S2: Region-level GLMM responder statistics.

Reads the R GLMM outputs and formats them into a publication-ready
supplementary table (CSV + DOCX, Science style).

Inputs:
    data/r_stats/pvalues_{flash,click,puff,all}.csv  (from glmm_responders.R)

Outputs:
    tables/table_s2_glmm_responders.csv
    tables/table_s2_glmm_responders.docx

Run after glmm_responders.R has produced the pvalues files.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ─── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
R_STATS_DIR = REPO_ROOT / "data" / "r_stats"
TAB_DIR = REPO_ROOT / "tables"

# ─── Constants ────────────────────────────────────────────────────────────
STIMS = ["flash", "click", "puff", "all"]
STIM_LABELS = {"flash": "Flash", "click": "Click", "puff": "Puff",
               "all": "All modalities"}


# ─── Formatting ───────────────────────────────────────────────────────────
def fmt_p(p):
    if pd.isna(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def build_table():
    chunks = []
    for stim in STIMS:
        path = R_STATS_DIR / f"pvalues_{stim}.csv"
        if not path.exists():
            print(f"⚠ Missing: {path}")
            continue
        tmp = pd.read_csv(path)
        tmp["stimulus"] = STIM_LABELS[stim]
        chunks.append(tmp)
        n_sig = int(tmp.get("sig", pd.Series(dtype=bool)).sum())
        print(f"✓ {stim}: {len(tmp)} rows ({n_sig} significant)")

    if not chunks:
        raise FileNotFoundError(
            f"No pvalues CSVs found in {R_STATS_DIR}. "
            "Run glmm_responders.R first."
        )

    df = pd.concat(chunks, ignore_index=True)
    df["stars"] = df["stars"].fillna("")
    print(f"\nTotal: {len(df)} tests across {df['region'].nunique()} regions")

    rows = []
    for _, r in df.iterrows():
        contrast_fmt = ("NREM vs. Wake" if "N vs W" in r["contrast"]
                        else "REM vs. Wake")
        rows.append({
            "Stimulus":       r["stimulus"],
            "Region":         r["region"],
            "Contrast":       contrast_fmt,
            "n (subjects)":   int(r["n_subjects"]),
            "n (neurons)":    int(r["total_neurons"]),
            "Wake (%)":       f"{r['mean_wake_pct']:.1f}",
            "Test state (%)": f"{r['mean_sleep_pct']:.1f}",
            "Δ (pp)":         f"{r['diff_pct']:+.1f}",
            "β":              f"{r['beta']:.3f}",
            "SE":             f"{r['se']:.3f}",
            "z":              f"{r['z']:.2f}",
            "P":              fmt_p(r["p_raw"]),
            "q (FDR)":        fmt_p(r["q_fdr"]),
            "Sig.":           r["stars"],
        })

    table = pd.DataFrame(rows)

    # Sort: stimulus → contrast → q ascending
    stim_order = {v: i for i, v in enumerate(STIM_LABELS.values())}
    table["_stim_sort"] = table["Stimulus"].map(stim_order)
    table = (
        table.sort_values(["_stim_sort", "Contrast", "q (FDR)"])
        .drop(columns="_stim_sort")
        .reset_index(drop=True)
    )
    return table


# ─── Save outputs ─────────────────────────────────────────────────────────
def save_csv(table, out_path):
    table.to_csv(out_path, index=False)
    print(f"✓ CSV saved: {out_path}")


def save_docx(table, out_path):
    """Science-style DOCX: landscape, horizontal rules only, italic P/z."""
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

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(8)

    # Landscape layout
    section = doc.sections[0]
    section.page_width = Inches(11)
    section.page_height = Inches(8.5)
    section.left_margin = Inches(0.5)
    section.right_margin = Inches(0.5)

    # Title
    title_p = doc.add_paragraph()
    tr = title_p.add_run("Table S2. ")
    tr.bold = True
    tr.font.size = Pt(10)
    title_p.add_run(
        "Region-level changes in sensory responsiveness across brain states "
        "(binomial GLMM with subject as random intercept)."
    ).font.size = Pt(10)
    title_p.paragraph_format.space_after = Pt(6)

    # Table
    ncols = len(table.columns)
    nrows = len(table) + 1
    doc_table = doc.add_table(rows=nrows, cols=ncols)
    doc_table.alignment = WD_TABLE_ALIGNMENT.CENTER

    center_cols = {
        "n (subjects)", "n (neurons)", "Wake (%)", "Test state (%)",
        "Δ (pp)", "β", "SE", "z", "P", "q (FDR)", "Sig.",
    }
    italic_lead = {"z": "z", "P": "P", "q (FDR)": "q"}

    # Header row (with italic P/z/q)
    for j, col_name in enumerate(table.columns):
        cell = doc_table.rows[0].cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if col_name in italic_lead:
            lead = italic_lead[col_name]
            r1 = p.add_run(lead)
            r1.bold = True
            r1.italic = True
            r1.font.size = Pt(8)
            rest = col_name[len(lead):]
            if rest:
                r2 = p.add_run(rest)
                r2.bold = True
                r2.font.size = Pt(8)
        else:
            r = p.add_run(col_name)
            r.bold = True
            r.font.size = Pt(8)

    # Data rows (suppress repeated stimulus labels)
    prev_stim = None
    for i, (_, row_data) in enumerate(table.iterrows()):
        for j, col_name in enumerate(table.columns):
            cell = doc_table.rows[i + 1].cells[j]
            val = str(row_data[col_name])
            if col_name == "Stimulus":
                if val == prev_stim:
                    val = ""
                else:
                    prev_stim = val
            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
                p.alignment = (
                    WD_ALIGN_PARAGRAPH.CENTER
                    if col_name in center_cols
                    else WD_ALIGN_PARAGRAPH.LEFT
                )

    # Science-style borders: header rules only + bottom rule
    for i, row in enumerate(doc_table.rows):
        for cell in row.cells:
            set_cell_border(
                cell,
                left=NONE,
                right=NONE,
                top=THIN if i <= 1 else NONE,
                bottom=THIN if (i == 0 or i == nrows - 1) else NONE,
            )

    # Thin rule between stimulus groups
    prev_stim_check = None
    for i, (_, row_data) in enumerate(table.iterrows()):
        cur_stim = row_data["Stimulus"]
        if prev_stim_check is not None and cur_stim != prev_stim_check:
            for cell in doc_table.rows[i + 1].cells:
                set_cell_border(cell, top=THIN)
        prev_stim_check = cur_stim

    # Footnote
    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(6)
    r = fn.add_run(
        "Binomial GLMM: cbind(n_resp, n_fail) ~ state + (1|subject), fit with "
        "bobyqa optimizer (lme4). Test state, the non-wake state in each "
        "contrast (NREM or REM). β, log-odds coefficient for the test state "
        "vs. wake. Δ, difference in percentage points (test state − wake). "
        "P, uncorrected Wald test P-value. q, Benjamini–Hochberg FDR-corrected "
        "P-value (corrected separately per contrast). *, q < 0.05; "
        "**, q < 0.01; ***, q < 0.001. Non-converged fits were dropped before "
        "FDR correction; see dropped_fits_log.csv for details."
    )
    r.font.size = Pt(7.5)
    r.italic = True

    doc.save(out_path)
    print(f"✓ DOCX saved: {out_path}")


def main():
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    table = build_table()

    save_csv(table, TAB_DIR / "table_s2_glmm_responders.csv")
    save_docx(table, TAB_DIR / "table_s2_glmm_responders.docx")

    # Preview significant rows
    print("\n" + "=" * 100)
    print("Table S2 preview (significant regions only):")
    print("=" * 100)
    sig_only = table[table["Sig."].str.len() > 0]
    with pd.option_context(
        "display.max_colwidth", 20,
        "display.width", 200,
        "display.max_rows", 60,
    ):
        print(sig_only.to_string(index=False))
    print(f"\n{len(sig_only)} significant / {len(table)} total tests")


if __name__ == "__main__":
    main()