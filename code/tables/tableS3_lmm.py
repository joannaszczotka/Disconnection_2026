"""
Table S3: Baseline firing rate of sensory-responsive vs non-responsive
clusters (linear mixed-effects model, BH-FDR corrected).

Reads pvalues_baseline_{state}_{stim}.csv from data/r_stats/baseline/
(produced by run_baseline_lmm.R). Writes both CSV and DOCX.

Inputs:  data/r_stats/baseline/pvalues_baseline_{state}_{stim}.csv
Outputs: tables/table_s3_lmm_baseline_fr.csv
         tables/table_s3_lmm_baseline_fr.docx
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
R_DIR = REPO_ROOT / "data" / "r_stats" / "baseline"
TABLES_DIR = REPO_ROOT / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# ─── Config ─────────────────────────────────────────────────────────────────
STATES = ["W", "N", "R"]
STIMS = ["flash", "click", "puff", "all"]
STATE_LABELS = {"W": "Wake", "N": "NREM", "R": "REM"}
STIM_LABELS = {
    "flash": "Flash", "click": "Click",
    "puff": "Puff", "all": "All modalities",
}


def fmt_p(p):
    if pd.isna(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


# ─── Load and combine ───────────────────────────────────────────────────────
def load_all():
    chunks = []
    for state in STATES:
        for stim in STIMS:
            path = R_DIR / f"pvalues_baseline_{state}_{stim}.csv"
            if not path.exists():
                print(f"  Missing: {path.name}")
                continue
            t = pd.read_csv(path)
            t["state"] = STATE_LABELS[state]
            t["stimulus"] = STIM_LABELS[stim]
            t["stars"] = t["stars"].fillna("")
            chunks.append(t)
            n_sig = int(t["sig"].sum())
            if n_sig > 0:
                print(f"  {state} {stim}: {len(t)} rows ({n_sig} significant)")

    if not chunks:
        raise RuntimeError(f"No pvalues files found in {R_DIR}")
    return pd.concat(chunks, ignore_index=True)


def build_table(df):
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "State":              r["state"],
            "Stimulus":           r["stimulus"],
            "Family":             r["family"],
            "n (subjects)":       int(r["n_subjects"]),
            "n (resp)":           int(r["n_resp"]),
            "n (non-resp)":       int(r["n_nonresp"]),
            "Mean resp (Hz)":     f"{r['mean_resp']:.2f}",
            "Mean non-resp (Hz)": f"{r['mean_nonresp']:.2f}",
            "Δ (Hz)":             f"{r['diff']:+.2f}",
            "β":                  f"{r['beta']:.3f}",
            "SE":                 f"{r['se']:.3f}",
            "t":                  f"{r['t_stat']:.2f}",
            "df":                 f"{r['df_satt']:.1f}",
            "P":                  fmt_p(r["p_raw"]),
            "q (FDR)":            fmt_p(r["q_fdr"]),
            "Sig.":               r["stars"],
        })
    table = pd.DataFrame(rows)

    state_order = {v: i for i, v in enumerate(STATE_LABELS.values())}
    stim_order = {v: i for i, v in enumerate(STIM_LABELS.values())}
    table["_s1"] = table["State"].map(state_order)
    table["_s2"] = table["Stimulus"].map(stim_order)
    table = (
        table.sort_values(["_s1", "_s2", "q (FDR)"])
             .drop(columns=["_s1", "_s2"])
             .reset_index(drop=True)
    )
    return table


# ─── DOCX writer ────────────────────────────────────────────────────────────
def save_docx(table, out_path):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt

    THIN = {"val": "single", "sz": "4", "color": "000000"}
    NONE = {"val": "nil"}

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

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(8)

    # Landscape
    section = doc.sections[0]
    section.page_width = Inches(11)
    section.page_height = Inches(8.5)
    section.left_margin = Inches(0.5)
    section.right_margin = Inches(0.5)

    # Title
    title_p = doc.add_paragraph()
    title_p.add_run("Table S3. ").bold = True
    title_p.runs[0].font.size = Pt(10)
    rest = title_p.add_run(
        "Baseline firing rates of sensory-responsive vs. non-responsive "
        "neurons (linear mixed-effects model with subject as random intercept)."
    )
    rest.font.size = Pt(10)
    title_p.paragraph_format.space_after = Pt(6)

    ncols = len(table.columns)
    nrows = len(table) + 1
    doc_table = doc.add_table(rows=nrows, cols=ncols)
    doc_table.alignment = WD_TABLE_ALIGNMENT.CENTER

    LEFT_COLS = {"State", "Stimulus", "Family"}
    ITALIC_HEADERS = {"P", "t", "β", "Δ (Hz)"}

    # Header
    for j, col_name in enumerate(table.columns):
        cell = doc_table.rows[0].cells[j]
        cell.text = ""
        run = cell.paragraphs[0].add_run(col_name)
        run.bold = True
        run.font.size = Pt(8)
        if col_name in ITALIC_HEADERS:
            run.italic = True
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Body — suppress repeated State and Stimulus labels
    prev_state = None
    prev_stim = None
    for i, (_, row_data) in enumerate(table.iterrows()):
        for j, col_name in enumerate(table.columns):
            cell = doc_table.rows[i + 1].cells[j]
            val = str(row_data[col_name])

            if col_name == "State":
                if val == prev_state:
                    val = ""
                else:
                    prev_state = val
                    prev_stim = None
            elif col_name == "Stimulus":
                if val == prev_stim:
                    val = ""
                else:
                    prev_stim = val

            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
                p.alignment = (
                    WD_ALIGN_PARAGRAPH.LEFT if col_name in LEFT_COLS
                    else WD_ALIGN_PARAGRAPH.CENTER
                )

    # Science-style horizontal rules
    for i, row in enumerate(doc_table.rows):
        for cell in row.cells:
            edges = {"left": NONE, "right": NONE}
            edges["top"] = THIN if i <= 1 else NONE
            edges["bottom"] = THIN if i == 0 or i == nrows - 1 else NONE
            set_cell_border(cell, **edges)

    # Thin rule between state groups
    prev_state_check = None
    for i, (_, row_data) in enumerate(table.iterrows()):
        cur_state = row_data["State"]
        if prev_state_check is not None and cur_state != prev_state_check:
            for cell in doc_table.rows[i + 1].cells:
                set_cell_border(cell, top=THIN)
        prev_state_check = cur_state

    # Footnote
    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(6)
    fn_run = fn.add_run(
        "Linear mixed model: baseline_hz ~ is_responder + (1|subject). "
        "REML estimation with bobyqa optimizer (lme4); Satterthwaite degrees "
        "of freedom (lmerTest). Baseline firing rate computed over the 1-s "
        "pre-stimulus window. β, estimated difference in baseline firing "
        "rate (responders − non-responders). "
    )
    fn_run.font.size = Pt(7.5)
    fn_run.italic = True

    # Italic stat letter callouts in the footnote (P, q)
    for letter, body in [
        ("P", ", uncorrected Wald test "),
        ("-value. ", ""),
        ("q", ", Benjamini–Hochberg FDR-corrected "),
        ("-value (corrected across families within each state × stimulus combination). ", ""),
        ("*", ", q < 0.05; "),
        ("**", ", q < 0.01; "),
        ("***", ", q < 0.001."),
    ]:
        run_letter = fn.add_run(letter)
        run_letter.italic = True
        run_letter.font.size = Pt(7.5)
        if body:
            run_body = fn.add_run(body)
            run_body.italic = True
            run_body.font.size = Pt(7.5)

    doc.save(out_path)


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    print(f"Reading from: {R_DIR}")
    df = load_all()
    print(f"\nTotal: {len(df)} tests across all state x stimulus files")

    table = build_table(df)

    csv_path = TABLES_DIR / "table_s3_lmm_baseline_fr.csv"
    table.to_csv(csv_path, index=False)
    print(f"\nSaved CSV:  {csv_path}")

    docx_path = TABLES_DIR / "table_s3_lmm_baseline_fr.docx"
    try:
        save_docx(table, docx_path)
        print(f"Saved DOCX: {docx_path}")
    except ImportError:
        print("python-docx not installed — run: pip install python-docx")

    # Preview significant rows
    print(f"\n{'=' * 100}")
    print("Significant families:")
    print(f"{'=' * 100}")
    sig = table[table["Sig."].str.len() > 0]
    with pd.option_context(
        "display.max_colwidth", 20,
        "display.width", 200,
        "display.max_rows", 60,
    ):
        print(sig.to_string(index=False))
    print(f"\n{len(sig)} significant / {len(table)} total tests")


if __name__ == "__main__":
    main()