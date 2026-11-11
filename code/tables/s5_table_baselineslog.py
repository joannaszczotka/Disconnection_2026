"""
Table S5: Baseline firing rate of sensory-responsive vs non-responsive
clusters per anatomical group, by state and stimulus modality.

Reads pvalues_baseline_{state}_{stim}.csv from data/r_stats/baseline/
(produced by the updated 5_baselineslog_lmm.R) and writes both CSV and DOCX.

The upstream LMM models log2-transformed baseline firing rate with region
as an additional random intercept, so the contrast coefficient is a
log2-fold change (responders vs non-responders) and the SE reflects
within-family region heterogeneity. Descriptive mean columns remain on
the original Hz scale.

The DOCX is rendered in portrait. To keep it readable at 8 pt Arial,
three CSV columns that don't change the interpretation are omitted from
the rendered table (they remain in the CSV output):
    - n (regions)        (n_subjects already conveys power)
    - Δ (Hz)             (same information as log₂ fold, different scale)
    - df                 (Satterthwaite df is supplementary)

Inputs:  data/r_stats/baseline/pvalues_baseline_{state}_{stim}.csv
Outputs: tables/table_s5_baselineslog.csv   (all columns)
         tables/table_s5_baselineslog.docx  (portrait, condensed)
"""

from pathlib import Path

import pandas as pd

# Paths
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
R_DIR = _cfg.R_STATS / "baseline"
TABLES_DIR = _cfg.TAB_DIR
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# Config
STATES = ["W", "N", "R"]
STIMS = ["flash", "click", "puff", "all"]
STATE_LABELS = {"W": "Wake", "N": "NREM", "R": "REM"}
STIM_LABELS = {
    "flash": "Flash", "click": "Click",
    "puff": "Puff", "all": "All modalities",
}

# Flag symbols
FLAG_FLOOR = "\u2020"   # †   low-FR contrast (floor_flag)
FLAG_SUBJ  = "\u2021"   # ‡   subject-only RE (single-region family)

# Columns shown in the DOCX (subset of CSV)
DOCX_COLS = [
    "State", "Stimulus", "Family",
    "n (sub)", "n (resp)", "n (non)",
    "Resp (Hz)", "Non-resp (Hz)",
    "log\u2082 fold", "SE", "t", "P", "q (FDR)", "Sig.", "Flags",
]


def fmt_p(p):
    if pd.isna(p):
        return "\u2014"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def collect_flags(row):
    parts = []
    if bool(row.get("floor_flag", False)):
        parts.append(FLAG_FLOOR)
    if str(row.get("re_struct", "")).strip() == "subject_only":
        parts.append(FLAG_SUBJ)
    return "".join(parts)


# Load and combine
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


def build_table_csv(df):
    """Full table for the CSV output (all columns including n_regions, df, Δ)."""
    rows = []
    for _, r in df.iterrows():
        n_regions = (int(r["n_regions"])
                     if "n_regions" in r and pd.notna(r["n_regions"])
                     else "")
        rows.append({
            "State":              r["state"],
            "Stimulus":           r["stimulus"],
            "Family":             r["family"],
            "n (subjects)":       int(r["n_subjects"]),
            "n (regions)":        str(n_regions),
            "n (resp)":           int(r["n_resp"]),
            "n (non-resp)":       int(r["n_nonresp"]),
            "Mean resp (Hz)":     f"{r['mean_resp']:.2f}",
            "Mean non-resp (Hz)": f"{r['mean_nonresp']:.2f}",
            "\u0394 (Hz)":        f"{r['diff']:+.2f}",
            "log\u2082 fold":     f"{r['beta']:+.3f}",
            "SE":                 f"{r['se']:.3f}",
            "t":                  f"{r['t_stat']:.2f}",
            "df":                 f"{r['df_satt']:.1f}",
            "P":                  fmt_p(r["p_raw"]),
            "q (FDR)":            fmt_p(r["q_fdr"]),
            "Sig.":               r["stars"],
            "Flags":              collect_flags(r),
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


def build_table_docx(table_csv):
    """Condensed view for the DOCX: short headers, drop redundant columns."""
    rename = {
        "n (subjects)":       "n (sub)",
        "n (resp)":           "n (resp)",
        "n (non-resp)":       "n (non)",
        "Mean resp (Hz)":     "Resp (Hz)",
        "Mean non-resp (Hz)": "Non-resp (Hz)",
    }
    keep_csv_cols = [
        "State", "Stimulus", "Family",
        "n (subjects)", "n (resp)", "n (non-resp)",
        "Mean resp (Hz)", "Mean non-resp (Hz)",
        "log\u2082 fold", "SE", "t", "P", "q (FDR)", "Sig.", "Flags",
    ]
    sub = table_csv[keep_csv_cols].copy().rename(columns=rename)
    # Force exact column order
    sub = sub[DOCX_COLS]
    return sub


# DOCX writer
def save_docx(table, meta, out_path):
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

    italic_lead = {"t": "t", "P": "P", "q (FDR)": "q"}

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
    # Renumbered 2026-11-06: the rename touched only the output filename, so
    # table_s5_baselineslog.docx was captioned "Table S3." -- the number now
    # belonging to a DIFFERENT table (trial-count controls).
    tr = title_p.add_run("Table S5. ")
    tr.bold = True
    tr.font.size = Pt(10)
    title_p.add_run(
        "Baseline firing rates of sensory-responsive vs. non-responsive "
        "neurons by anatomical group, by state and stimulus modality "
        "(linear mixed-effects model on log\u2082 firing rate)."
    ).font.size = Pt(10)
    title_p.paragraph_format.space_after = Pt(6)

    ncols = len(table.columns)
    nrows = len(table) + 1
    doc_table = doc.add_table(rows=nrows, cols=ncols)
    doc_table.alignment = WD_TABLE_ALIGNMENT.CENTER

    LEFT_COLS = {"State", "Stimulus", "Family"}

    # Header
    for j, col_name in enumerate(table.columns):
        write_header_cell(doc_table.rows[0].cells[j], col_name)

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

    # Borders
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
    n_floor = meta.get("n_floor", 0)
    n_subj_only = meta.get("n_subj_only", 0)
    footnote = (
        "One linear mixed-effects model was fit per anatomical group "
        "(Cortex, Thalamus, Basal ganglia, Hippocampus, Brainstem, "
        "Cerebellum) within each state \u00d7 stimulus condition: "
        "log\u2082(FR) ~ is_responder + (1 | region) + (1 | subject), REML "
        "estimation with bobyqa optimizer (lme4); Satterthwaite degrees of "
        "freedom (lmerTest). Each unit of analysis is one neuron's mean "
        "pre-stimulus firing rate, computed over the 1-s window before each "
        "trial onset and averaged across all trials of that "
        "state \u00d7 stimulus condition for that neuron (one observation "
        "per neuron). Firing rates were floored at 0.01 Hz prior to log\u2082 "
        "transformation; descriptive mean firing rates are reported on the "
        "original Hz scale. The by-region random intercept accounts for "
        "systematic baseline differences between regions within an anatomical "
        "group (e.g., V1 vs RSP within Cortex). When an anatomical group "
        "contained only a single region, the model reduced to (1 | subject); "
        f"these rows are marked '{FLAG_SUBJ}' in the Flags column "
        f"(n = {n_subj_only} row(s)). The Benjamini\u2013Hochberg FDR "
        "correction was applied across anatomical groups within each "
        "state \u00d7 stimulus condition (the FDR family is the set of "
        "anatomical-group tests within one state \u00d7 stimulus). log\u2082 "
        "fold is the contrast estimate on the log\u2082 firing-rate scale "
        "(responders minus non-responders); exp\u2082(log\u2082 fold) gives "
        "the multiplicative fold change. Rows where either group's mean "
        "baseline firing rate is \u22640.05 Hz are flagged "
        f"'{FLAG_FLOOR}' (n = {n_floor} row(s)); for these the log\u2082 "
        "transform amplifies sampling noise and effect sizes should be "
        "interpreted with caution. The full table including n (regions), "
        "\u0394 (Hz), and Satterthwaite df is in the accompanying CSV. "
        "P, uncorrected Wald test. q, Benjamini\u2013Hochberg FDR-corrected "
        "P. *, q < 0.05; **, q < 0.01; ***, q < 0.001."
    )
    r = fn.add_run(footnote)
    r.font.size = Pt(7.5)
    r.italic = True

    doc.save(out_path)


# Main
def main():
    print(f"Reading from: {R_DIR}")
    df = load_all()
    print(f"\nTotal: {len(df)} tests across all state x stimulus files")

    table_csv = build_table_csv(df)
    table_docx = build_table_docx(table_csv)

    meta = {
        "n_floor": int((df.get("floor_flag", pd.Series(dtype=bool)) == True).sum()),
        "n_subj_only": int(
            (df.get("re_struct", pd.Series(dtype=str))
              .astype(str).str.strip() == "subject_only").sum()
        ),
    }

    csv_path = TABLES_DIR / "table_s5_baselineslog.csv"
    table_csv.to_csv(csv_path, index=False)
    print(f"\nSaved CSV:  {csv_path}  (full, all 18 columns)")

    docx_path = TABLES_DIR / "table_s5_baselineslog.docx"
    try:
        save_docx(table_docx, meta, docx_path)
        print(f"Saved DOCX: {docx_path}  (portrait, 15 columns)")
    except ImportError:
        print("python-docx not installed — run: pip install python-docx")

    # Preview significant rows
    print(f"\n{'=' * 100}")
    print("Significant rows:")
    print(f"{'=' * 100}")
    sig = table_docx[table_docx["Sig."].str.len() > 0]
    with pd.option_context(
        "display.max_colwidth", 20,
        "display.width", 220,
        "display.max_rows", 60,
    ):
        print(sig.to_string(index=False))
    print(f"\n{len(sig)} significant / {len(table_docx)} total tests")
    if meta["n_floor"]:
        print(f"Floor-flagged rows ({FLAG_FLOOR}): {meta['n_floor']}")
    if meta["n_subj_only"]:
        print(f"Subject-only RE rows ({FLAG_SUBJ}): {meta['n_subj_only']}")


if __name__ == "__main__":
    main()