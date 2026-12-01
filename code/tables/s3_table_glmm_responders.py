"""
Table S3: Region-level GLMM responder statistics.

Reads the NEURON-LEVEL R GLMM outputs and formats them into a publication-ready
supplementary table (CSV + DOCX).

This version consumes 2_responders_glmm.R (is_resp ~ state + (1|neuron_uid)
+ (1|subject)), NOT the old count model glmm_responders.R. The per-fit
random-effects structure stays in the raw pvalues_*_neuron.csv; the footnote
reports the overall convergence/omission tally read from convergence_summary.csv.

Inputs:
    data/r_stats/pvalues_{flash,click,puff,all}_neuron.csv  (from 2_responders_glmm.R)
    data/r_stats/convergence_summary.csv                    (optional, for footnote tally)

Outputs:
    tables/table_s3_glmm_responders.csv
    tables/table_s3_glmm_responders.docx

Run after 2_responders_glmm.R has produced the pvalues_*_neuron.csv files.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ─── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
import sys as _sp, pathlib as _pp
_sp.path.insert(0, str(_pp.Path(__file__).resolve().parent))
from _page import portrait_1in

R_STATS_DIR = _cfg.R_STATS
TAB_DIR = _cfg.TAB_DIR

# ─── Constants ────────────────────────────────────────────────────────────
STIMS = ["flash", "click", "puff", "all"]
STIM_LABELS = {"flash": "Flash", "click": "Click", "puff": "Puff",
               "all": "All"}

# Per-fit random-effects structure (re_used / fit_method / singular) is NOT
# rendered as a table column — it stays in the raw pvalues_*_neuron.csv and is
# summarized in the footnote. This keeps the supplementary table clean.

# Region values treated as missing/invalid (after .strip().lower())
INVALID_REGION_VALUES = {"", "nan", "na", "null", "none", "n/a"}


# ─── Formatting ───────────────────────────────────────────────────────────
def fmt_p(p):
    if pd.isna(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def is_valid_region(x):
    """True if x is a real region label, not a missing-data sentinel."""
    if pd.isna(x):
        return False
    s = str(x).strip().lower()
    return s not in INVALID_REGION_VALUES


def build_table():
    chunks = []
    for stim in STIMS:
        path = R_STATS_DIR / f"pvalues_{stim}_neuron.csv"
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
            f"No pvalues_*_neuron.csv found in {R_STATS_DIR}. "
            "Run 2_responders_glmm.R first."
        )

    df = pd.concat(chunks, ignore_index=True)

    # Drop rows whose region is NaN / empty / "nan" / "NA" / etc.
    # Upstream build_responder_dataframe.py sets region_group="" for histology
    # labels that don't match any REGION_GROUP_RULES pattern, and those empty
    # strings can survive all the way to here. Catch every common null-like.
    n_before = len(df)
    mask = df["region"].map(is_valid_region)
    dropped_rows = df[~mask]
    df = df[mask].copy()
    if (dropped := n_before - len(df)):
        print(f"⚠ Dropped {dropped} row(s) with NaN/empty/null-like region")
        # Show what was actually in there so the upstream pipeline can be fixed
        unique_bad = (
            dropped_rows["region"].fillna("<NaN>").astype(str)
            .replace("", "<empty string>").unique()
        )
        print(f"  Values dropped: {sorted(unique_bad.tolist())}")

    df["stars"] = df["stars"].fillna("")
    print(f"\nTotal: {len(df)} tests across {df['region'].nunique()} regions")

    rows = []
    for _, r in df.iterrows():
        contrast_fmt = ("N vs W" if "N vs W" in r["contrast"]
                        else "R vs W")
        rows.append({
            "Stimulus":       r["stimulus"],
            "Region":         r["region"],
            "Contrast":       contrast_fmt,
            "n subj":   int(r["n_subjects"]),
            "n (wake)":       int(r["n_wake"]),
            "n (test)":       int(r["n_sleep"]),
            "Wake (%)":       f"{r['mean_wake_pct']:.1f}",
            "Test state (%)": f"{r['mean_sleep_pct']:.1f}",
            "Δ (pp)":         f"{r['diff_pct']:+.1f}",
            "β":              f"{r['beta']:.3f}",
            "SE":             f"{r['se']:.3f}",
            "z":              f"{r['z']:.2f}",
            "P":              fmt_p(r["p_raw"]),
            "P (FDR)":        fmt_p(r["q_fdr"]),
            "Sig.":           r["stars"],
        })

    table = pd.DataFrame(rows)

    # Sort: stimulus → contrast → q ascending
    stim_order = {v: i for i, v in enumerate(STIM_LABELS.values())}
    table["_stim_sort"] = table["Stimulus"].map(stim_order)
    table = (
        table.sort_values(["_stim_sort", "Contrast", "P (FDR)"])
        .drop(columns="_stim_sort")
        .reset_index(drop=True)
    )
    return table


def convergence_note():
    """One-sentence tally for the footnote, read from convergence_summary.csv."""
    p = R_STATS_DIR / "convergence_summary.csv"
    if not p.exists():
        print("  (convergence_summary.csv not found — footnote tally omitted)")
        return ""
    cs = pd.read_csv(p)
    # "ALL", not "TOTAL" (fixed 2026-11-30). The R script labels the total row "ALL";
    # this looked for "TOTAL", matched nothing, and returned an empty string -- so the
    # whole convergence/omission tally has been silently absent from the rendered
    # footnote. Accept either label, and SAY SO when neither is found rather than
    # dropping the disclosure without a word.
    # CASE IS LOAD-BEARING HERE. The file holds lowercase "all" -- the pooled STIMULUS
    # level, 102 contrasts -- and uppercase "ALL" -- the grand total over all four
    # levels, 408. Matching case-insensitively picks the stimulus row and reports a
    # quarter of the table as if it were the whole of it. Match exactly, and if both
    # ever appear take the larger.
    row = cs[cs["stimulus"].isin(["ALL", "TOTAL"])]
    if len(row) > 1:
        row = row.nlargest(1, "attempted")
    if row.empty:
        print("  WARNING: convergence_summary.csv has no ALL/TOTAL row "
              "-- footnote tally omitted")
        return ""
    r = row.iloc[0]
    return (
        f"Across all stimuli, of {int(r['attempted'])} contrasts passing the "
        f"sampling screen, {int(r['estimated'])} yielded an estimate: "
        f"{int(r['full_RE_structure'])} retained the full random-effects "
        f"structure, {int(r['stepped_down_ladder'])} used a reduced structure, "
        f"and {int(r['fell_to_GLM'])} reduced to a fixed-effects GLM; "
        f"{int(r['singular_glmer_fits'])} glmer fits were singular. "
        f"{int(r['omitted_separation'])} contrasts were omitted for complete "
        f"separation."
    )


# ─── Save outputs ─────────────────────────────────────────────────────────
def save_csv(table, out_path):
    table.to_csv(out_path, index=False)
    print(f"✓ CSV saved: {out_path}")


def save_docx(table, out_path, conv_note=""):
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
    tr = title_p.add_run("Table S3. ")
    tr.bold = True
    tr.font.size = Pt(10)
    title_p.add_run(
        "Region-level changes in sensory responsiveness across brain states "
        "(neuron-level binomial GLMM with neuron and subject random intercepts)."
    ).font.size = Pt(10)
    title_p.paragraph_format.space_after = Pt(6)

    # Table
    ncols = len(table.columns)
    nrows = len(table) + 1
    doc_table = doc.add_table(rows=nrows, cols=ncols)
    doc_table.alignment = WD_TABLE_ALIGNMENT.CENTER

    center_cols = {
        "n subj", "n (wake)", "n (test)", "Wake (%)", "Test (%)",
        "Δ (pp)", "β", "SE", "z", "P", "P (FDR)", "Sig.",
    }
    italic_lead = {"z": "z", "P": "P", "P (FDR)": "P"}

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
    footnote = (
        # `is_resp` was a repository column name and redundant beside "responder
        # status" in the same sentence; the optimiser belongs in Methods.
        "Binomial GLMM per region per stimulus on neuron-level responder status: "
        "responder status ~ state + (1|neuron) + (1|subject), wake the reference "
        "(lme4). Stimulus levels are flash, click and puff, plus \u2018All\u2019, a "
        "pooled model over the same neurons. "
        "Each neuron is scored responder (1) or non-responder (0) in each state; the "
        "by-neuron intercept accounts for the same neurons contributing across wake, "
        "NREM and REM. Where the full structure did not converge, random terms were "
        "removed along a fixed ladder (neuron, then subject) down to a plain GLM. "
        "Contrast: N vs W, NREM vs wake; R vs W, REM vs wake. Test state, the non-wake "
        "state in the contrast. n (wake), n (test), neurons contributing. "
        "\u03b2, log-odds for test state vs wake. \u0394, difference in percentage "
        "points. P, uncorrected Wald. P (FDR), Benjamini\u2013Hochberg within contrast. "
        "Contrasts with complete separation (a state at 0% or 100%) were omitted before "
        "correction. *, P (FDR) < 0.05; **, P (FDR) < 0.01; ***, P (FDR) < 0.001."
    )
    if conv_note:
        footnote += " " + conv_note
    r = fn.add_run(footnote)
    r.font.size = Pt(7.5)
    r.italic = True

    portrait_1in(doc)   # journal: 1in margins, portrait
    doc.save(out_path)
    print(f"✓ DOCX saved: {out_path}")


def main():
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    table = build_table()
    conv_note = convergence_note()

    save_csv(table, TAB_DIR / "table_s3_glmm_responders.csv")
    save_docx(table, TAB_DIR / "table_s3_glmm_responders.docx", conv_note)

    # Preview significant rows
    print("\n" + "=" * 100)
    print("Table S3 preview (significant regions only):")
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