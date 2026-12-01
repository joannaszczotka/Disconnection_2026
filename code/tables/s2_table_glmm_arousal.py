"""

Render Table S2 (stimulus-evoked arousal: binomial GLMM) as a Science-style
DOCX from the results CSV written by code/analysis/1_arousal_glmm.R. Formatting
(hairline rules only, italic P/z, Arial 9, two panels + footnote).

Reads:  tables/table_s2_arousal_glmm.csv
        columns: panel, comparison, within, OR, ci_low, ci_high, z, pval, pval_bh
Writes: tables/table_s2_arousal_glmm.docx

"""

import sys
from pathlib import Path

import pandas as pd

# ── Paths ───────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
import sys as _sp, pathlib as _pp
_sp.path.insert(0, str(_pp.Path(__file__).resolve().parent))
from _page import portrait_1in

TAB_DIR = _cfg.TAB_DIR
IN_CSV = TAB_DIR / "table_s2_arousal_glmm.csv"
OUT_DOCX = TAB_DIR / "table_s2_arousal_glmm.docx"

# Allow CLI overrides: in.csv [out.docx]
if len(sys.argv) >= 2:
    IN_CSV = Path(sys.argv[1])
if len(sys.argv) >= 3:
    OUT_DOCX = Path(sys.argv[2])

# ── Footnote metadata ───────────────────────────────────────────────────────
# Copy the random-effects structures from the R console block
# ("random-effects structure used (report this ...)"). These go verbatim into
# the footnote so the table is self-documenting.
RE_USED = {
    "A": "(1 + state | animal)",
    "B": "(1 + stimulus | animal)",
    "pooled": "(1 + state | animal)",
}
# Animals in the fits (standard cohort, N/R trials, flash/click/puff): 28. It read 25,
# the animals with all three modalities, but every animal enters with the stimuli it
# has (flash 28, click 27, puff 25; REM trials from 26) -- checked 2026-11-17.
N_ANIMALS = 28


# ── Display formatting ───────────────────────────────────────────────────────
def fmt_p(p):
    if pd.isna(p):
        return "\u2014"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def build_display(df):
    """CSV -> the 7 display columns, matching the GEE table layout."""
    return pd.DataFrame({
        "panel": df["panel"],
        "Comparison": df["comparison"],
        "Within": df["within"],
        "OR": df["OR"].apply(lambda v: "\u2014" if pd.isna(v) else f"{v:.2f}"),
        "95% CI": df.apply(
            lambda r: "\u2014" if pd.isna(r["ci_low"])
            else f"{r['ci_low']:.2f}\u2013{r['ci_high']:.2f}",
            axis=1,
        ),
        "z": df["z"].apply(lambda v: "\u2014" if pd.isna(v) else f"{v:.2f}"),
        "P": df["pval"].apply(fmt_p),
        "P (BH-FDR)": df["pval_bh"].apply(fmt_p),
    })


# ── DOCX (Science style: horizontal rules only, italic P/z) ──────────────────
def save_docx(panel_A, panel_B, out_path):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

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

    def write_header_cell(cell, text):
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        italic_lead = None
        if text == "z":
            italic_lead = "z"
        elif text == "P" or text.startswith("P ("):
            italic_lead = "P"
        if italic_lead is not None:
            r1 = p.add_run(italic_lead)
            r1.bold = True
            r1.italic = True
            r1.font.size = Pt(8)
            rest = text[len(italic_lead):]
            if rest:
                r2 = p.add_run(rest)
                r2.bold = True
                r2.font.size = Pt(8)
        else:
            r = p.add_run(text)
            r.bold = True
            r.font.size = Pt(8)

    def write_panel(doc, header, df_panel):
        h = doc.add_paragraph()
        hr = h.add_run(header)
        hr.bold = True
        hr.italic = True
        hr.font.size = Pt(9)
        h.paragraph_format.space_before = Pt(6)
        h.paragraph_format.space_after = Pt(2)

        ncols = len(df_panel.columns)
        nrows = len(df_panel) + 1
        t = doc.add_table(rows=nrows, cols=ncols)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER

        for j, col in enumerate(df_panel.columns):
            write_header_cell(t.rows[0].cells[j], col)

        for i, (_, rd) in enumerate(df_panel.iterrows()):
            for j, col in enumerate(df_panel.columns):
                c = t.rows[i + 1].cells[j]
                c.text = str(rd[col])
                for p in c.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(8)
                    p.alignment = (
                        WD_ALIGN_PARAGRAPH.LEFT
                        if col in ("Comparison", "Within")
                        else WD_ALIGN_PARAGRAPH.CENTER
                    )

        for i, row in enumerate(t.rows):
            for c in row.cells:
                set_cell_border(
                    c,
                    left=NONE,
                    right=NONE,
                    top=THIN if i <= 1 else NONE,
                    bottom=THIN if (i == 0 or i == nrows - 1) else NONE,
                )

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(8)

    title_p = doc.add_paragraph()
    tr = title_p.add_run("Table S2. ")
    tr.bold = True
    tr.font.size = Pt(10)
    title_p.add_run(
        "Pairwise comparisons of stimulus-evoked arousal rates across sleep "
        "states and stimulus modalities (binomial GLMM, BH-FDR corrected)."
    ).font.size = Pt(10)
    title_p.paragraph_format.space_after = Pt(6)

    write_panel(doc, "A. Between sleep states (within each stimulus)", panel_A)
    write_panel(doc, "B. Between stimuli (within each state)", panel_B)

    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(6)
    r = fn.add_run(
        "Binomial generalised linear mixed models (logit link; lme4), "
        f"{N_ANIMALS} animals. Each contrast comes from a model carrying a by-animal "
        "random slope for the factor it is taken over \u2014 (1 + state | animal) for "
        "state contrasts, (1 + stimulus | animal) for stimulus contrasts \u2014 the "
        "richest structure that converged without a singular fit. Contrasts and 95% CIs "
        "are estimated marginal means on the log-odds scale, exponentiated to odds "
        "ratios. OR, odds of arousal in the first category relative to the second. "
        "CI, confidence interval. P (BH-FDR), Benjamini\u2013Hochberg within family: "
        # THE FAMILIES ARE THREE, NOT TWO (2026-11-30). fdr_family in the CSV is
        # stateA_by_stim (3), pooled_all (1) and stimB_by_state (6): the pooled
        # "All" row is corrected within itself, i.e. not corrected. Panel A DISPLAYS
        # four rows, so "panel A (3 tests)" left a reader counting rows to find one
        # more test than the note admitted, and never said the pooled contrast sits
        # outside the correction.
        "the three per-stimulus state contrasts in panel A, and the six stimulus "
        "contrasts in panel B, corrected separately; the pooled \u2018All\u2019 "
        "contrast summarises the same data and is corrected within itself. "
        "\u2018All\u2019 pools flash, click and puff, to which the analysis is "
        "restricted."
    )
    r.font.size = Pt(7.5)
    r.italic = True

    out_path.parent.mkdir(parents=True, exist_ok=True)
    portrait_1in(doc)   # journal: 1in margins, portrait
    doc.save(out_path)
    print(f"\u2713 DOCX saved: {out_path}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    if not IN_CSV.exists():
        sys.exit(f"Not found: {IN_CSV}\n  Run code/analysis/1_arousal_glmm.R first.")
    df = pd.read_csv(IN_CSV)
    disp = build_display(df)
    panel_A = disp.loc[disp["panel"] == "A"].drop(columns="panel").reset_index(drop=True)
    panel_B = disp.loc[disp["panel"] == "B"].drop(columns="panel").reset_index(drop=True)
    print(f"Panel A: {len(panel_A)} rows | Panel B: {len(panel_B)} rows")
    save_docx(panel_A, panel_B, OUT_DOCX)


if __name__ == "__main__":
    main()