"""
Table S14: Pre-stimulus firing on the REM trials that ended in arousal (Fig. S28).

Backs figure S27 panels B, C and D. Every cell the figure draws an asterisk on is a
fitted contrast of log2 pre-stimulus population rate, arousal minus asleep, taken from
the mixed models in 14_arousal_prestim_lmm.R. The figure used to compute its own
uncorrected Mann-Whitney tests; this table is the inference it now reads back.

Three panels. The table has no equivalent of the figure's panel A (arousal probability
by modality, which is Table S2 panel B), so the figure's B/C/D become A/B/C here:

    A. Per cortical area, every stimulus pooled      (figure panel B, 10 rows)
    B. Per cortical area x stimulus (click/flash/puff) (figure panel C, 27 rows)
    C. Per anatomical family, unit-weighted          (figure panel D, 3 rows)

Rows the model could not fit are KEPT and marked, with the reason. VISl contributes no
trials at all and panel B's MOp x flash cell contains no arousal trial; dropping either
would report the grid as better covered than it is.

Inputs:  data/r_stats/<artifact>/arousal_prestim/arousal_prestim_contrasts.csv
           (code/analysis/14_arousal_prestim_lmm.R)
Output:  tables/<artifact>/table_s14_arousal_prestim.docx
         tables/<artifact>/table_s14_arousal_prestim.csv
"""

import sys
from pathlib import Path

import pandas as pd

# --- Paths ----------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
R_DIR = _cfg.R_STATS / "arousal_prestim"
TABLES_DIR = _cfg.TAB_DIR
TABLES_DIR.mkdir(parents=True, exist_ok=True)

IN_CSV   = R_DIR / "arousal_prestim_contrasts.csv"
DOCX_OUT = TABLES_DIR / "table_s14_arousal_prestim.docx"
CSV_OUT  = TABLES_DIR / "table_s14_arousal_prestim.csv"

# --- Constants ------------------------------------------------------------
# Nothing here is recomputed: every statistic is read from IN_CSV. If the R script
# stops writing one of these the table must fail rather than quietly omit a column.
REQUIRED_COLS = ["panel", "region", "stim", "n", "n_arousal", "n_animals",
                 "re_struct", "estimate", "se", "df", "stat", "p", "q_fdr", "contrast"]

# The figure's own area order (CTX in figS28_prestim_arousal_rem.py and AREAS in the R
# script), not an effect-size order: the table is read down, the figure is read across.
REGION_ORDER = ["VISp", "VISl", "VISam", "VISa", "VISpm",
                "SSp", "MOp", "MOs", "ACA", "RSP"]
STIM_ORDER = ["click", "flash", "puff"]
FAMILY_ORDER = ["cortex", "thalamus", "brainstem"]
FAMILY_LABEL = {"cortex": "Cortex", "thalamus": "Thalamus", "brainstem": "Brainstem"}

EM = "—"


# --- Format helpers -------------------------------------------------------
def fmt_p(p):
    """Three decimals, except where that would round across a star threshold.

    q = 0.0496 is significant and carries a star, but prints as "0.050" at three
    decimals, so the row reads as a star sitting next to a non-significant number.
    Where rounding would cross 0.05, 0.01 or 0.001, show the extra digit instead.
    """
    if pd.isna(p):
        return EM
    if p < 0.001:
        return "<0.001"
    for thr in (0.05, 0.01):
        if p < thr and float(f"{p:.3f}") >= thr:
            return f"{p:.4f}"
    return f"{p:.3f}"


def stars_or_ns(q):
    """Significance MARKER from the FDR-corrected q, never the number itself.

    A row with no q was never tested, so it gets an em dash: 'n.s.' would claim a
    null result where the model produced none.
    """
    if pd.isna(q):
        return EM
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return "n.s."


def fmt_num(v, nd):
    return EM if pd.isna(v) else f"{v:.{nd}f}"


def not_fitted_reason(r):
    """Why a row carries no estimate — or None if it was fitted.

    `insufficient` is the R script's own guard (fewer than 3 arousal trials, or fewer
    than 3 animals, in that area). A row with a real re_struct but no estimate comes
    from an area model that fitted but had no arousal trial in that one stimulus cell.
    """
    re_struct = str(r["re_struct"])
    if re_struct == "insufficient":
        return "not fitted (insufficient data)"
    if re_struct == "FAILED":
        return "not fitted (no non-singular fit)"
    if pd.isna(r["estimate"]):
        if int(r["n_arousal"]) == 0:
            return "not fitted (no arousal trials)"
        return "not fitted (contrast not estimable)"
    return None


def stat_cells(r):
    """The six result columns, shared by all three panels.

    A not-fitted row keeps its n/animals/random-effects cells — those are facts about
    coverage — and states the reason where the estimate would have gone.
    """
    reason = not_fitted_reason(r)
    if reason is not None:
        return {"Estimate (log₂)": reason, "SE": EM, "df": EM, "t": EM,
                "P (FDR)": EM, "Sig.": stars_or_ns(r["q_fdr"])}
    return {
        "Estimate (log₂)": f"{r['estimate']:+.3f}",
        "SE":      fmt_num(r["se"], 3),
        "df":      fmt_num(r["df"], 1),
        "t":       fmt_num(r["stat"], 2),
        "P (FDR)": fmt_p(r["q_fdr"]),
        "Sig.":    stars_or_ns(r["q_fdr"]),
    }


def count_cells(r):
    """n / n arousal / animals / random-effects, in the order every panel shows them."""
    return {
        "n":               f"{int(r['n']):,}",
        "n arousal":       f"{int(r['n_arousal']):,}",
        "Animals":         f"{int(r['n_animals'])}",
        "Random effects":  str(r["re_struct"]),
    }


# --- Panel builders -------------------------------------------------------
def build_panel_a(df):
    """Per cortical area, every stimulus pooled (figure panel B)."""
    b = df[df["panel"] == "B"].copy()
    b["_rank"] = b["region"].map({r: i for i, r in enumerate(REGION_ORDER)}).fillna(99)
    b = b.sort_values("_rank")

    rows = []
    for _, r in b.iterrows():
        rows.append({"Region": r["region"], **count_cells(r), **stat_cells(r)})
    return pd.DataFrame(rows)


def build_panel_b(df):
    """Per cortical area x stimulus (figure panel C), grouped by area."""
    c = df[df["panel"] == "C"].copy()
    c["_rrank"] = c["region"].map({r: i for i, r in enumerate(REGION_ORDER)}).fillna(99)
    c["_srank"] = c["stim"].map({s: i for i, s in enumerate(STIM_ORDER)}).fillna(99)
    c = c.sort_values(["_rrank", "_srank"])

    rows = []
    for _, r in c.iterrows():
        rows.append({"Region": r["region"], "Stimulus": r["stim"],
                     **count_cells(r), **stat_cells(r)})
    return pd.DataFrame(rows)


def build_panel_c(df):
    """Per anatomical family, unit-weighted (figure panel D)."""
    d = df[df["panel"] == "D"].copy()
    d["_rank"] = d["region"].map({f: i for i, f in enumerate(FAMILY_ORDER)}).fillna(99)
    d = d.sort_values("_rank")

    rows = []
    for _, r in d.iterrows():
        rows.append({"Family": FAMILY_LABEL.get(r["region"], r["region"]),
                     **count_cells(r), **stat_cells(r)})
    return pd.DataFrame(rows)


# --- DOCX panel writer ----------------------------------------------------
def add_panel(doc, header_text, df_panel, left_cols=None, group_col=None,
              italic_headers=None):
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    THIN = {"val": "single", "sz": "4", "color": "000000"}
    NONE_B = {"val": "nil"}
    left_cols = left_cols or set()
    italic_headers = italic_headers or set()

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

    h = doc.add_paragraph()
    hr = h.add_run(header_text)
    hr.bold = True
    hr.italic = True
    hr.font.size = Pt(9)
    h.paragraph_format.space_before = Pt(8)
    h.paragraph_format.space_after = Pt(2)

    if df_panel is None or len(df_panel) == 0:
        empty = doc.add_paragraph()
        empty.add_run("(no data available)").italic = True
        return

    ncols = len(df_panel.columns)
    nrows = len(df_panel) + 1
    t = doc.add_table(rows=nrows, cols=ncols)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER

    for j, col in enumerate(df_panel.columns):
        cell = t.rows[0].cells[j]
        cell.text = ""
        run = cell.paragraphs[0].add_run(col)
        run.bold = True
        run.font.size = Pt(8)
        if col in italic_headers:
            run.italic = True
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    prev_g = None
    for i, (_, rd) in enumerate(df_panel.iterrows()):
        for j, col in enumerate(df_panel.columns):
            cell = t.rows[i + 1].cells[j]
            val = str(rd[col]) if pd.notna(rd[col]) else ""
            if val == "nan":
                val = ""
            # repeated group key is written once, so the eye runs down the stimuli
            if group_col and col == group_col:
                if val == prev_g:
                    val = ""
                else:
                    prev_g = val
            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
                p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if col in left_cols
                               else WD_ALIGN_PARAGRAPH.CENTER)

    for i, row in enumerate(t.rows):
        for cell in row.cells:
            edges = {"left": NONE_B, "right": NONE_B,
                     "top":    THIN if i <= 1 else NONE_B,
                     "bottom": THIN if (i == 0 or i == nrows - 1) else NONE_B}
            set_cell_border(cell, **edges)

    if group_col:
        prev_gg = None
        for i, (_, rd) in enumerate(df_panel.iterrows()):
            cur_g = rd[group_col]
            if prev_gg is not None and cur_g != prev_gg:
                for cell in t.rows[i + 1].cells:
                    set_cell_border(cell, top=THIN)
            prev_gg = cur_g


# --- Save -----------------------------------------------------------------
def save_docx(panel_a, panel_b, panel_c, n_not_fitted, out_path):
    from docx import Document
    from docx.shared import Inches, Pt

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(8)

    section = doc.sections[0]
    section.page_width = Inches(11)
    section.page_height = Inches(8.5)
    section.left_margin = Inches(0.5)
    section.right_margin = Inches(0.5)
    section.top_margin = Inches(0.6)
    section.bottom_margin = Inches(0.6)

    tp = doc.add_paragraph()
    tr = tp.add_run("Table S14. ")
    tr.bold = True
    tr.font.size = Pt(10)
    tp.add_run(
        "Pre-stimulus firing rate on REM trials that ended in arousal, by cortical "
        "area, by area × stimulus, and by anatomical family (linear mixed models, "
        "Benjamini–Hochberg FDR-corrected within panel)."
    ).font.size = Pt(10)
    tp.paragraph_format.space_after = Pt(6)

    add_panel(doc, "A. Per cortical area (all stimuli pooled)", panel_a,
              left_cols={"Region", "Random effects", "Estimate (log₂)"},
              italic_headers={"P (FDR)", "t", "n"})
    add_panel(doc, "B. Per cortical area × stimulus", panel_b,
              left_cols={"Region", "Stimulus", "Random effects", "Estimate (log₂)"},
              group_col="Region",
              italic_headers={"P (FDR)", "t", "n"})
    add_panel(doc, "C. Per anatomical family (unit-weighted)", panel_c,
              left_cols={"Family", "Random effects", "Estimate (log₂)"},
              italic_headers={"P (FDR)", "t", "n"})

    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(8)
    fr = fn.add_run(
        "Linear mixed models (lme4/lmerTest) on log₂ pre-stimulus population "
        "firing rate, fitted separately within each cortical area (panels A and B) and "
        "within each anatomical family (panel C). The reported contrast is always "
        "arousal − asleep, on the log₂ scale, so a NEGATIVE estimate means "
        "LOWER pre-stimulus activity on trials that ended in arousal. "
        "Degrees of freedom are Satterthwaite where the fit is a linear mixed model. "
        "Rows fitted as binomial GLMMs are estimated by Laplace approximation and "
        "report a Wald z with no finite denominator df, shown as an em dash; the "
        "statistic column is headed accordingly. "
        "Random effects: the fitted structure is reported per row rather than assumed, "
        "because each model keeps the richest structure that converged without a "
        "singular fit, descending (outcome | animal) + (1 | sep) → (1 | animal) + "
        "(1 | sep) → (1 | animal), where sep denotes a unique probe–session "
        "combination; which rung a row reached is part of its result. "
        "Panel A pools every stimulus, including movie, because the comparison concerns "
        "what preceded an arousal rather than which stimulus followed it; panel B is the "
        "click / flash / puff grid only, so its per-area n do not sum to panel A's. "
        "Panel B contrasts are taken within stimulus by estimated marginal means from "
        "one model per area, which lets sparse cells borrow strength through the shared "
        "animal and probe terms. Panel C fits the trial × region rows weighted by "
        "n_units, preserving the unit weighting of the figure's per-animal family rate "
        "while animals and probes enter as random effects instead of being averaged "
        "away first. "
        f"{n_not_fitted} rows could not be fitted and are retained, marked with the "
        "reason in place of an estimate, so that coverage is not overstated; their "
        "significance marker is an em dash, not 'n.s.'. "
        "n, trials entering the model (in panel C, where the trial × region rows "
        "are kept, trial × region observations). n arousal, of those, the ones "
        "that ended in arousal. "
        "P (FDR), Benjamini–Hochberg-corrected P within the panel's own family: "
        "the cortical areas that yielded a P in panel A (VISl was not fitted and so "
        "contributes nothing to the correction), the area × stimulus cells (panel B), "
        "and the three anatomical families (panel C), each corrected separately. "
        "*, P < 0.05; **, P < 0.01; ***, P < 0.001; n.s., not significant; "
        "—, not estimated."
    )
    fr.font.size = Pt(7.5)
    fr.italic = True

    doc.save(out_path)
    print(f"✓ DOCX saved: {out_path}")


def save_csv(panel_a, panel_b, panel_c, out_path):
    """One long CSV, panel-keyed, carrying exactly the rendered rows."""
    combined = pd.concat(
        [panel_a.assign(panel="A"), panel_b.assign(panel="B"), panel_c.assign(panel="C")],
        ignore_index=True,
    )
    # the three panels key their rows differently, so the union carries blanks; put the
    # three key columns up front rather than wherever the concat happened to leave them
    lead = ["panel", "Region", "Stimulus", "Family"]
    cols = lead + [c for c in combined.columns if c not in lead]
    combined[cols].to_csv(out_path, index=False)
    print(f"✓ CSV saved: {out_path} ({len(combined)} rows)")
    return combined


# --- Main -----------------------------------------------------------------
def main():
    print(f"Reading from: {R_DIR}")
    if not IN_CSV.exists():
        sys.exit(f"Not found: {IN_CSV}\n  Run code/analysis/14_arousal_prestim_lmm.R first.")
    df = pd.read_csv(IN_CSV)
    print(f"  Loaded {IN_CSV.name}: {len(df)} rows")

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        sys.exit(f"{IN_CSV.name} is missing required column(s): {missing}\n"
                 f"  Present: {list(df.columns)}\n"
                 f"  Re-run code/analysis/14_arousal_prestim_lmm.R.")

    # One contrast throughout; anything else would make the sign convention in the
    # footnote a lie, so refuse rather than render it.
    contrasts = sorted(df["contrast"].astype(str).unique())
    if contrasts != ["arousal - asleep"]:
        sys.exit(f"Unexpected contrast(s) in {IN_CSV.name}: {contrasts}")

    panel_a = build_panel_a(df)
    panel_b = build_panel_b(df)
    panel_c = build_panel_c(df)
    print(f"  Panel A: {len(panel_a)} rows | Panel B: {len(panel_b)} rows | "
          f"Panel C: {len(panel_c)} rows")

    n_in = len(panel_a) + len(panel_b) + len(panel_c)
    if n_in != len(df):
        sys.exit(f"{len(df)} input rows but {n_in} rendered — a panel label is "
                 f"unaccounted for: {sorted(df['panel'].unique())}")

    n_not_fitted = int(sum(not_fitted_reason(r) is not None for _, r in df.iterrows()))
    print(f"  Not fitted: {n_not_fitted} row(s)")
    for _, r in df.iterrows():
        reason = not_fitted_reason(r)
        if reason is not None:
            print(f"    panel {r['panel']}  {r['region']} / {r['stim']}: {reason}")

    try:
        from docx import Document  # noqa: F401
    except ImportError:
        print("python-docx not installed — run: pip install python-docx")
        return

    save_csv(panel_a, panel_b, panel_c, CSV_OUT)
    save_docx(panel_a, panel_b, panel_c, n_not_fitted, DOCX_OUT)

    with pd.option_context("display.max_colwidth", 32, "display.width", 220):
        print("\nPanel A (per cortical area):")
        print(panel_a.to_string(index=False))
        print("\nPanel C (per anatomical family):")
        print(panel_c.to_string(index=False))


if __name__ == "__main__":
    main()
