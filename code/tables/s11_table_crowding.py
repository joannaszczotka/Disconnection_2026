"""
Table S11: REM crowding and sensory discriminability (linear mixed models, lme4).

Backs fig. S24 panel E, which draws the wake -> REM drop in discriminability and the
dose-response on the crowding index but carries no inferential statistic of its own.
Every star on that panel is one row here.

Two panels, matching the two model families in 15_crowding_lmm.R:

    A. State contrast (REM vs wake) within each anatomical tier, fitted over every
       wake responder with the wake/REM pairing carried by a random intercept on the
       neuron-stimulus. Four rows: AUROC and d', cortex and brainstem.
    B. Crowding dose-response: REM discriminability against the z-scored crowding
       index C, the z-scored wake discriminability, tier and the z-scored wake peak
       latency, on the C >= 0 subset. Eight rows: four terms x two outcomes.

The random-effects structure is a reported column, not an implementation note: the R
script walks a ladder and keeps the richest non-singular rung, so which rung was
actually reached differs between rows and is part of the result.

Reads:  data/r_stats/<artifact>/crowding/crowding_contrasts.csv
          (code/analysis/15_crowding_lmm.R)
Writes: tables/<artifact>/table_s11_crowding.csv
        tables/<artifact>/table_s11_crowding.docx
"""

import sys
from pathlib import Path

import pandas as pd

# ── Paths ───────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
R_DIR = _cfg.R_STATS / "crowding"
TABLES_DIR = _cfg.TAB_DIR
TABLES_DIR.mkdir(parents=True, exist_ok=True)

IN_CSV   = R_DIR / "crowding_contrasts.csv"
CSV_OUT  = TABLES_DIR / "table_s11_crowding.csv"
DOCX_OUT = TABLES_DIR / "table_s11_crowding.docx"

# Everything the table reads. A missing column means the R script changed shape, and
# a quietly blank column would look like a missing result rather than a broken chain.
REQUIRED_COLS = ["outcome", "term", "n", "n_animals", "re_struct",
                 "estimate", "se", "df", "stat", "p", "q_fdr"]

# ── Labels ──────────────────────────────────────────────────────────────────
OUTCOME_ORDER  = ["AUROC", "dprime"]
OUTCOME_LABELS = {"AUROC": "AUROC", "dprime": "d′"}

# Panel A: the tier is glued onto the term in R ("state_REM_vs_wake:cortex"); it gets
# its own column here so the contrast reads the same on every row.
TIER_ORDER  = ["cortex", "brainstem"]
TIER_LABELS = {"cortex": "Cortex", "brainstem": "Brainstem"}
STATE_TERM  = "state_REM_vs_wake"

# Panel B: raw model terms, in the order the covariates are argued for in the R script.
PRED_ORDER  = ["Cz", "Wz", "tierbrainstem", "latz"]
PRED_LABELS = {
    "Cz":            "Crowding index C (per 1 SD)",
    "Wz":            "Wake discriminability (per 1 SD)",
    "tierbrainstem": "Tier: brainstem vs cortex",
    "latz":          "Wake peak latency (per 1 SD)",
}

# re_struct values that mean the ladder never landed. Compared case-insensitively.
NOT_FITTED_RE = {"insufficient", "failed", "", "nan", "none", "na"}

EMDASH = "—"


# ── Format helpers ──────────────────────────────────────────────────────────
def fmt_p(p):
    """Three decimals, except where that would round across a star threshold.

    q = 0.0496 is significant and carries a star, but prints as "0.050" at three
    decimals, so the row reads as a star sitting next to a non-significant number.
    Where rounding would cross 0.05, 0.01 or 0.001, show the extra digit instead.
    """
    if pd.isna(p):
        return EMDASH
    if p < 0.001:
        return "<0.001"
    for thr in (0.05, 0.01):
        if p < thr and float(f"{p:.3f}") >= thr:
            return f"{p:.4f}"
    return f"{p:.3f}"


def stars_or_ns(q):
    """Significance as a MARKER, from the FDR-corrected q. A NaN q is not a null
    result -- it means no test was taken -- so it renders as an em dash."""
    if pd.isna(q):
        return EMDASH
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return "n.s."


def fmt_num(v, nd):
    return EMDASH if pd.isna(v) else f"{v:.{nd}f}"


def fmt_int(v):
    return EMDASH if pd.isna(v) else f"{int(v):,}"


def fit_failure(row):
    """Reason this row carries no fit, or None if it was fitted.

    A contrast the model could not reach is still a row of the table: dropping it
    would report the covered cells as if they were all of them."""
    if row is None:
        return "absent from contrasts CSV"
    re_s = str(row["re_struct"]).strip()
    if re_s.lower() in NOT_FITTED_RE:
        return f"re_struct = {re_s or 'missing'}"
    if pd.isna(row["estimate"]):
        return "no estimate returned"
    return None


# ── Input ───────────────────────────────────────────────────────────────────
def load_df():
    if not IN_CSV.exists():
        sys.exit(
            f"\nMissing input CSV: {IN_CSV}\n"
            f"Run the R script first:  Rscript code/analysis/15_crowding_lmm.R\n"
        )
    df = pd.read_csv(IN_CSV)
    if df.empty:
        sys.exit(f"Input CSV is empty: {IN_CSV}")
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        sys.exit(
            f"\n{IN_CSV} is missing required column(s): {', '.join(missing)}\n"
            f"  present: {', '.join(df.columns)}\n"
            f"  15_crowding_lmm.R must have changed shape -- fix it there, not here.\n"
        )
    print(f"  Loaded {IN_CSV.name}: {len(df)} rows")
    return df


def pick(df, outcome, term):
    """The single row for this (outcome, term), or None if the R script wrote none."""
    hit = df[(df["outcome"] == outcome) & (df["term"] == term)]
    if len(hit) > 1:
        sys.exit(f"\n{IN_CSV}: {len(hit)} rows for ({outcome}, {term}); expected 1.\n")
    return None if len(hit) == 0 else hit.iloc[0]


# ── Row builder (shared by both panels) ─────────────────────────────────────
def make_row(row, outcome, term, extra):
    """One display record. `extra` carries the panel-specific leading columns.

    Numbers come straight off the CSV; nothing here recomputes or re-rounds a
    statistic, and an unfitted row keeps its place with every cell an em dash."""
    why = fit_failure(row)
    rec = dict(extra)
    rec.update({
        "n":              EMDASH if why else fmt_int(row["n"]),
        "Animals":        EMDASH if why else fmt_int(row["n_animals"]),
        "Random effects": (f"not fitted ({why})" if why else str(row["re_struct"])),
        "Estimate":       EMDASH if why else fmt_num(row["estimate"], 4),
        "SE":             EMDASH if why else fmt_num(row["se"], 4),
        "df":             EMDASH if why else fmt_num(row["df"], 1),
        "t":              EMDASH if why else fmt_num(row["stat"], 2),
        "P (FDR)":        EMDASH if why else fmt_p(row["q_fdr"]),
        "Sig.":           EMDASH if why else stars_or_ns(row["q_fdr"]),
    })
    # The tidy CSV keeps the raw term and the unformatted numbers alongside the
    # display strings, so the .docx can be checked against it without re-reading R.
    tidy = {
        "outcome":    outcome,
        "term":       term,
        "re_struct":  "" if row is None else row["re_struct"],
        "fitted":     int(why is None),
        "not_fitted_reason": why or "",
        "n":          None if row is None else row["n"],
        "n_animals":  None if row is None else row["n_animals"],
        "estimate":   None if row is None else row["estimate"],
        "se":         None if row is None else row["se"],
        "df":         None if row is None else row["df"],
        "stat":       None if row is None else row["stat"],
        "p":          None if row is None else row["p"],
        "q_fdr":      None if row is None else row["q_fdr"],
    }
    return rec, tidy, why


# ── Panel builders ──────────────────────────────────────────────────────────
def build_panel_a(df):
    """State contrast (REM vs wake), one row per outcome x tier."""
    rows, tidy, failures = [], [], []
    for oc in OUTCOME_ORDER:
        for tier in TIER_ORDER:
            term = f"{STATE_TERM}:{tier}"
            rec, td, why = make_row(
                pick(df, oc, term), oc, term,
                {"Outcome":  OUTCOME_LABELS[oc],
                 "Tier":     TIER_LABELS[tier],
                 "Contrast": "REM − wake"},
            )
            rows.append(rec)
            tidy.append(dict(td, panel="A", tier=tier,
                             term_label=f"REM − wake, {TIER_LABELS[tier]}"))
            if why:
                failures.append(f"A/{oc}/{tier}: {why}")
    return pd.DataFrame(rows), tidy, failures


def build_panel_b(df):
    """Crowding dose-response, one row per outcome x predictor."""
    rows, tidy, failures = [], [], []
    for oc in OUTCOME_ORDER:
        for term in PRED_ORDER:
            rec, td, why = make_row(
                pick(df, oc, term), oc, term,
                {"Outcome": OUTCOME_LABELS[oc],
                 "Term":    PRED_LABELS[term]},
            )
            rows.append(rec)
            tidy.append(dict(td, panel="B", tier="", term_label=PRED_LABELS[term]))
            if why:
                failures.append(f"B/{oc}/{term}: {why}")
    return pd.DataFrame(rows), tidy, failures


# ── DOCX panel writer ───────────────────────────────────────────────────────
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


def save_docx(panel_a, panel_b, n_rows, n_not_fitted, out_path):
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
    tr = tp.add_run("Table S11. ")
    tr.bold = True
    tr.font.size = Pt(10)
    tp.add_run(
        "Crowding and the loss of sensory discriminability in REM "
        "(linear mixed models, Benjamini–Hochberg FDR-corrected)."
    ).font.size = Pt(10)
    tp.paragraph_format.space_after = Pt(6)

    add_panel(doc, "A. State contrast: REM vs wake, within tier", panel_a,
              left_cols={"Outcome", "Tier", "Contrast", "Random effects"},
              group_col="Outcome",
              italic_headers={"P (FDR)", "t", "n"})
    add_panel(doc, "B. Crowding dose-response: REM discriminability on the "
                   "crowding index and covariates", panel_b,
              left_cols={"Outcome", "Term", "Random effects"},
              group_col="Outcome",
              italic_headers={"P (FDR)", "t", "n"})

    # Coverage first: the reader should not have to count rows to learn whether any
    # cell went unfitted.
    if n_not_fitted:
        coverage = (f"{n_not_fitted} of {n_rows} rows could not be fitted and are "
                    "shown with every statistic as an em dash and the reason in the "
                    "random-effects column, rather than omitted. ")
    else:
        coverage = (f"All {n_rows} rows shown correspond to a fitted contrast "
                    "(0 not fitted); a row the ladder could not reach would appear "
                    "here marked as not fitted, not be dropped. ")

    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(8)
    fr = fn.add_run(
        "Linear mixed models fitted with lme4 and tested with lmerTest; degrees of "
        "freedom and P-values from the Satterthwaite approximation. "
        "Panel A: value ~ state + random effects, fitted separately within each "
        "outcome × tier over every wake responder (not the crowding subset), "
        "with the wake/REM pairing carried by a random intercept on the "
        "neuron-stimulus rather than by collapsing to a difference; the estimate is "
        "REM minus wake. "
        "Panel B: REM discriminability ~ C + wake discriminability + tier + wake peak "
        "latency + random effects, on the C ≥ 0 subset, where C is the crowding "
        "index (the rise of REM pre-stimulus firing expressed in units of the wake "
        "response increment). Continuous predictors are z-scored, so each slope reads "
        "as the change in REM discriminability per 1 SD. C and latency are z-scored "
        "over the full staged frame and the wake covariate within the fitted subset, "
        "so the slopes are not on an identical footing; the tier term contrasts "
        "brainstem against cortex. "
        "Random effects: each panel walks its own ladder and keeps the richest "
        "structure that converged without a singular fit, reported per row in the "
        "random-effects column since it differs between rows and conditions the "
        "standard errors. Where no rung of the panel A ladder was non-singular the "
        "last rung is retained and tagged [boundary]; ns denotes the neuron-stimulus. "
        "P (FDR), Benjamini–Hochberg-corrected q, taken within outcome — "
        "the six AUROC rows (panels A and B together) form one family and the six "
        "d′ rows the other. Significance markers are read from this corrected q. "
        "In panel A, d′ rows exclude neurons whose pre-stimulus SD is below "
        "1 × 10⁻³, where d′ is undefined rather than large, and the surviving d′ "
        "values are winsorised at the 1st and 99th percentiles, pooled across states "
        "so wake and REM are treated identically. Panel B is fitted on untreated d′, "
        "so its wake-discriminability covariate is dominated by a heavy tail and the "
        "d′ slopes there are, in practice, unadjusted for wake discriminability; the "
        "AUROC slopes are not affected. AUROC is bounded in [0,1] and is left "
        "untouched throughout. "
        + coverage +
        "n counts the rows entering each fit, which differ in kind between the "
        "panels: panel A is long-format and carries two rows per neuron-stimulus "
        "(one wake, one REM), panel B one row per neuron-stimulus. Animals, animals "
        "contributing to the fit. SE, standard error. "
        "*, q < 0.05; **, q < 0.01; ***, q < 0.001; n.s., not significant; "
        "—, no test taken."
    )
    fr.font.size = Pt(7.5)
    fr.italic = True

    doc.save(out_path)
    return out_path


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    print(f"Reading from: {R_DIR}")
    df = load_df()

    panel_a, tidy_a, fail_a = build_panel_a(df)
    panel_b, tidy_b, fail_b = build_panel_b(df)
    failures = fail_a + fail_b

    tidy = pd.DataFrame(tidy_a + tidy_b)
    cols = ["panel", "outcome", "term", "term_label", "tier", "n", "n_animals",
            "re_struct", "fitted", "not_fitted_reason",
            "estimate", "se", "df", "stat", "p", "q_fdr"]
    tidy = tidy[cols]
    tidy["sig"] = tidy["q_fdr"].apply(stars_or_ns)
    tidy.to_csv(CSV_OUT, index=False)

    print(f"Panel A: {len(panel_a)} rows | Panel B: {len(panel_b)} rows "
          f"| CSV: {len(tidy)} rows")
    print(f"Not fitted: {len(failures)} of {len(tidy)}")
    for f in failures:
        print(f"  not fitted  {f}")

    # Any input row neither panel claims is a silent coverage gap -- say so.
    claimed = set(zip(tidy["outcome"], tidy["term"]))
    orphan = [(o, t) for o, t in zip(df["outcome"], df["term"])
              if (o, t) not in claimed]
    if orphan:
        print(f"  WARNING: {len(orphan)} input row(s) not rendered: {orphan}")

    print(f"Saved {CSV_OUT}")
    print(f"Saved {save_docx(panel_a, panel_b, len(tidy), len(failures), DOCX_OUT)}")

    with pd.option_context("display.max_colwidth", 34, "display.width", 240):
        print("\nPanel A:")
        print(panel_a.to_string(index=False))
        print("\nPanel B:")
        print(panel_b.to_string(index=False))


if __name__ == "__main__":
    main()
