"""
Table S8 (combined): Population classification GLMM results — SLOPE REVISION.

Reads the suffixed R outputs from data/r_stats/popclass/ (produced by the
revised 8_unit_classes_glmm.R, which writes *_slope.csv) and produces ONE
combined DOCX containing all sub-tables:

    S8a: Pairwise state contrasts (primary bs1sd threshold, log-odds)
    S8b: Estimated marginal means as probabilities by state
    S8c: state x stimulus Wald Type-III chi-squared
    S8d: Pairwise state contrasts within each stimulus modality
    S8e: Robustness check — p95 threshold contrasts vs bs1sd
    S8f: Random-effects structure retained per fit (convergence audit),
         now including whether the state slope converged and the Pearson
         overdispersion ratio of each retained fit
    S8g: NEW — sensitivity of the state contrasts to the random-effects
         specification (prior intercept-only structure vs. the state-slope
         structure adopted here). Shows that significance is preserved while
         the inflated test statistics from trial-level pseudoreplication are
         corrected.

This is the slope-revision counterpart of table_s8_popclass_glmm.py. It does
NOT overwrite the previous DOCX: it writes table_s8_popclass_glmm_slope.docx.

The footnotes here describe the ACTUAL fitted model:
    cbind(n_<class>, n_active_trials - n_<class>) ~ state
        + (1|neuron_uid) + (1|subject) + (1 + state | sep_stim)
i.e. a by-(probe x stimulus) random SLOPE for state (matching the structure
validated in Table S4A), so the contrast SE reflects between-unit variability
in the state effect rather than total trial count. The previous version's
footnotes described an intercept-only structure and are no longer accurate.

Inputs (data/r_stats/popclass/, IN_SUFFIX = "_slope"):
    popclass_glmm_contrasts_slope.csv
    popclass_glmm_emmeans_slope.csv
    popclass_glmm_by_stim_slope.csv
    popclass_glmm_anova_<class>_slope.csv     (one per class)
    popclass_glmm_convergence_slope.csv
    popclass_glmm_baseline_vs_slope_slope.csv (for S8g; optional)

Output:
    tables/table_s8_popclass_glmm_slope.docx
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# --- Paths ----------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
import sys as _sp, pathlib as _pp
_sp.path.insert(0, str(_pp.Path(__file__).resolve().parent))
from _page import portrait_1in

R_DIR = _cfg.R_STATS / "popclass"
TABLES_DIR = _cfg.TAB_DIR
TABLES_DIR.mkdir(parents=True, exist_ok=True)

IN_SUFFIX = "_slope"     # matches OUT_SUFFIX in 8_unit_classes_glmm.R
OUT_SUFFIX = "_slope"
OUT_PATH = TABLES_DIR / f"table_s8_popclass_glmm{OUT_SUFFIX}.docx"
# CSV sibling (added 2026-11-20). This table is a COMPOSITE: panels a-g are seven
# different dataframes built from five R outputs, which is why it had no .csv while
# every other table producer emits one. The sibling is the union of those panels with
# a leading `panel` column, so a reader can diff the release against the DOCX.
CSV_OUT  = TABLES_DIR / f"table_s8_popclass_glmm{OUT_SUFFIX}.csv"

# Never silently clobber the output DOCX on a re-run.
OVERWRITE_OUTPUT = True   # 2026-11-12: was False, which silently wrote a
# timestamped sibling instead of the real table. A re-render then left the STALE
# file under the expected name -- after the portrait/1in pass, table_s8*.docx was
# still the old landscape version while the new one sat beside it unnoticed.

# --- Constants ------------------------------------------------------------
CLASSES = ["persister", "newcomer", "early_only", "ongoer"]
CLASS_LABELS = {
    "persister":  "Persister",
    "newcomer":   "Newcomer",
    "early_only": "Early-only",
    "ongoer":     "Ongoer",
}


# --- Format helpers -------------------------------------------------------
def fmt_p(p):
    if pd.isna(p):
        return "\u2014"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def fmt_star(p):
    if pd.isna(p):
        return ""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""


def as_bool(x):
    """Robustly parse R/pandas booleans, incl. the strings 'TRUE'/'FALSE'."""
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if pd.isna(x):
        return False
    if isinstance(x, (int, float, np.integer, np.floating)):
        return bool(x)
    return str(x).strip().lower() in {"true", "yes", "1", "t", "y"}


def fmt_ratio(x, nd=2):
    if pd.isna(x):
        return "\u2014"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "\u2014"


def load_if_exists(path, what=""):
    if path.exists():
        df = pd.read_csv(path)
        print(f"  Loaded {path.name}: {len(df)} rows; columns: {list(df.columns)}")
        return df
    print(f"  Missing: {path.name}")
    return None


def pick_col(df, candidates):
    """Return the first column in candidates that exists in df, else None."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def order_classes(df, class_col="class"):
    df = df.copy()
    df["_ord"] = df[class_col].map({c: i for i, c in enumerate(CLASSES)})
    return df.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)


# --- Sub-table builders ---------------------------------------------------
def build_s7a(contrasts):
    """Primary bs1sd pairwise state contrasts (log-odds)."""
    df = contrasts[contrasts["threshold"] == "bs1sd"].copy()
    df = order_classes(df)
    col_z = pick_col(df, ["z.ratio", "z_ratio", "z.value", "statistic"]) or "z.ratio"
    rows = [{
        "Population class": CLASS_LABELS.get(r["class"], r["class"]),
        "Contrast":         r["contrast"],
        "\u03b2 (log-odds)": f"{r['estimate']:+.4f}",
        "SE":               f"{r['SE']:.4f}",
        "z":                f"{r[col_z]:+.2f}",
        "P (FDR)":          fmt_p(r["p.value"]),
        "Sig.":             r.get("sig", "") or fmt_star(r["p.value"]),
    } for _, r in df.iterrows()]
    return pd.DataFrame(rows)


def build_s7b(emmeans):
    """EMMs as back-transformed probabilities."""
    df = emmeans[emmeans["threshold"] == "bs1sd"].copy()
    df = order_classes(df)
    col_prob = pick_col(df, ["prob", "response", "rate", "emmean"])
    col_lo = pick_col(df, ["asymp.LCL", "lower.CL", "lwr"])
    col_hi = pick_col(df, ["asymp.UCL", "upper.CL", "upr"])
    if col_prob is None or col_lo is None or col_hi is None:
        raise KeyError(
            f"Couldn't find expected EMM columns in {list(df.columns)}; "
            f"got prob={col_prob}, lo={col_lo}, hi={col_hi}"
        )
    rows = [{
        "Population class": CLASS_LABELS.get(r["class"], r["class"]),
        "State":            r["state"],
        "Probability":      f"{r[col_prob]:.4f}",
        "SE":               f"{r['SE']:.4f}",
        "95% CI lower":     f"{r[col_lo]:.4f}",
        "95% CI upper":     f"{r[col_hi]:.4f}",
    } for _, r in df.iterrows()]
    return pd.DataFrame(rows)


def build_s7c(anova):
    """Type III Wald chi-squared from car::Anova on glmer interaction model."""
    df = anova.copy()
    col_chi = pick_col(df, ["Chisq", "LR Chisq", "Wald Chisq", "F", "F value"])
    col_p   = pick_col(df, ["Pr(>Chisq)", "Pr(>|Chi|)", "Pr(>F)", "Pr..F."])
    col_df  = pick_col(df, ["Df", "NumDF", "df"])
    if col_chi is None or col_p is None:
        raise KeyError(
            f"Couldn't find ANOVA columns in {list(df.columns)}; "
            f"got chi={col_chi}, p={col_p}, df={col_df}"
        )
    rows = []
    for _, r in df.iterrows():
        term = str(r.get("Term", "")).strip()
        if not term or "Intercept" in term:
            continue
        rows.append({
            "Population class": CLASS_LABELS.get(r.get("class", ""), r.get("class", "")),
            "Term":             term,
            "df":               f"{r[col_df]:.0f}" if pd.notna(r[col_df]) else "\u2014",
            "\u03c7\u00b2":     f"{r[col_chi]:.3f}" if pd.notna(r[col_chi]) else "\u2014",
            "P":                fmt_p(r[col_p]),
            "Sig.":             fmt_star(r[col_p]),
        })
    return pd.DataFrame(rows)


def build_s7d(by_stim):
    """Pairwise state contrasts within each stimulus."""
    df = by_stim[by_stim["threshold"] == "bs1sd"].copy()
    df = order_classes(df)
    col_z = pick_col(df, ["z.ratio", "z_ratio", "z.value", "statistic"]) or "z.ratio"
    rows = [{
        "Population class": CLASS_LABELS.get(r["class"], r["class"]),
        "Stimulus":         r.get("stimulus", "\u2014"),
        "Contrast":         r["contrast"],
        "\u03b2 (log-odds)": f"{r['estimate']:+.4f}",
        "SE":               f"{r['SE']:.4f}",
        "z":                f"{r[col_z]:+.2f}",
        "P (FDR)":          fmt_p(r["p.value"]),
        "Sig.":             r.get("sig", "") or fmt_star(r["p.value"]),
    } for _, r in df.iterrows()]
    return pd.DataFrame(rows)


def build_s7e(contrasts):
    """Robustness: p95 threshold contrasts side-by-side with bs1sd significance."""
    primary = contrasts[contrasts["threshold"] == "bs1sd"].copy()
    p95 = contrasts[contrasts["threshold"] == "p95"].copy()
    primary_sig = {(r["class"], r["contrast"]): r.get("sig", "") or fmt_star(r["p.value"])
                   for _, r in primary.iterrows()}
    p95 = order_classes(p95)
    col_z = pick_col(p95, ["z.ratio", "z_ratio", "z.value", "statistic"]) or "z.ratio"
    rows = [{
        "Population class": CLASS_LABELS.get(r["class"], r["class"]),
        "Contrast":         r["contrast"],
        "\u03b2 (log-odds)": f"{r['estimate']:+.4f}",
        "SE":               f"{r['SE']:.4f}",
        "z":                f"{r[col_z]:+.2f}",
        "P (FDR)":          fmt_p(r["p.value"]),
        "p95 Sig.":         r.get("sig", "") or fmt_star(r["p.value"]),
        "bs1sd Sig.":       primary_sig.get((r["class"], r["contrast"]), "\u2014"),
    } for _, r in p95.iterrows()]
    return pd.DataFrame(rows)


def build_s7f(convergence):
    """Random-effects structure retained per fit, with slope flag + overdispersion."""
    df = convergence.copy()
    df["_ord"] = df["class"].map({c: i for i, c in enumerate(CLASSES)}).fillna(99)
    df["_thr"] = df["threshold"].map({"bs1sd": 0, "p95": 1}).fillna(2)
    df["_an"]  = df["analysis"].map({"state_only": 0, "state_x_stim": 1}).fillna(2)
    df = (df.sort_values(["_ord", "_thr", "_an"])
            .drop(columns=["_ord", "_thr", "_an"])
            .reset_index(drop=True))
    has_slope_col = "has_slope" in df.columns
    has_od_col = "overdisp" in df.columns
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Population class": CLASS_LABELS.get(r["class"], r["class"]),
            "Threshold":        r["threshold"],
            "Analysis":         str(r["analysis"]).replace("_", " "),
            "Random effects retained": (r["re_used"] if pd.notna(r["re_used"])
                                        else "(all failed)"),
            "State slope?":     ("yes" if as_bool(r["has_slope"]) else "no")
                                if has_slope_col else "\u2014",
            "Overdisp.":        fmt_ratio(r["overdisp"]) if has_od_col else "\u2014",
            "Converged":        "yes" if as_bool(r["converged"]) else "no",
            "N rows":           f"{int(r['n_rows']):,}",
        })
    return pd.DataFrame(rows)


def build_s7g(baseline):
    """Before/after: intercept-only (prior) vs state-slope (current) contrasts."""
    df = baseline.copy()
    if "threshold" in df.columns:
        df = df[df["threshold"] == "bs1sd"].copy()
    df = order_classes(df)
    zb = pick_col(df, ["z.ratio_baseline", "z_ratio_baseline", "z_baseline"])
    zs = pick_col(df, ["z.ratio_slope", "z_ratio_slope", "z_slope"])
    seb = pick_col(df, ["SE_baseline"])
    ses = pick_col(df, ["SE_slope"])
    shrink = pick_col(df, ["z_shrink_factor"])
    odb = pick_col(df, ["overdisp_baseline"])
    if zb is None or zs is None:
        raise KeyError(
            f"Couldn't find baseline/slope z columns in {list(df.columns)}"
        )
    rows = []
    for _, r in df.iterrows():
        zb_v, zs_v = r[zb], r[zs]
        if shrink is not None and pd.notna(r[shrink]):
            sh = float(r[shrink])
        elif pd.notna(zb_v) and pd.notna(zs_v) and zs_v != 0:
            sh = abs(zb_v) / abs(zs_v)
        else:
            sh = np.nan
        rows.append({
            "Population class": CLASS_LABELS.get(r["class"], r["class"]),
            "Contrast":         r["contrast"],
            "z (intercept-only)": f"{zb_v:+.2f}" if pd.notna(zb_v) else "\u2014",
            "z (state-slope)":  f"{zs_v:+.2f}" if pd.notna(zs_v) else "\u2014",
            "|z| reduction":    (f"{sh:.1f}\u00d7" if pd.notna(sh) else "\u2014"),
            "SE (int.-only)":   (f"{r[seb]:.4f}" if seb and pd.notna(r[seb]) else "\u2014"),
            "SE (slope)":       (f"{r[ses]:.4f}" if ses and pd.notna(r[ses]) else "\u2014"),
            "Overdisp. (int.-only)": fmt_ratio(r[odb]) if odb else "\u2014",
        })
    return pd.DataFrame(rows)


# --- DOCX section helper --------------------------------------------------
def add_table_section(doc, table_df, title_bold, title_rest, footnote,
                      left_cols=None, group_col=None, italic_headers=None,
                      add_page_break_before=False):
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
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
    dt = doc.add_table(rows=nrows, cols=ncols)
    dt.alignment = WD_TABLE_ALIGNMENT.CENTER

    for j, col_name in enumerate(table_df.columns):
        cell = dt.rows[0].cells[j]
        cell.text = ""
        run = cell.paragraphs[0].add_run(col_name)
        run.bold = True
        run.font.size = Pt(8)
        if col_name in italic_headers:
            run.italic = True
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    prev_group = None
    for i, (_, row_data) in enumerate(table_df.iterrows()):
        for j, col_name in enumerate(table_df.columns):
            cell = dt.rows[i + 1].cells[j]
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
                p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if col_name in left_cols
                               else WD_ALIGN_PARAGRAPH.CENTER)

    for i, row in enumerate(dt.rows):
        for cell in row.cells:
            set_cell_border(
                cell,
                left=NONE_B, right=NONE_B,
                top=THIN if i <= 1 else NONE_B,
                bottom=THIN if (i == 0 or i == nrows - 1) else NONE_B,
            )

    if group_col:
        prev_g = None
        for i, (_, row_data) in enumerate(table_df.iterrows()):
            cur_g = row_data[group_col]
            if prev_g is not None and cur_g != prev_g:
                for cell in dt.rows[i + 1].cells:
                    set_cell_border(cell, top=THIN)
            prev_g = cur_g

    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(6)
    fn_run = fn.add_run(footnote)
    fn_run.font.size = Pt(7.5)
    fn_run.italic = True


# --- Main -----------------------------------------------------------------
def main():
    print(f"Reading from: {R_DIR}  (suffix: {IN_SUFFIX})")
    contrasts = load_if_exists(R_DIR / f"popclass_glmm_contrasts{IN_SUFFIX}.csv", "contrasts")
    emmeans   = load_if_exists(R_DIR / f"popclass_glmm_emmeans{IN_SUFFIX}.csv", "EMMs")
    by_stim   = load_if_exists(R_DIR / f"popclass_glmm_by_stim{IN_SUFFIX}.csv", "by-stim")
    conv      = load_if_exists(R_DIR / f"popclass_glmm_convergence{IN_SUFFIX}.csv", "convergence")
    baseline  = load_if_exists(R_DIR / f"popclass_glmm_baseline_vs_slope{IN_SUFFIX}.csv",
                               "baseline-vs-slope")

    anova_chunks = []
    for cls in CLASSES:
        adf = load_if_exists(R_DIR / f"popclass_glmm_anova_{cls}{IN_SUFFIX}.csv",
                              f"ANOVA for {cls}")
        if adf is not None:
            if "class" not in adf.columns:
                adf["class"] = cls
            anova_chunks.append(adf)
    anova = pd.concat(anova_chunks, ignore_index=True) if anova_chunks else None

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

    _panels = []   # (letter, dataframe) in the order they are written to the DOCX

    # Random-effects description used across footnotes (the ACTUAL fitted model).
    # PAPER TERMS, not column names (2026-11-30). sep_stim was glossed in the S8a
    # footnote but still printed raw, and neuron_uid is a repository identifier.
    RE_PRIMARY = "(1 | neuron) + (1 | subject) + (1 + state | probe \u00d7 stimulus)"
    # Was 80 words of rationale for the random-effects choice. A footnote states the
    # structure; the argument for it belongs in the methods.
    SLOPE_RATIONALE = (
        "The richest converging structure was kept from a fixed ladder; the structure "
        "retained for each fit is reported in Table S8f."
    )

    # S8a
    if contrasts is not None:
        s7a = build_s7a(contrasts)
        _panels.append(("a", s7a))
        add_table_section(
            doc, s7a,
            title_bold="Table S8a. ",
            title_rest=("Pairwise state contrasts for population-class membership "
                        "(per-neuron binomial GLMM, Benjamini-Hochberg FDR-corrected within class)."),
            footnote=(
                "Binomial GLMM per class fitted at the single-neuron level on "
                "per-trial classifications, aggregated to (neuron \u00d7 state \u00d7 "
                "stimulus) binomial counts: class membership out of active trials ~ state + "
                + RE_PRIMARY + ", fitted one class at a time. " + SLOPE_RATIONALE + " "
                "\u03b2, log-odds contrast (test state minus wake on the linear "
                "predictor scale); positive \u03b2 = higher fraction of neurons "
                "in that class. Wald z-tests on contrast estimates; Benjamini-Hochberg FDR "
                "correction within class across the three pairwise contrasts. "
                "Classification threshold: baseline + 1 SD (bs1sd). "
                "W, Wake; N, NREM; R, REM. "
                # WITHIN-TRIAL, not cross-state. This footnote used to read "Persisters,
                # neurons active in both wake and the test state; Newcomers, only in the
                # test state; Early-only, only in wake", which describes a comparison the
                # classifier never makes. build_population_classes.py `classify()` works
                # inside ONE trial: it compares each neuron's above-threshold run against
                # the early/late boundary at EARLY_LATE = 100 ms within RESP_END = 200 ms,
                # and 8_unit_classes_glmm.R then aggregates to one row per
                # (neuron x state x stimulus). A neuron is classified independently in
                # each state, so "in both wake and the test state" is not what is counted.
                # The Ongoer clause was right and is kept, now with its window stated.
                "Persisting, above threshold continuously from the early (0–100 ms) "
                "into the late (100–200 ms) epoch; "
                "Early-only, above threshold early but back to baseline before the late "
                "epoch; "
                "Newcomer, below threshold early and above it late; "
                "Ongoer, above threshold continuously from within the −200–0 ms "
                "pre-stimulus window through the early epoch, regardless of "
                "post-stimulus responsiveness. "
                "*, P (FDR) < 0.05; **, P (FDR) < 0.01; ***, P (FDR) < 0.001."
            ),
            left_cols=common_left | {"Contrast"},
            group_col="Population class",
            italic_headers={"z", "P (FDR)"},
        )

    # S8b
    if emmeans is not None:
        s7b = build_s7b(emmeans)
        _panels.append(("b", s7b))
        add_table_section(
            doc, s7b,
            title_bold="Table S8b. ",
            title_rest=("Estimated marginal probabilities of population-class "
                        "membership by brain state."),
            footnote=(
                "Estimated marginal probabilities (back-transformed from the "
                "linear-predictor scale) from the GLMMs in Table S8a. "
                "CI, 95% confidence interval (Wald). "
                "W, Wake; N, NREM; R, REM."
            ),
            left_cols=common_left | {"State"},
            group_col="Population class",
            add_page_break_before=True,
        )

    # S8c
    if anova is not None and len(anova) > 0:
        s7c = build_s7c(anova)
        if len(s7c) > 0:
            _panels.append(("c", s7c))
            add_table_section(
                doc, s7c,
                title_bold="Table S8c. ",
                title_rest=("Type III Wald \u03c7\u00b2 tests for state \u00d7 "
                            "stimulus interaction on population-class membership."),
                footnote=(
                    "Binomial GLMM with state \u00d7 stimulus fixed effects "
                    "and the same random-effects approach as Table S8a "
                    "(by-(probe \u00d7 stimulus) random slope for state; per-fit "
                    "structure in Table S8f). Type III Wald \u03c7\u00b2 tests "
                    "from car::Anova on the fitted glmer object. "
                    "*, P (FDR) < 0.05; **, P (FDR) < 0.01; ***, P (FDR) < 0.001."
                ),
                left_cols=common_left | {"Term"},
                group_col="Population class",
                italic_headers={"\u03c7\u00b2", "P"},
                add_page_break_before=True,
            )

    # S8d
    if by_stim is not None and len(by_stim) > 0:
        s7d = build_s7d(by_stim)
        if len(s7d) > 0:
            _panels.append(("d", s7d))
            add_table_section(
                doc, s7d,
                title_bold="Table S8d. ",
                title_rest=("Pairwise state contrasts within each stimulus "
                            "(per-neuron binomial GLMM, Benjamini-Hochberg FDR-corrected within "
                            "stimulus)."),
                footnote=(
                    "Simple state effects within each stimulus from the state "
                    "\u00d7 stimulus GLMM (Table S8c). \u03b2, log-odds contrast; "
                    "positive \u03b2 = higher fraction of neurons in that class. "
                    "Benjamini-Hochberg FDR correction applied within each stimulus across the "
                    "three pairwise state contrasts. "
                    "*, P (FDR) < 0.05; **, P (FDR) < 0.01; ***, P (FDR) < 0.001."
                ),
                left_cols=common_left | {"Stimulus", "Contrast"},
                group_col="Population class",
                italic_headers={"z", "P (FDR)"},
                add_page_break_before=True,
            )

    # S8e
    if contrasts is not None:
        s7e = build_s7e(contrasts)
        if len(s7e) > 0:
            _panels.append(("e", s7e))
            add_table_section(
                doc, s7e,
                title_bold="Table S8e. ",
                title_rest=("Robustness check: population-class contrasts using "
                            "the 95th-percentile classification threshold."),
                footnote=(
                    "Same per-neuron binomial GLMM as Table S8a (by-(probe "
                    "\u00d7 stimulus) random slope for state) but with "
                    "classification threshold set to the 95th percentile of "
                    "the baseline firing-rate distribution (p95) instead of "
                    "baseline + 1 SD (bs1sd). The rightmost columns compare "
                    "significance under the two thresholds; concordance "
                    "confirms the result is not driven by threshold choice. "
                    "*, P (FDR) < 0.05; **, P (FDR) < 0.01; ***, P (FDR) < 0.001."
                ),
                left_cols=common_left | {"Contrast"},
                group_col="Population class",
                italic_headers={"z", "P (FDR)"},
                add_page_break_before=True,
            )

    # S8f — convergence audit (now with slope flag + overdispersion)
    if conv is not None and len(conv) > 0:
        s7f = build_s7f(conv)
        if len(s7f) > 0:
            _panels.append(("f", s7f))
            add_table_section(
                doc, s7f,
                title_bold="Table S8f. ",
                title_rest=("Random-effects structure retained per GLMM fit "
                            "(convergence audit)."),
                footnote=(
                    "For each population class \u00d7 classification threshold "
                    "\u00d7 model (state-only or state \u00d7 stimulus), the table "
                    "lists the random-effects structure retained after the "
                    "convergence ladder. The full structure "
                    "(" + RE_PRIMARY + ") was "
                    "tried first; on singularity the state slope was simplified "
                    "(correlated \u2192 uncorrelated \u2192 slope-on-subject) and, "
                    "failing that, dropped to intercept-only fallbacks "
                    "((1 | neuron) + (1 | subject) + (1 | session) + (1 | probe insertion) + "
                    "(1 | region) and simpler). \"State slope? = no\" marks fits "
                    "that fell back to an intercept-only structure, whose state "
                    "contrasts are not slope-protected and are interpreted with "
                    "corresponding caution. Overdisp., Pearson overdispersion "
                    "ratio (\u03a3 Pearson residual\u00b2 / residual df) of the "
                    "retained fit; values near 1 indicate no residual "
                    "extra-binomial variance. \"Converged = no\" indicates no "
                    "structure in the ladder produced a non-singular fit."
                ),
                left_cols=common_left | {"Threshold", "Analysis",
                                          "Random effects retained"},
                group_col="Population class",
                italic_headers={"Overdisp."},
                add_page_break_before=True,
            )

    # S8g — sensitivity to random-effects specification (before/after)
    if baseline is not None and len(baseline) > 0:
        s7g = build_s7g(baseline)
        if len(s7g) > 0:
            _panels.append(("g", s7g))
            add_table_section(
                doc, s7g,
                title_bold="Table S8g. ",
                title_rest=("Sensitivity of state contrasts to the random-effects "
                            "specification (prior intercept-only structure vs. the "
                            "state-slope structure adopted here)."),
                footnote=(
                    "For each class \u00d7 contrast (bs1sd threshold), the state "
                    "contrast is refit under two random-effects structures: an "
                    "intercept-only structure ((1 | neuron) + (1 | subject) + "
                    "(1 | session) + (1 | probe insertion) + (1 | region)) and the by-(probe "
                    "\u00d7 stimulus) state-slope structure used throughout "
                    "(Table S8a). The intercept-only structure takes the "
                    "binomial trial counts as the unit of inference, so its SE "
                    "reflects trial count; the state slope anchors it to "
                    "between-unit variability in the state effect, which is the "
                    "quantity the contrast is about. |z| reduction "
                    "is |z(intercept-only)| / |z(state-slope)|. Overdisp. "
                    "(int.-only) is the Pearson overdispersion ratio of the "
                    "intercept-only fit. Contrast signs and significance are "
                    "preserved across specifications; only the magnitude of the "
                    "test statistic changes."
                ),
                left_cols=common_left | {"Contrast"},
                group_col="Population class",
                italic_headers={"z (intercept-only)", "z (state-slope)",
                                "|z| reduction"},
                add_page_break_before=True,
            )

    # Save without clobbering a previous DOCX of the same name.
    out_path = OUT_PATH
    if out_path.exists() and not OVERWRITE_OUTPUT:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_path.with_name(f"{out_path.stem}__{ts}{out_path.suffix}")
        print(f"  {OUT_PATH.name} exists; writing {out_path.name} instead.")
    portrait_1in(doc)   # journal: 1in margins, portrait
    doc.save(out_path)
    print(f"\nSaved: {out_path}")

    # --- CSV sibling ------------------------------------------------------
    if _panels:
        frames = []
        for letter, df in _panels:
            d = df.copy()
            d.insert(0, "panel", f"S8{letter}")
            frames.append(d)
        combined = pd.concat(frames, ignore_index=True, sort=False)
        combined.to_csv(CSV_OUT, index=False)
        print(f"Saved: {CSV_OUT}  ({len(combined)} rows, panels "
              f"{'/'.join(l for l, _ in _panels)})")
    else:
        print("No panels built - CSV sibling not written.")


if __name__ == "__main__":
    main()