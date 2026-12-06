"""
Table S9 (combined): Cosine similarity LMM results (BH-FDR + sep:region).

Reads R outputs from data/r_stats/cosine/ produced by 9_cosinesimilarity_lmm.R.
Produces ONE combined DOCX containing 6 panels:

    A. Estimated marginal means by state (Models 1b and 2)
    B. Pairwise state contrasts (Models 1b and 2, BH-FDR-corrected)
    C. State x Metric interaction (Model 4 — double dissociation)
    D. Interaction contrasts (state x metric, Model 4)
    E. Subject-level Wilcoxon robustness check
    F. Per-cortical-region pairwise state contrasts (peak cosine, wake template)

Inputs:  data/r_stats/cosine/lmm_contrasts.csv
         data/r_stats/cosine/lmm_emmeans.csv
         data/r_stats/cosine/cosine_anova_double_dissociation.csv
         data/r_stats/cosine/cortex_robustness_wilcoxon.csv
Output:  tables/table_s9_cosine.docx
"""

from pathlib import Path

import numpy as np
import pandas as pd

# --- Paths ----------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
import sys as _sp, pathlib as _pp
_sp.path.insert(0, str(_pp.Path(__file__).resolve().parent))
from _page import portrait_1in

R_DIR = _cfg.R_STATS / "cosine"
TABLES_DIR = _cfg.TAB_DIR
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# Suffix on the R outputs (matches OUT_SUFFIX in 9_cosinesimilarity_lmm.R).
# Empty: the patched BH + sep:region outputs are the canonical, un-suffixed files.
INPUT_SUFFIX = ""

# Output filename suffix (empty: this is the canonical cosine table).
OUTPUT_SUFFIX = ""

OUT_PATH = TABLES_DIR / f"table_s9_cosine{OUTPUT_SUFFIX}.docx"

# --- Constants ------------------------------------------------------------
KEEP_MODELS = ["m1b_peak_cos_wake_template", "m2_tau_within_state"]
DV_LABELS = {
    "m1b_peak_cos_wake_template": "Peak cosine (wake template)",
    "m2_tau_within_state":        "Time from peak to half-peak, ms (within-state)",
}
MODEL_SHORT = {
    "m1b_peak_cos_wake_template": "1b",
    "m2_tau_within_state":        "2",
}

REGION_ORDER = ["VISp", "VISpm", "VISa", "VISam",
                "SSp", "SSs", "MOp", "MOs",
                "AUD", "ACA", "RSP"]


# --- Format helpers -------------------------------------------------------
def fmt_p(p):
    if pd.isna(p):
        return "\u2014"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def stars_or_ns(s):
    if pd.isna(s) or s == "" or str(s).strip().lower() == "nan":
        return "n.s."
    return s


def with_suffix(name):
    """Insert INPUT_SUFFIX before .csv extension."""
    return name.replace(".csv", f"{INPUT_SUFFIX}.csv")


def load_if_exists(path):
    if path.exists():
        df = pd.read_csv(path)
        print(f"  Loaded {path.name}: {len(df)} rows")
        return df
    print(f"  Missing: {path.name}")
    return None


# --- Panel builders -------------------------------------------------------
def build_panel_a(emm_df):
    e = emm_df[emm_df["model"].isin(KEEP_MODELS)].copy()
    return pd.DataFrame({
        "Model":              e["model"].map(MODEL_SHORT),
        "Dependent variable": e["model"].map(DV_LABELS),
        "State":              e["state"],
        "EMM":                e["emmean"].apply(lambda v: f"{v:.3f}"),
        "SE":                 e["SE"].apply(lambda v: f"{v:.3f}"),
        "df":                 e["df"].apply(lambda v: f"{v:.1f}"),
        "95% CI lower":       e["lower.CL"].apply(lambda v: f"{v:.3f}"),
        "95% CI upper":       e["upper.CL"].apply(lambda v: f"{v:.3f}"),
    })


def build_panel_b(con_df):
    c = con_df[con_df["model"].isin(KEEP_MODELS)].copy()
    return pd.DataFrame({
        "Model":              c["model"].map(MODEL_SHORT),
        "Dependent variable": c["model"].map(DV_LABELS),
        "Contrast":           c["contrast"],
        "Estimate":           c["estimate"].apply(lambda v: f"{v:.3f}"),
        "SE":                 c["SE"].apply(lambda v: f"{v:.3f}"),
        "df":                 c["df"].apply(lambda v: f"{v:.1f}"),
        "t":                  c["t.ratio"].apply(lambda v: f"{v:.2f}"),
        "P (FDR)":            c["p.value"].apply(fmt_p),
        "Sig.":               c["star"].apply(stars_or_ns),
    })


def build_panel_c(anova_df):
    a = anova_df.copy()
    a = a[~a["Term"].astype(str).str.contains("Intercept", na=False)]
    return pd.DataFrame({
        "Term":  a["Term"],
        "df\u2081": a["NumDF"].apply(lambda v: f"{int(v)}" if pd.notna(v) else "\u2014"),
        "df\u2082": a["DenDF"].apply(lambda v: f"{v:.1f}" if pd.notna(v) else "\u2014"),
        "F":     a["F value"].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "\u2014"),
        "P":     a["Pr(>F)"].apply(fmt_p),
        "Sig.":  a["Pr(>F)"].apply(
            lambda p: ("***" if p < 0.001 else "**" if p < 0.01
                       else "*" if p < 0.05 else "n.s.") if pd.notna(p) else "n.s."
        ),
    })


def build_panel_d(con_df):
    inter = con_df[con_df["model"] == "m4_interaction_contrasts"].copy()
    if len(inter) == 0:
        return pd.DataFrame()

    state_col = next((c for c in inter.columns
                      if "state" in c.lower() and "pairwise" in c.lower()), None)
    metric_col = next((c for c in inter.columns
                       if "metric" in c.lower() and "pairwise" in c.lower()), None)
    if state_col is None:
        for col in inter.columns:
            if inter[col].astype(str).str.contains(r"[WNR]\s*-\s*[WNR]",
                                                   regex=True).any():
                state_col = col
                break

    rows = []
    for _, r in inter.iterrows():
        rows.append({
            "State contrast":  str(r.get(state_col, "")) if state_col else "",
            "Metric contrast": (str(r.get(metric_col, ""))
                                if metric_col else "peakcos_wake \u2212 tau_within"),
            "Estimate":        f"{r['estimate']:.3f}" if pd.notna(r.get("estimate")) else "\u2014",
            "SE":              f"{r['SE']:.3f}"      if pd.notna(r.get("SE"))      else "\u2014",
            "df":              f"{r['df']:.1f}"      if pd.notna(r.get("df"))      else "\u2014",
            "t":               f"{r['t.ratio']:.2f}" if pd.notna(r.get("t.ratio")) else "\u2014",
            "P":               fmt_p(r.get("p.value")),
            "Sig.":            stars_or_ns(r.get("star")),
        })
    return pd.DataFrame(rows)


def build_panel_e(robust_df):
    metric_display = {
        "tau (within-state)":   "Time from peak to half-peak (within-state)",
        "peak_cos (wake tmpl)": "Peak cosine (wake template)",
    }
    # Restrict to the two headline metrics (Models 1b and 2); AUC robustness
    # rows are computed in R but not shown here, to match the rest of Table S9.
    rob = robust_df[(robust_df["level"] == "pooled_cortex")
                    & (robust_df["metric"].isin(metric_display))].copy()
    return pd.DataFrame({
        "Metric":       rob["metric"].map(metric_display),
        "Contrast":     rob["contrast"],
        "n":            rob["n_subjects"].astype(int),
        "\u0394 (mean)": rob["delta"].apply(lambda v: f"{v:+.3f}"),
        "P (Wilcoxon)": rob["wilcox_p"].apply(fmt_p),
        "Wilcoxon":     rob["wilcox_star"].apply(stars_or_ns),
        "LMM":          rob["lmm_star"].apply(stars_or_ns),
    })


def build_panel_f(con_df):
    """Per-cortical-region pairwise state contrasts (peak cosine, wake template)."""
    pr = con_df[con_df["model"] == "m6_per_region"].copy()
    if len(pr) == 0:
        return pd.DataFrame()

    contrast_order = {"W - N": 0, "W - R": 1, "N - R": 2}
    region_rank = {r: i for i, r in enumerate(REGION_ORDER)}
    pr["_region_rank"] = pr["region"].map(region_rank).fillna(99)
    pr["_contrast_rank"] = pr["contrast"].map(contrast_order).fillna(99)
    pr = pr.sort_values(["_region_rank", "_contrast_rank"]).reset_index(drop=True)

    rows = []
    for _, r in pr.iterrows():
        rows.append({
            "Region":   r["region"],
            "Contrast": r["contrast"],
            "Estimate": f"{r['estimate']:.3f}" if pd.notna(r.get("estimate")) else "\u2014",
            "SE":       f"{r['SE']:.3f}"      if pd.notna(r.get("SE"))      else "\u2014",
            "df":       f"{r['df']:.1f}"      if pd.notna(r.get("df"))      else "\u2014",
            "t":        f"{r['t.ratio']:.2f}" if pd.notna(r.get("t.ratio")) else "\u2014",
            "P (FDR)":  fmt_p(r.get("p_fdr")),
            "Sig.":     stars_or_ns(r.get("star")),
        })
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


# --- Main -----------------------------------------------------------------
def main():
    print(f"Reading from: {R_DIR}")
    print(f"Input suffix: '{INPUT_SUFFIX}'")
    contrasts = load_if_exists(R_DIR / with_suffix("lmm_contrasts.csv"))
    emmeans   = load_if_exists(R_DIR / with_suffix("lmm_emmeans.csv"))
    anova     = load_if_exists(
        R_DIR / with_suffix("cosine_anova_double_dissociation.csv"))
    robust    = load_if_exists(
        R_DIR / with_suffix("cortex_robustness_wilcoxon.csv"))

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
    section.top_margin = Inches(0.6)
    section.bottom_margin = Inches(0.6)

    tp = doc.add_paragraph()
    tr = tp.add_run("Table S9. ")
    tr.bold = True
    tr.font.size = Pt(10)
    tp.add_run(
        "Cosine similarity of cortical population responses across brain states "
        "(linear mixed model, Benjamini\u2013Hochberg FDR-corrected; "
        "subject-level robustness check; per-region breakdown)."
    ).font.size = Pt(10)
    tp.paragraph_format.space_after = Pt(6)

    if emmeans is not None:
        add_panel(doc, "A. Estimated marginal means by state",
                  build_panel_a(emmeans),
                  left_cols={"Model", "Dependent variable", "State"},
                  group_col="Model")
    if contrasts is not None:
        add_panel(doc, "B. Pairwise state contrasts (BH-FDR-corrected)",
                  build_panel_b(contrasts),
                  left_cols={"Model", "Dependent variable", "Contrast"},
                  group_col="Model",
                  italic_headers={"P (FDR)", "t"})
    if anova is not None:
        add_panel(doc, "C. State \u00d7 Metric interaction (Model 4: double dissociation)",
                  build_panel_c(anova),
                  left_cols={"Term"},
                  italic_headers={"P", "F"})
    if contrasts is not None:
        add_panel(doc, "D. Interaction contrasts: state \u00d7 metric",
                  build_panel_d(contrasts),
                  left_cols={"State contrast", "Metric contrast"},
                  italic_headers={"P", "t"})
    if robust is not None:
        add_panel(doc, "E. Subject-level Wilcoxon robustness check",
                  build_panel_e(robust),
                  left_cols={"Metric", "Contrast"},
                  group_col="Metric",
                  italic_headers={"P (Wilcoxon)"})
    if contrasts is not None:
        add_panel(doc,
                  "F. Per-cortical-region pairwise state contrasts "
                  "(peak cosine, wake template)",
                  build_panel_f(contrasts),
                  left_cols={"Region", "Contrast"},
                  group_col="Region",
                  italic_headers={"P (FDR)", "t"})

    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(8)
    fr = fn.add_run(
        "Linear mixed model: metric ~ state + (1 | subject) + (1 | session) + "
        "(1 | probe insertion) + (1 | region) + (1 | probe insertion \u00d7 region), "
        "where the interaction absorbs the same neuron population contributing to several "
        "stimulus \u00d7 state cells. Panel A: Model 1b is peak cosine similarity to "
        "the wake-evoked stimulus-specific template; Model 2 is the time, in ms, from the "
        "peak of within-state cosine similarity to its first fall below half that peak. "
        "Panel B, pairwise state contrasts, "
        "BH-FDR. Panels C\u2013D test the connectedness \u00d7 persistence "
        "dissociation: Model 4 fits both metrics jointly, z-scored within metric, with "
        "a state \u00d7 metric interaction; C is the Type III ANOVA, D the interaction "
        "contrasts. Panel E averages each metric within subject and applies paired "
        "Wilcoxon signed-rank tests. Panel F fits peak cosine within each cortical "
        "region (peak cosine ~ state + (1 | subject)), BH-FDR across regions within each "
        "contrast. EMM, estimated marginal mean. CI, 95% confidence interval. "
        "df\u2081, numerator df; df\u2082, Satterthwaite denominator df. "
        "W, Wake; N, NREM; R, REM. "
        # ONE KEY, SIX PANELS (2026-11-30). It named P (FDR), but only panels B and F
        # show an FDR-corrected value. Panel C is a raw Type III ANOVA p, panel E a
        # Wilcoxon p, and panel D is uncorrected: its contrasts come from
        # contrast(..., interaction = "pairwise") with no adjust argument, so the
        # asterisk on its P = 0.020 was read as surviving a correction it never met.
        "Significance marks apply to the P value shown in each panel: P (FDR) in "
        "panels B and F, uncorrected P in panels C and D, and the Wilcoxon P in "
        "panel E. *, < 0.05; **, < 0.01; ***, < 0.001; n.s., not significant."
    )
    fr.font.size = Pt(7.5)
    fr.italic = True

    portrait_1in(doc)   # journal: 1in margins, portrait
    doc.save(OUT_PATH)
    print(f"\nSaved: {OUT_PATH}")

    # CSV sibling. S7 and S9 were the only two tables shipping DOCX-only, which
    # falsified both commit 868a12b's premise ("the CSV sibling every other table
    # producer already emits") and README.md lines 24 and 162.
    # Panels are rebuilt rather than captured inside the `if ... is not None` blocks
    # above so the CSV cannot silently diverge from the DOCX if a panel is added there
    # and not here -- each panel is flattened with a leading `panel` column, as S8/S10/
    # S13 do. Columns differ between panels (A has EMM/CI, C has F/df), so the concat
    # is a ragged union and empty cells are expected. DOCX unchanged by this.
    _panels = []
    if emmeans is not None:
        _panels.append(("S9a", build_panel_a(emmeans)))
        _panels.append(("S9b", build_panel_b(contrasts))) if contrasts is not None else None
    if anova is not None:
        _panels.append(("S9c", build_panel_c(anova)))
    if contrasts is not None:
        _panels.append(("S9d", build_panel_d(contrasts)))
    if robust is not None:
        _panels.append(("S9e", build_panel_e(robust)))
    if contrasts is not None:
        _panels.append(("S9f", build_panel_f(contrasts)))

    frames = []
    for letter, dfp in _panels:
        if dfp is None or len(dfp) == 0:
            continue
        d2 = dfp.copy()
        d2.insert(0, "panel", letter)
        frames.append(d2)
    if frames:
        out_csv = OUT_PATH.with_suffix(".csv")
        combined = pd.concat(frames, ignore_index=True, sort=False)
        combined.to_csv(out_csv, index=False)
        print(f"Saved: {out_csv} ({len(combined)} rows, "
              f"panels {', '.join(l for l, _ in _panels)})")


if __name__ == "__main__":
    main()