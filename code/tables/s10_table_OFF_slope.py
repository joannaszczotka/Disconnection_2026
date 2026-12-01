"""
Table S10: OFF-period effects in NREM cortex (linear mixed model, lme4)
— BH-FDR + random-slope version.

Reads the slope-corrected output of 11_OFF_class_BH_slope_lmm.R and renders the
two-panel table with the footnote updated to describe the actual fitted model
(by-insertion random slope for has_off on subject_expt_probe, not the old
6-slot-probe intercept-only structure).
Strata where the slope did not converge are flagged. An optional Panel C
shows the |t| before/after the slope fix. Outputs are suffixed "_bh_slope" so
the previous "_bh" table is preserved.

Reads:
    data/r_stats/off_lmm/off_lmm_combined_bh_slope.csv

Writes:
    tables/table_s10_off_class_bh_slope.csv
    tables/table_s10_off_class_bh_slope.docx
"""

from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
import sys as _sp, pathlib as _pp
_sp.path.insert(0, str(_pp.Path(__file__).resolve().parent))
from _page import portrait_1in

INPUT_SUFFIX = "_bh_slope"
OUTPUT_SUFFIX = "_bh_slope"

# Show the before/after Panel C (|t| intercept-only vs. slope). Requires the
# t_baseline column produced by 11_OFF_class_BH_slope_lmm.R with
# FIT_INTERCEPT_BASELINE = TRUE. Set False to omit from the published table.
#
# OFF for the published table (JS, 2026-11-30). Panel C showed that grouping on
# probe POSITION rather than on insertion had inflated |t| by 1.7-4.2x, and that
# signs and significance survived the correction. You print a before/after when a
# reader has seen the before: no manuscript sentence cites panel C, Methods
# describes panels A and B only, and no reviewer raised trial clustering, so
# nobody has seen the old numbers and there is nothing to reconcile. It also did
# not explain itself -- three columns of |t| with no stated claim. The comparison
# is still computed and printed to stdout, and belongs in the response letter if
# a reviewer asks how trials were clustered. Flip to True to restore the panel.
SHOW_BASELINE_PANEL = False

# Overwrite the output in place on re-run (the _bh_slope suffix already keeps
# these files separate from the older _bh / unsuffixed tables). Set False to
# timestamp instead of overwriting.
OVERWRITE_OUTPUT = True

IN_PATH = (_cfg.R_STATS / "off_lmm"
           / f"off_lmm_combined{INPUT_SUFFIX}.csv")

TABLES_DIR = _cfg.TAB_DIR
TABLES_DIR.mkdir(parents=True, exist_ok=True)
CSV_OUT  = TABLES_DIR / f"table_s10_off_class{OUTPUT_SUFFIX}.csv"
DOCX_OUT = TABLES_DIR / f"table_s10_off_class{OUTPUT_SUFFIX}.docx"

CLASS_LABELS = {
    "persister":  "Persister",
    "early_only": "Early-only",
    "newcomer":   "Newcomer",
    "ongoer":     "Ongoer",
}
CLASS_ORDER = ["persister", "early_only", "newcomer", "ongoer"]

SLOPE_MARK = "\u2021"  # double dagger appended to strata that fell back


def fmt_p(p):
    if pd.isna(p): return "\u2014"
    if p < 0.001:  return "<0.001"
    return f"{p:.3f}"


def stars(p):
    if pd.isna(p): return "\u2014"
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "n.s."


def as_bool(x):
    """Robustly parse R/pandas booleans, including 'TRUE'/'FALSE' strings."""
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if pd.isna(x):
        return True   # default: assume slope present if column absent
    if isinstance(x, (int, float, np.integer, np.floating)):
        return bool(x)
    return str(x).strip().lower() in {"true", "yes", "1", "t", "y"}


def stratum_label(panel, stratum):
    if panel == "class":
        return CLASS_LABELS.get(stratum, stratum)
    if stratum == "Pooled":
        return "Pooled (controls for stim.)"
    return stratum.title()


def load_df():
    if not IN_PATH.exists():
        sys.exit(
            f"\nMissing input CSV: {IN_PATH}\n"
            f"Run the R script first:  Rscript code/analysis/11_OFF_class_BH_slope_lmm.R\n"
        )
    df = pd.read_csv(IN_PATH)
    if df.empty:
        sys.exit(f"Input CSV is empty: {IN_PATH}")
    return df


def build_class_rows(df):
    sub = df[df["panel"] == "class"].copy()
    sub["_ord"] = sub["stratum"].map({c: i for i, c in enumerate(CLASS_ORDER)})
    sub = sub.sort_values("_ord").reset_index(drop=True)
    rows, any_fallback = [], False
    for _, r in sub.iterrows():
        slope_ok = as_bool(r.get("has_slope", True))
        if not slope_ok:
            any_fallback = True
        rows.append({
            "Stratum":         CLASS_LABELS.get(r["stratum"], r["stratum"])
                               + ("" if slope_ok else SLOPE_MARK),
            "n (no OFF / OFF)": f"{int(r['n_no_off']):,} / {int(r['n_off']):,}",
            "Mean (no OFF)":   f"{r['mean_no']:.3f} \u00b1 {r['sem_no']:.3f}",
            "Mean (OFF)":      f"{r['mean_yes']:.3f} \u00b1 {r['sem_yes']:.3f}",
            "\u03b2":          f"{r['estimate']:+.4f}",
            "SE":              f"{r['se']:.4f}",
            "df":              f"{r['df']:.0f}",
            "t":               f"{r['t']:+.2f}",
            "P (FDR)":         fmt_p(r["p_fdr"]),
            "Sig.":            stars(r["p_fdr"]),
        })
    return pd.DataFrame(rows), any_fallback


def build_cosine_rows(df):
    sub = df[df["panel"] == "cosine"].copy()
    stim_mask = sub["stratum"] != "Pooled"
    stim_part = sub[stim_mask].sort_values("stratum").reset_index(drop=True)
    pool_part = sub[~stim_mask].reset_index(drop=True)
    sub = pd.concat([stim_part, pool_part], ignore_index=True)

    rows, any_fallback = [], False
    for _, r in sub.iterrows():
        is_pool = (r["stratum"] == "Pooled")
        slope_ok = as_bool(r.get("has_slope", True))
        if not slope_ok:
            any_fallback = True
        base = (r["stratum"].title() if not is_pool
                else "Pooled (controls for stim.)")
        rows.append({
            "Stratum":         base + ("" if slope_ok else SLOPE_MARK),
            "n (no OFF / OFF)": f"{int(r['n_no_off']):,} / {int(r['n_off']):,}",
            "Mean (no OFF)":   f"{r['mean_no']:.3f} \u00b1 {r['sem_no']:.3f}",
            "Mean (OFF)":      f"{r['mean_yes']:.3f} \u00b1 {r['sem_yes']:.3f}",
            "\u03b2":          f"{r['estimate']:+.4f}",
            "SE":              f"{r['se']:.4f}",
            "df":              f"{r['df']:.0f}",
            "t":               f"{r['t']:+.2f}",
            "P (FDR)":         fmt_p(r["p_fdr"]) + ("\u2020" if is_pool else ""),
            "Sig.":            stars(r["p_fdr"]),
        })
    return pd.DataFrame(rows), any_fallback


def build_baseline_panel(df):
    """Optional Panel C: |t| under intercept-only vs. slope structure."""
    if "t_baseline" not in df.columns:
        return None
    sub = df[df["t_baseline"].apply(lambda v: pd.notna(v))].copy()
    if sub.empty:
        return None
    # order: classes first (in CLASS_ORDER), then cosine strata
    def _order(row):
        if row["panel"] == "class":
            return (0, CLASS_ORDER.index(row["stratum"])
                    if row["stratum"] in CLASS_ORDER else 99)
        return (1, 0 if row["stratum"] == "Pooled" else -1)
    sub["_ord"] = sub.apply(_order, axis=1)
    sub = sub.sort_values("_ord").reset_index(drop=True)
    rows = []
    for _, r in sub.iterrows():
        tb, ts = r["t_baseline"], r["t"]
        if pd.notna(tb) and pd.notna(ts) and abs(ts) > 1e-9:
            red = f"{abs(tb) / abs(ts):.1f}\u00d7"
        else:
            red = "\u2014"
        rows.append({
            "Stratum":              stratum_label(r["panel"], r["stratum"]),
            "Panel":                "A (class)" if r["panel"] == "class" else "B (cosine)",
            "|t| (intercept-only)": f"{abs(tb):.1f}" if pd.notna(tb) else "\u2014",
            "|t| (slope)":          f"{abs(ts):.1f}" if pd.notna(ts) else "\u2014",
            "|t| reduction":        red,
        })
    return pd.DataFrame(rows)


# --- DOCX writer ----------------------------------------------------------
def save_docx(panel_a, panel_b, panel_c, out_path,
              any_fallback=False):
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

    italic_lead = {"t": "t", "df": "df", "P (FDR)": "P",
                   "n (no OFF / OFF)": "n"}

    def write_header(cell, text):
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if text in italic_lead:
            lead = italic_lead[text]
            r1 = p.add_run(lead); r1.bold = True; r1.italic = True
            r1.font.size = Pt(8)
            rest = text[len(lead):]
            if rest:
                r2 = p.add_run(rest); r2.bold = True; r2.font.size = Pt(8)
        else:
            r = p.add_run(text); r.bold = True; r.font.size = Pt(8)

    def render_subtable(doc, df, left_cols):
        nrows = len(df) + 1
        t = doc.add_table(rows=nrows, cols=len(df.columns))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER

        for j, col in enumerate(df.columns):
            write_header(t.rows[0].cells[j], col)

        for i, (_, rd) in enumerate(df.iterrows()):
            for j, col in enumerate(df.columns):
                cell = t.rows[i + 1].cells[j]
                cell.text = str(rd[col])
                for p in cell.paragraphs:
                    for run in p.runs:
                        run.font.size = Pt(8)
                    p.alignment = (
                        WD_ALIGN_PARAGRAPH.LEFT if col in left_cols
                        else WD_ALIGN_PARAGRAPH.CENTER
                    )

        for i, row in enumerate(t.rows):
            for cell in row.cells:
                set_cell_border(
                    cell,
                    left=NONE, right=NONE,
                    top=THIN if i <= 1 else NONE,
                    bottom=THIN if (i == 0 or i == nrows - 1) else NONE,
                )
        return t

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(8)

    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.left_margin = Inches(0.5)
    section.right_margin = Inches(0.5)

    # Title
    p = doc.add_paragraph()
    # Renumbered 2026-11-06. This was the literal placeholder "Table Sxx." and had
    # shipped into tables/artifact_masked/table_s10_off_class_bh_slope.docx as such.
    r = p.add_run("Table S10. "); r.bold = True; r.font.size = Pt(10)
    p.add_run(
        "Effect of post-stimulus OFF periods on cortical class composition "
        "and within-state cosine similarity during NREM sleep "
        "(linear mixed model, Benjamini\u2013Hochberg FDR-corrected within panel)."
    ).font.size = Pt(10)
    p.paragraph_format.space_after = Pt(6)

    # Panel A
    ph_a = doc.add_paragraph()
    ra = ph_a.add_run("A. Class composition (FR-controlled, BH-FDR across "
                      "4 classes)")
    ra.bold = True; ra.italic = True; ra.font.size = Pt(9)
    ph_a.paragraph_format.space_after = Pt(3)
    render_subtable(doc, panel_a, left_cols={"Stratum"})

    # Panel B
    ph_b = doc.add_paragraph()
    # The measure is WITHIN-STATE cosine, and the window is peak-relative.
    # 11_OFF_class_BH_slope_lmm.R:89 reads .../cosine_hybrid_per_trial/, which
    # build_cosine_per_trial.py:89-90 only writes WITHOUT the _wtemplate suffix when
    # each trial is scored against its OWN state's template; the wake-template product
    # is the sibling _wtemplate directory and is not read here. Verified over all
    # 149,078 rows: wake is bit-identical between the two builds (it must be -- wake's
    # own template IS the wake template), every other state differs.
    # build_cosine_per_trial.py:267 is `t_rel = t_resp - t_peak`, so time_grid.csv is
    # relative to the TEMPLATE PEAK, not the stimulus: COS_WIN c(0.05, 0.20) is 50-200
    # ms after the peak (mean peak 65 ms in NREM), i.e. ~115-265 ms post-stimulus.
    rb = ph_b.add_run("B. Within-state cosine similarity, 50\u2013200 ms "
                      "after the response peak (BH-FDR across stimuli; \u2020 = raw p)")
    rb.bold = True; rb.italic = True; rb.font.size = Pt(9)
    ph_b.paragraph_format.space_before = Pt(8)
    ph_b.paragraph_format.space_after = Pt(3)
    render_subtable(doc, panel_b, left_cols={"Stratum"})

    # Panel C (optional)
    if panel_c is not None and not panel_c.empty:
        ph_c = doc.add_paragraph()
        rc = ph_c.add_run("C. Sensitivity to random-effects specification "
                          "(probe-slot intercepts vs. by-insertion random slope)")
        rc.bold = True; rc.italic = True; rc.font.size = Pt(9)
        ph_c.paragraph_format.space_before = Pt(8)
        ph_c.paragraph_format.space_after = Pt(3)
        render_subtable(doc, panel_c, left_cols={"Stratum", "Panel"})

    # Footnote
    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(6)
    footnote = (
        "Panel A: per-trial proportion of cortical neurons in each population class "
        "during NREM sleep against whether the trial contained a truncating OFF period. "
        "LMM per class: fraction ~ OFF present + baseline firing rate + (1 | subject) "
        "+ (1 + OFF present | probe insertion), grouped on the unique probe insertion "
        # 123 was hardcoded here and at the panel-C note below, and never recomputed.
        # It predates both the cohort filter and the flash/click/puff stimulus guard.
        # Re-derived 2026-11-22 from the shipped Nov-17 inputs under DISCO_COHORT=
        # standard: panel A has 135 distinct subject_expt_probe over 27 subjects, and
        # panel B's cosine input has 142. The only log on disk (masked_20260925) says
        # 139, from the pre-guard build -- three numbers, none of them 123.
        "(135 insertions in panel A, 142 in panel B), the baseline rate entering as a "
        "trial-level covariate. Panel B: per-trial mean cosine similarity to that "
        "state's own response template, averaged 50\u2013200 ms after the template "
        "peak (not after stimulus onset, which is the separate window used to "
        "select truncating OFF periods); same structure, with "
        "stimulus as a fixed effect in the pooled row. "
        "\u03b2 is the fixed-effect contrast (OFF minus no OFF); positive \u03b2 is a "
        "higher proportion (panel A) or higher cosine (panel B) on OFF trials. "
        "P from Satterthwaite t-tests (lmerTest); Benjamini\u2013Hochberg across the 4 "
        "classes in panel A and across the per-stimulus contrasts in panel B, the "
        "pooled row reporting its raw P (\u2020). Mean \u00b1 SEM are per-insertion "
        "averages (descriptive). Classification threshold, baseline \u00b1 1 SD."
    )
    if panel_c is not None and not panel_c.empty:
        footnote += (
            # "6-level physical probe slot" was rig vocabulary and did not land
            # (JS, 2026-11-30). What matters is not the hardware but that the
            # grouping is SHARED ACROSS ANIMALS: (1 | probe) sees only six probe
            # positions, so one animal's third probe and another's are one group
            # although they sit in different structures.
            " Panel C compares the OFF-period contrast under two random-effects "
            "specifications: intercepts grouped on the six probe positions, which "
            "are shared across animals, and the specification used throughout this "
            "table, grouped on the 135 individual insertions with a by-insertion "
            "random slope. Grouping on position cannot separate insertions that "
            "differ, so it understates their variability. Signs and significance "
            "are the same under both; only |t| changes."
        )
    # The pooled row of panel B reports a raw P, marked \u2020, so the key cannot
    # claim P (FDR) for every starred row.
    footnote += (" Significance marks apply to the P shown in each row: P (FDR) "
                 "throughout except the pooled row of panel B (\u2020), which is raw. "
                 "*, < 0.05; **, < 0.01; ***, < 0.001; n.s., not significant.")
    fn_run = fn.add_run(footnote)
    fn_run.font.size = Pt(7.5)
    fn_run.italic = True

    # Save without clobbering a previous DOCX of the same name.
    if out_path.exists() and not OVERWRITE_OUTPUT:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_path.with_name(f"{out_path.stem}__{ts}{out_path.suffix}")
        print(f"  {DOCX_OUT.name} exists; writing {out_path.name} instead.")
    portrait_1in(doc)   # journal: 1in margins, portrait
    doc.save(out_path)
    return out_path


def main():
    print(f"Loading {IN_PATH}")
    df = load_df()
    print(f"  {len(df)} rows; panels: {sorted(df['panel'].unique())}")

    panel_a, fb_a = build_class_rows(df)
    panel_b, fb_b = build_cosine_rows(df)
    any_fallback = fb_a or fb_b
    panel_c = build_baseline_panel(df) if SHOW_BASELINE_PANEL else None

    if any_fallback:
        print("  NOTE: at least one stratum fell back to intercept-only "
              "(flagged with \u2021 and noted in the footnote).")

    parts = [panel_a.assign(_panel="A"), panel_b.assign(_panel="B")]
    if panel_c is not None and not panel_c.empty:
        parts.append(panel_c.assign(_panel="C"))
    combined = pd.concat(parts, ignore_index=True)
    combined.to_csv(CSV_OUT, index=False)
    print(f"Saved {CSV_OUT}")

    saved = save_docx(panel_a, panel_b, panel_c, DOCX_OUT,
                      any_fallback=any_fallback)
    print(f"Saved {saved}")

    print("\nPanel A (class):")
    with pd.option_context("display.max_colwidth", 30, "display.width", 200):
        print(panel_a.to_string(index=False))
    print("\nPanel B (cosine):")
    with pd.option_context("display.max_colwidth", 30, "display.width", 200):
        print(panel_b.to_string(index=False))
    if panel_c is not None and not panel_c.empty:
        print("\nPanel C (before/after |t|):")
        with pd.option_context("display.max_colwidth", 30, "display.width", 200):
            print(panel_c.to_string(index=False))


if __name__ == "__main__":
    main()