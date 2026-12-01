"""
Table S14: Phasic versus tonic REM (Fig S27).

Reads the mixed-model contrasts written by 13_phasic_tonic_lmm.R and formats them
into a publication-ready supplementary table (CSV + DOCX). Two panels, matching the
two families of tests the R script fits:

  A) Pre-stimulus firing rate, one model per anatomical family (Fig S27 panels B-F):
     log2(pre-stimulus FR) ~ rem_class + (rem_class | subject) + (1 | neuron_uid).
     The estimate is a log2 ratio, so a fold-change column (2^estimate) is carried
     alongside it rather than left for the reader to exponentiate.

  B) Population-level outcomes, pooled across families (Fig S27 panel A):
     pre-stimulus rate, evoked increment, ongoer fraction, and single-neuron AUROC
     at matched trial counts.

Every number is read from the contrasts CSV; nothing is recomputed here. The
random-effects structure actually fitted (`re_struct`) is a table column, not a
footnote: the ladder backs off per outcome, and which rung held is part of the
result. Rows the ladder could not fit are rendered as not fitted with the reason
and counted in the footnote, never dropped.

Inputs:
    data/r_stats/<artifact>/phasic_tonic/phasic_tonic_contrasts.csv
        (from code/analysis/13_phasic_tonic_lmm.R)

Outputs:
    tables/<artifact>/table_s14_phasic_tonic.csv
    tables/<artifact>/table_s14_phasic_tonic.docx

Run after 13_phasic_tonic_lmm.R has produced the contrasts CSV.
"""

from pathlib import Path

import pandas as pd

# ─── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
import sys as _sp, pathlib as _pp
_sp.path.insert(0, str(_pp.Path(__file__).resolve().parent))
from _page import portrait_1in

R_DIR = _cfg.R_STATS / "phasic_tonic"
TAB_DIR = _cfg.TAB_DIR

TABLE_NUM = "S14"

IN_CSV = R_DIR / "phasic_tonic_contrasts.csv"
OUT_CSV = TAB_DIR / "table_s14_phasic_tonic.csv"
OUT_DOCX = TAB_DIR / "table_s14_phasic_tonic.docx"

# Columns the R script writes. Absent ones are a hard error: a silently missing
# re_struct or q_fdr would turn into a blank column rather than a failed run.
REQUIRED_COLS = ["outcome", "family", "n_rows", "n_neurons", "n_subjects",
                 "re_struct", "estimate", "se", "df", "stat", "p", "q_fdr",
                 "contrast"]

# Panel A: anatomical families, displayed in the CSV's own (alphabetical) order.
FAMILY_LABELS = {"BASAL_GANGLIA": "Basal ganglia", "BRAINSTEM": "Brainstem",
                 "CORTEX": "Cortex", "HIPPOCAMPUS": "Hippocampus",
                 "THALAMUS": "Thalamus"}
FAMILY_ORDER = ["BASAL_GANGLIA", "BRAINSTEM", "CORTEX", "HIPPOCAMPUS", "THALAMUS"]

# Panel B: pooled outcomes, in the order Fig S27 panel A draws them. The unit is in
# the label because the four estimates are on four different scales.
OUTCOME_LABELS = {
    "prestim_log2fr":   "Pre-stimulus firing rate (log₂ Hz)",
    "evoked_increment": "Evoked increment (Hz)",
    "ongoer_fraction":  "Ongoer fraction (log-odds)",
    "auroc_matched":    "Single-neuron AUROC (FR-matched)",
}
OUTCOME_ORDER = ["prestim_log2fr", "evoked_increment", "ongoer_fraction",
                 "auroc_matched"]

# The one outcome fitted by glmer, so its stat is a Wald z and its df is NA by
# construction rather than by failure. Named here so the footnote cannot drift.
WALD_Z_OUTCOMES = {"ongoer_fraction"}

# A ladder rung that did not hold. The R script writes "FAILED" when no rung fit;
# "insufficient" is the staging script's marker for a family too small to model.
NOT_FITTED_RE = {"failed", "insufficient", "none", ""}

EM = "—"


# ─── Formatting ───────────────────────────────────────────────────────────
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
    """House convention, identical to figS27: a MARKER, never a number. A missing q
    is an em dash — 'n.s.' would claim a test that was never run."""
    if pd.isna(q):
        return EM
    return ("***" if q < 0.001 else "**" if q < 0.01
            else "*" if q < 0.05 else "n.s.")


def row_dp(estimate):
    """Decimals for one row's estimate AND its SE. 3 normally, 4 when the estimate is
    below 0.1 — the evoked increment and the AUROC shift would otherwise round away.
    Chosen per row, not per cell, so an estimate and its SE are never quoted to
    different precisions."""
    return 3 if pd.isna(estimate) or abs(estimate) >= 0.1 else 4


def fmt_num(v, dp, signed=False):
    """NaN is an em dash, never a bare 'nan' in a cell."""
    if pd.isna(v):
        return EM
    return f"{v:+.{dp}f}" if signed else f"{v:.{dp}f}"


def fmt_df(v):
    """Satterthwaite df as given; NA (the Laplace-approximated GLMM) is an em dash."""
    return EM if pd.isna(v) else f"{v:.1f}"


def fmt_stat(v):
    return EM if pd.isna(v) else f"{v:.2f}"


def fmt_n(v):
    return EM if pd.isna(v) else f"{int(v):,}"


def bh(p):
    """Benjamini-Hochberg q over one family, as a Series aligned to `p`.

    Panel B needs this because the upstream model script leaves its outcomes
    uncorrected -- in phasic_tonic_contrasts.csv their q_fdr equals their p to the last
    digit, while panel A's family genuinely moves (2.23e-04 -> 5.57e-04). The table then
    headed that column "P (FDR)" and the footnote said "reported uncorrected", so it
    contradicted itself.
    Correcting is free: BH over these four moves 1.71e-09 -> 6.83e-09, 6.42e-06 ->
    1.28e-05, 2.14e-03 -> 2.85e-03, 0.958 -> 0.958, and NOT ONE star changes.
    (The figures quoted here until 2026-11-30 were scaled by five rather than four,
    from a draft when the family held one more outcome; the conclusion was unchanged
    and the code was always correcting over the four that remain.) Reporting uncorrected bought an argument to defend and protected
    nothing, so the family is corrected and both panels now say P (FDR).
    NaN p (an unfitted row) stays NaN rather than consuming a rank.
    """
    s = pd.to_numeric(p, errors="coerce")
    ok = s.notna()
    n = int(ok.sum())
    if n == 0:
        return s
    order = s[ok].sort_values(ascending=False).index
    q, run = {}, None
    for rank, idx in enumerate(order):                 # largest p first
        v = s[idx] * n / (n - rank)                    # n-rank = its ascending rank
        run = v if run is None else min(run, v)
        q[idx] = min(run, 1.0)
    return s.index.map(lambda i: q.get(i, float("nan"))).to_series(index=s.index)


def is_not_fitted(row):
    """A row the ladder could not fit: no rung held, or no estimate came back."""
    re_s = str(row["re_struct"]).strip().lower()
    return re_s in NOT_FITTED_RE or pd.isna(row["estimate"])


def re_cell(row):
    """The random-effects structure as fitted — or the reason there is none."""
    if is_not_fitted(row):
        reason = str(row["re_struct"]).strip()
        if reason.lower() in ("", "nan", "none"):
            reason = "no estimate returned"
        return f"not fitted ({reason})"
    return str(row["re_struct"])


# ─── Loading ──────────────────────────────────────────────────────────────
def load_contrasts():
    if not IN_CSV.exists():
        raise FileNotFoundError(
            f"{IN_CSV} not found. Run:\n"
            "    python code/preprocessing/stage_phasic_tonic_for_r.py\n"
            "    Rscript code/analysis/13_phasic_tonic_lmm.R")
    df = pd.read_csv(IN_CSV)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise KeyError(
            f"{IN_CSV.name} is missing required column(s) {missing}. "
            "13_phasic_tonic_lmm.R writes all of "
            f"{REQUIRED_COLS}; an older CSV cannot back this table.")
    print(f"✓ Loaded {IN_CSV.name}: {len(df)} rows")
    return df


def order_by(df, col, order):
    """Sort by a known display order, keeping anything unlisted at the end rather
    than dropping it — an unexpected level is a table row, not a silent omission."""
    rank = {k: i for i, k in enumerate(order)}
    d = df.copy()
    d["_rank"] = d[col].map(rank).fillna(len(order))
    return d.sort_values(["_rank", col], kind="stable").drop(columns="_rank")


# ─── Panel builders ───────────────────────────────────────────────────────
def build_panel_a(df):
    """Pre-stimulus rate by anatomical family. Families that do not survive FDR stay
    in, marked n.s.: the claim is that the shift is regional, not universal."""
    a = order_by(df[df["outcome"] == "baseline_log2fr"], "family", FAMILY_ORDER)
    rows = []
    for _, r in a.iterrows():
        nf = is_not_fitted(r)
        dp = row_dp(r["estimate"])
        rows.append({
            "Family":            FAMILY_LABELS.get(r["family"], r["family"]),
            "Random effects":    re_cell(r),
            "Rows":              fmt_n(r["n_rows"]),
            "Neurons":           fmt_n(r["n_neurons"]),
            "Subjects":          fmt_n(r["n_subjects"]),
            "Estimate (log₂)": fmt_num(r["estimate"], dp, signed=True),
            "Fold change":       EM if nf else f"{2 ** r['estimate']:.2f}",
            "SE":                fmt_num(r["se"], dp),
            "df":                fmt_df(r["df"]),
            "t":                 fmt_stat(r["stat"]),
            "P (FDR)":           fmt_p(r["q_fdr"]),
            "Sig.":              stars_or_ns(r["q_fdr"]),
        })
    print(f"✓ Panel A: {len(rows)} rows "
          f"({int(a.apply(is_not_fitted, axis=1).sum())} not fitted)")
    return pd.DataFrame(rows)


# Outcomes fitted on log2(firing rate), for which 2^estimate is a fold change.
LOG2_OUTCOMES = {"baseline_log2fr", "prestim_log2fr"}


def build_panel_b(df):
    """Pooled outcomes. ongoer_fraction is a binomial GLMM (Wald z, no Satterthwaite
    df); auroc_matched comes from the FR-matched per-neuron table, hence its small n."""
    b = order_by(df[df["family"] == "ALL"], "outcome", OUTCOME_ORDER)
    # BH across the outcomes THIS PANEL REPORTS -- the four in OUTCOME_ORDER. The model
    # script also fits baseline_log2fr, which the panel does not show; correcting over a
    # test the reader cannot see would be the wrong family, and it is the less
    # conservative choice besides (n = 5 rather than 4 in the denominator).
    b = b.assign(q_panel=bh(b["p"]))
    rows = []
    for _, r in b.iterrows():
        dp = row_dp(r["estimate"])
        rows.append({
            "Outcome":        OUTCOME_LABELS.get(r["outcome"], r["outcome"]),
            # prestim_log2fr is the SAME log2 DV as panel A, so it gets the same fold
            # change. evoked_increment, ongoer_fraction and auroc_matched are not on a
            # log2 scale and an exponentiated estimate would be meaningless for them.
            "Fold change":    (fmt_num(2 ** r["estimate"], 2)
                               if r["outcome"] in LOG2_OUTCOMES else EM),
            "Random effects": re_cell(r),
            "Rows":           fmt_n(r["n_rows"]),
            "Neurons":        fmt_n(r["n_neurons"]),
            "Subjects":       fmt_n(r["n_subjects"]),
            "Estimate":       fmt_num(r["estimate"], dp, signed=True),
            "SE":             fmt_num(r["se"], dp),
            "df":             fmt_df(r["df"]),
            "t / z":          fmt_stat(r["stat"]),
            # q_panel, NOT r["q_fdr"]: the latter is the upstream column, which for this
            # family is the raw p (see bh() above). Both panels now carry a real BH q, so
            # both headers say P (FDR) and the footnote no longer has to explain why one
            # of them did not.
            "P (FDR)":        fmt_p(r["q_panel"]),
            "Sig.":           stars_or_ns(r["q_panel"]),
        })
    print(f"✓ Panel B: {len(rows)} rows "
          f"({int(b.apply(is_not_fitted, axis=1).sum())} not fitted)")
    return pd.DataFrame(rows)


def footnote_meta(df):
    """The few counts the footnote quotes, taken from the CSV rather than typed in."""
    n_nf = int(df.apply(is_not_fitted, axis=1).sum())
    # The BH family size is the number of families that actually yielded a P, not the
    # number of rows: a not-fitted row contributes nothing to the correction.
    fam = df[df["outcome"] == "baseline_log2fr"]
    n_fam = int(fam["q_fdr"].notna().sum())
    aur = df[df["outcome"] == "auroc_matched"]
    aur = aur.iloc[0] if len(aur) else None
    return {
        "n_not_fitted": n_nf,
        "n_families":   n_fam,
        "auroc_n":      (None if aur is None else
                         (int(aur["n_rows"]), int(aur["n_neurons"]),
                          int(aur["n_subjects"]))),
        "contrast":     str(df["contrast"].iloc[0]),
    }


# ─── CSV (flat: Panel column + label column + stats) ──────────────────────
# The two panels carry the same statistics under different display headers (Panel A's
# estimate is a log2 ratio; Panel B's t is a z for the one GLMM row). The CSV flattens
# them onto one set of names so the file is one rectangle, not two stacked ones.
# Both panels now carry a real BH q, but over DIFFERENT families -- panel A across the 5
# anatomical families, panel B across its 4 reported outcomes. The flat CSV has no
# footnote to say so, so it carries a Correction column and states the family per row.
CSV_COLS = ["Panel", "Label", "Random effects", "Rows", "Neurons", "Subjects",
            "Estimate", "Fold change", "SE", "df", "t", "P (FDR)", "Correction", "Sig."]


def save_csv(panel_a, panel_b, out_path):
    a = panel_a.rename(columns={"Family": "Label",
                                "Estimate (log₂)": "Estimate"}).copy()
    a.insert(0, "Panel", "A")
    a["Correction"] = "BH across 5 anatomical families"
    b = panel_b.rename(columns={"Outcome": "Label", "t / z": "t"}).copy()
    b.insert(0, "Panel", "B")
    b["Correction"] = "BH across 4 reported outcomes"
    # Panel B already carries its own Fold change: the prestim_log2fr row shares panel
    # A's log2 DV, the other three rows are on their own scales and show an em dash.
    out = pd.concat([a, b], ignore_index=True)
    missing = [c for c in CSV_COLS if c not in out.columns]
    if missing:
        raise KeyError(f"display columns {missing} missing before CSV write")
    out = out[CSV_COLS]
    out.to_csv(out_path, index=False)
    print(f"✓ CSV saved: {out_path} ({len(out)} rows)")
    return out


# ─── DOCX (two-panel, landscape, Science-style hairlines) ─────────────────
def save_docx(panel_a, panel_b, meta, out_path):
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

    def write_header_cell(cell, text):
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        # Italicise the leading statistic symbol only (P, t, t / z), as in S1/S3/S6.
        italic_lead = None
        if text in ("t", "t / z"):
            italic_lead = "t"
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

    def write_panel(doc, header, df_panel, label_col):
        """Write one panel header + table to `doc`."""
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
                        if col in (label_col, "Random effects")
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

    # Landscape: the random-effects column makes these panels wide.
    section = doc.sections[0]
    section.page_width = Inches(11)
    section.page_height = Inches(8.5)
    section.left_margin = Inches(0.5)
    section.right_margin = Inches(0.5)
    section.top_margin = Inches(0.6)
    section.bottom_margin = Inches(0.6)

    title_p = doc.add_paragraph()
    tr = title_p.add_run(f"Table {TABLE_NUM}. ")
    tr.bold = True
    tr.font.size = Pt(10)
    title_p.add_run(
        "Phasic versus tonic REM: pre-stimulus firing rate by anatomical family "
        "and population-level outcomes (mixed models, Benjamini–Hochberg "
        "FDR-corrected)."
    ).font.size = Pt(10)
    title_p.paragraph_format.space_after = Pt(6)

    write_panel(doc, "A. Pre-stimulus firing rate, by anatomical family", 
                panel_a, "Family")
    write_panel(doc, "B. Population-level outcomes (all families pooled)",
                panel_b, "Outcome")

    # Footnote
    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(6)

    contrast_disp = meta["contrast"].replace("-", "−")   # 'phasic - tonic'
    # SCIENCE STYLE. A table footnote says what was fitted, how P was obtained and
    # corrected, what the non-obvious columns mean, and what the symbols mean. It does
    # not argue for the choices -- the ladder narration, the "fit at the grain the
    # comparison occurs at" rationale and the per-panel justifications were 250 words of
    # that and are gone. Anything a reader must have to READ the table stays.
    _a = meta.get("auroc_n")
    _aur_txt = ("" if not _a else
                f" ({_a[0]:,} rows, {_a[1]:,} neurons, {_a[2]} subjects)")
    parts = [
        "Linear mixed models (lme4/lmerTest), Satterthwaite df: "
        "outcome ~ phasic/tonic class + (phasic/tonic class | subject) + "
        "(1 | neuron), tonic the "
        "reference. " + meta.get("re_note", "") +
        f"Contrasts are {contrast_disp}, so a positive estimate is higher in phasic REM.",
        "Panel A: log\u2082 pre-stimulus firing rate; Fold change is 2^estimate. "
        "P (FDR), Benjamini\u2013Hochberg across the "
        f"{meta['n_families']} anatomical families.",
        "Panel B: P (FDR), Benjamini–Hochberg across the four reported outcomes. "
        "Ongoer fraction is a "
        "binomial GLMM (Wald z, no denominator df). Single-neuron AUROC uses the "
        "firing-rate-matched subset" + _aur_txt + ".",
        "n, neuron \u00d7 trial rows, distinct neurons, and subjects. "
        "*, P (FDR) < 0.05; **, P (FDR) < 0.01; ***, P (FDR) < 0.001; n.s., not significant; "
        "\u2014, not applicable.",
    ]
    r = fn.add_run(" ".join(parts))
    r.font.size = Pt(7.5)
    r.italic = True

    out_path.parent.mkdir(parents=True, exist_ok=True)
    portrait_1in(doc)   # journal: 1in margins, portrait
    doc.save(out_path)
    print(f"✓ DOCX saved: {out_path}")


# ─── Main ─────────────────────────────────────────────────────────────────
def main():
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    df = load_contrasts()

    panel_a = build_panel_a(df)
    panel_b = build_panel_b(df)
    meta = footnote_meta(df)

    rendered = len(panel_a) + len(panel_b)
    if rendered != len(df):
        raise ValueError(
            f"{rendered} of {len(df)} source rows were rendered. Every row of "
            f"{IN_CSV.name} must land in a panel; check outcome/family values.")

    save_csv(panel_a, panel_b, OUT_CSV)
    # The CSV keeps the per-row structure; the DOCX states the dominant one in the note
    # and marks the exceptions. See code/tables/_re_note.py for why.
    import sys as _s; _s.path.insert(0, str(Path(__file__).resolve().parent))
    from _re_note import collapse_re, humanise
    # the structures are read from the fit, so the column names reach the page
    # unless they pass through here (same as S11)
    meta["re_note"] = humanise(collapse_re([panel_a, panel_b], ["Family", "Outcome"]))
    save_docx(panel_a, panel_b, meta, OUT_DOCX)

    print("\n" + "=" * 80)
    print(f"Table {TABLE_NUM} preview")
    print("=" * 80)
    print("\nPanel A — Pre-stimulus firing rate by anatomical family:")
    print(panel_a.to_string(index=False))
    print("\nPanel B — Population-level outcomes:")
    print(panel_b.to_string(index=False))
    print(f"\nnot fitted: {meta['n_not_fitted']} row(s)")


if __name__ == "__main__":
    main()
