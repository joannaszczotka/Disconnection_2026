"""
Table S4: Sensory responsiveness analyses controlling for trial count (fig. S8).

Two panels in one supplementary table:

  A) Trial-count-adjusted GLMM (all units): state contrasts at fixed
     log2(trials), plus the log2(trials) covariate effect.
     Source: 3_trialcountA_glmm.R -> pvalues_trialcount.csv  (fig. S8A)

  B) Matched-power subset GLMM: state contrasts restricted to probe x stimulus
     units where all three states have >=20 trials. Replaces the Wilcoxon
     signed-rank test reported originally.
     Source: 3_trialcountB_glmm.R -> pvalues_figS6_matched.csv  (fig. S8B -- the FILENAME carries an old
     figure number from two renumberings ago; it is not fig. S6)

Inputs:
    data/r_stats/pvalues_trialcount.csv        (Panel A)
    data/r_stats/pvalues_figS6_matched.csv     (Panel B)

Outputs:
    tables/table_s4_trialcount.csv
    tables/table_s4_trialcount.docx

If only one input CSV is present, only that panel is rendered (the other is
skipped with a warning). Run after both R scripts have produced their CSVs.
"""

from pathlib import Path

import pandas as pd

# ─── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
import sys as _sp, pathlib as _pp
_sp.path.insert(0, str(_pp.Path(__file__).resolve().parent))
from _page import portrait_1in

R_STATS_DIR = _cfg.R_STATS
TAB_DIR = _cfg.TAB_DIR

# Renumbered 2026-11-06: the S-renumbering changed only the output FILENAME, so
# table_s4_trialcount.docx was still captioned "Table S7." in its own title.
TABLE_NUM = "S4"

# Display labels (Panel A)
TERM_LABELS = {
    "REM vs Wake (trials adj.)":  "REM vs. Wake",
    "REM vs NREM (trials adj.)":  "REM vs. NREM",
    "NREM vs Wake (trials adj.)": "NREM vs. Wake",
    "log2(trials)":               "log\u2082(trials)",
}

# Display labels (Panel B)
CONTRAST_LABELS = {
    "REM vs Wake":  "REM vs. Wake",
    "REM vs NREM":  "REM vs. NREM",
    "NREM vs Wake": "NREM vs. Wake",
}


# ─── Formatting ───────────────────────────────────────────────────────────
def fmt_p(p):
    if pd.isna(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def fmt_stat_row(label, r, label_col):
    """One display row: label + numeric stat columns."""
    stars = r.get("stars", "")
    stars = "" if pd.isna(stars) else str(stars).strip()
    return {
        label_col: label,
        "β":       f"{r['beta']:.3f}",
        "SE":      f"{r['se']:.3f}",
        "z":       f"{r['z']:.2f}",
        "P":       fmt_p(r["p_raw"]),
        "P (FDR)": fmt_p(r["q_fdr"]),
        "Sig.":    stars,
    }


def build_panel_a():
    """Load and format Panel A (trial-count-adjusted GLMM)."""
    path = R_STATS_DIR / "pvalues_trialcount.csv"
    if not path.exists():
        print(f"⚠ {path.name} not found — Panel A skipped "
              "(run 3_trialcountA_glmm.R first)")
        return None, {}
    df = pd.read_csv(path)
    df["stars"] = df["stars"].fillna("")
    rows = [
        fmt_stat_row(TERM_LABELS.get(r["term"], r["term"]), r, "Term")
        for _, r in df.iterrows()
    ]
    meta = {
        "re_used": str(df["re_used"].iloc[0]) if "re_used" in df.columns else "",
        "neuron_in_primary": (bool(df["neuron_in_primary"].iloc[0])
                              if "neuron_in_primary" in df.columns else None),
    }
    print(f"✓ Panel A: {len(rows)} rows from {path.name}")
    return pd.DataFrame(rows), meta


def build_panel_b():
    """Load and format Panel B (matched-power subset GLMM)."""
    path = R_STATS_DIR / "pvalues_figS6_matched.csv"
    if not path.exists():
        print(f"⚠ {path.name} not found — Panel B skipped "
              "(run 3_trialcountB_glmm.R first)")
        return None, {}
    df = pd.read_csv(path)
    df["stars"] = df["stars"].fillna("")
    rows = [
        fmt_stat_row(CONTRAST_LABELS.get(r["contrast"], r["contrast"]),
                     r, "Contrast")
        for _, r in df.iterrows()
    ]

    def first_or_none(col, cast):
        if col not in df.columns or df[col].isna().all():
            return None
        try:
            return cast(df[col].iloc[0])
        except (TypeError, ValueError):
            return None

    meta = {
        "re_used":      str(df["re_used"].iloc[0]) if "re_used" in df.columns else "",
        "n_probe_stim": first_or_none("n_probe_stim", int),
        "n_subjects":   first_or_none("n_subjects", int),
        "pct_W":        first_or_none("pct_W", float),
        "pct_N":        first_or_none("pct_N", float),
        "pct_R":        first_or_none("pct_R", float),
    }
    print(f"✓ Panel B: {len(rows)} rows from {path.name}")
    return pd.DataFrame(rows), meta


# ─── CSV (flat: Panel column + label column + stats) ──────────────────────
def save_csv(panel_a, panel_b, out_path):
    chunks = []
    if panel_a is not None:
        a = panel_a.rename(columns={"Term": "Label"}).copy()
        a.insert(0, "Panel", "A")
        chunks.append(a)
    if panel_b is not None:
        b = panel_b.rename(columns={"Contrast": "Label"}).copy()
        b.insert(0, "Panel", "B")
        chunks.append(b)
    if not chunks:
        print("⚠ No panels to write — CSV skipped")
        return
    pd.concat(chunks, ignore_index=True).to_csv(out_path, index=False)
    print(f"✓ CSV saved: {out_path}")


# ─── DOCX (two-panel, portrait, Science-style hairlines) ──────────────────
def save_docx(panel_a, meta_a, panel_b, meta_b, out_path):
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
        italic_lead = None
        if text == "z":
            italic_lead = "z"
        elif text == "P" or text.startswith("P ") or text.startswith("q "):
            italic_lead = text[0]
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

        center_cols = {"β", "SE", "z", "P", "P (FDR)", "Sig."}
        for i, (_, rd) in enumerate(df_panel.iterrows()):
            for j, col in enumerate(df_panel.columns):
                c = t.rows[i + 1].cells[j]
                c.text = str(rd[col])
                for p in c.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(8)
                    p.alignment = (
                        WD_ALIGN_PARAGRAPH.LEFT if col == label_col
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

    # Portrait
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    # Title
    title_p = doc.add_paragraph()
    tr = title_p.add_run(f"Table {TABLE_NUM}. ")
    tr.bold = True
    tr.font.size = Pt(10)
    title_p.add_run(
        "Sensory responsiveness across brain states with controls for trial "
        "count (neuron-level binomial GLMM)."
    ).font.size = Pt(10)
    title_p.paragraph_format.space_after = Pt(6)

    if panel_a is not None:
        write_panel(
            doc,
            "A. Trial-count-adjusted GLMM (all units, log\u2082(trials) covariate)",
            panel_a, "Term",
        )

    if panel_b is not None:
        # Build a contextual header line for Panel B with subset n's
        n_ps = meta_b.get("n_probe_stim")
        n_sj = meta_b.get("n_subjects")
        extra = []
        if n_ps is not None:
            extra.append(f"n = {n_ps} probe\u00d7stimulus units")
        if n_sj is not None:
            extra.append(f"{n_sj} subjects")
        extra_str = f" ({', '.join(extra)})" if extra else ""
        write_panel(
            doc,
            f"B. Matched-power subset GLMM{extra_str}",
            panel_b, "Contrast",
        )

    # Footnote
    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(6)

    parts = []
    if panel_a is not None:
        from _re_note import humanise
        re_a = humanise(meta_a.get("re_used", ""))
        # THE FAMILY IS THREE, NOT TWO (corrected 2026-11-30). 3_trialcountA_glmm.R
        # corrects across all three state contrasts: the stored q values are exactly
        # 3/2 of what a family of two gives. NREM-vs-Wake's q equals its p only
        # because BH leaves the largest member of a family unchanged, which is what
        # made it look excluded. Panel B really does use a family of two -- the two
        # scripts disagree -- so the panels are described separately.
        a_text = (
            "Panel A: neuron-level binomial GLMM fit across all units, "
            "responder status ~ state + log\u2082(trials) + random effects "
            f"({re_a if re_a else 'random-effects structure stored in the source CSV'}); "
            "lme4; wake as the reference level; trial-count "
            "covariate centred at the mean. State contrasts are therefore the "
            "state effect at fixed log\u2082(trials). The log\u2082(trials) row "
            "is the covariate effect (higher trial count \u2192 higher detection). "
            "P (FDR), Benjamini\u2013Hochberg across the three state "
            "contrasts; the log\u2082(trials) row is a covariate rather than a "
            "contrast and is uncorrected."
        )
        parts.append(a_text)

    if panel_b is not None:
        from _re_note import humanise as _hum
        re_b = _hum(meta_b.get("re_used", ""))
        pct_bits = []
        for s, lab in [("pct_W", "Wake"), ("pct_N", "NREM"), ("pct_R", "REM")]:
            v = meta_b.get(s)
            if v is not None:
                pct_bits.append(f"{lab} {v:.1f}%")
        pct_str = ("; responder fractions: " + ", ".join(pct_bits)) if pct_bits else ""
        b_text = (
            "Panel B: matched-power subset, restricted to probe \u00d7 stimulus "
            "units in which all three states had \u226520 trials. Binomial GLMM "
            "fit as responder status ~ state + random effects "
            f"({re_b if re_b else 'random-effects structure stored in the source CSV'}); "
            "wake as the reference. "
            "P (FDR), Benjamini\u2013Hochberg across the two REM contrasts, "
            "with NREM vs wake reported uncorrected" + pct_str + "."
        )
        parts.append(b_text)

    parts.append(
        "*, P (FDR) < 0.05; **, P (FDR) < 0.01; ***, P (FDR) < 0.001; n.s., not significant. "
        "\u03b2, log-odds coefficient. P, two-sided Wald test."
    )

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
    panel_a, meta_a = build_panel_a()
    panel_b, meta_b = build_panel_b()

    if panel_a is None and panel_b is None:
        raise FileNotFoundError(
            "Neither pvalues_trialcount.csv nor pvalues_figS6_matched.csv "
            "was found. Run 3_trialcountA_glmm.R and/or 3_trialcountB_glmm.R."
        )

    save_csv(panel_a, panel_b, TAB_DIR / "table_s4_trialcount.csv")
    save_docx(panel_a, meta_a, panel_b, meta_b,
              TAB_DIR / "table_s4_trialcount.docx")

    print("\n" + "=" * 80)
    print(f"Table {TABLE_NUM} preview")
    print("=" * 80)
    if panel_a is not None:
        print("\nPanel A — Trial-count-adjusted GLMM:")
        print(panel_a.to_string(index=False))
    if panel_b is not None:
        print("\nPanel B — Matched-power subset GLMM:")
        print(panel_b.to_string(index=False))


if __name__ == "__main__":
    main()