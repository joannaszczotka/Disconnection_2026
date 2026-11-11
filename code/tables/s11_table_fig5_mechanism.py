"""
Render Table S11 (Fig. 5 mechanism models) as a Science-style DOCX from the results CSV
written by code/analysis/12_fig5_mechanism_lmm.R.

Two panels, matching the two model families:

    A. Linear mixed models — ensemble persistence (tau) and the fraction of the
       cortical population recruited, against OFF onset (NREM) and the crowded
       fraction (REM). Slopes are per 1 SD of the predictor, z-scored WITHIN subject.

       The second outcome CHANGED on 2026-11-02, from "cortical reach" (a count of
       recruited REGIONS, 3-7 per trial) to "delta neurons active (%)" (the % of that
       trial's cortical units crossing 1 SD above their own baseline in 0-190 ms, minus
       the same count over the 190 ms before the stimulus). The rows are in percentage
       points of UNITS and are not comparable with any earlier reach row.
    B. Binomial GLMMs — arousal against pre-stimulus SWA (NREM) and pre-stimulus
       cortical rate (REM), reported as odds ratios per 1 SD.
    C. Tier interaction — added 2026-11-02, when Fig. 5 gained brainstem counterparts
       to the two cosine panels (B cortex / C brainstem in NREM, G cortex / H brainstem
       in REM). Those four panels claim the effect is LOCAL TO CORTEX, and a significant
       cortex fit next to a non-significant brainstem fit does not show that — it is an
       argument from absence, answered with "brainstem is underpowered". Panel C reports
       the interaction, which is the actual test, and under it the simple slope within
       each tier, because a reader needs both "they differ" and "here is each".

       Panel C carries a per-row random-effects column, as tables S11/S12 do: the ladder
       lands differently for the interaction models than for M1/M3, and that conditions
       how the estimate should be read, so it is reported rather than relegated to a note.

Mean cosine over a fixed window is deliberately absent: the claim is about how long the
evoked pattern persists, which tau expresses and a window mean cannot.

Reads:  tables/table_s11_fig5_mechanism.csv
Writes: tables/table_s11_fig5_mechanism.docx
"""

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code"))
import config as _cfg                                    # variant-aware paths

TAB_DIR = _cfg.TAB_DIR
IN_CSV = TAB_DIR / "table_s11_fig5_mechanism.csv"
OUT_DOCX = TAB_DIR / "table_s11_fig5_mechanism.docx"
if len(sys.argv) >= 2: IN_CSV = Path(sys.argv[1])
if len(sys.argv) >= 3: OUT_DOCX = Path(sys.argv[2])

OUTCOME = {"tau": "Ensemble persistence, tau (ms)",
           "neurons active": "\u0394 neurons active (%, 0\u2013190 ms)",
           # kept only so an OLD results CSV still renders with its own label; the
           # current chain never emits it (reach_per_trial.parquet is a dead input)
           "reach": "Cortical reach (fraction of regions) [SUPERSEDED]",
           "arousal": "Arousal (yes/no)"}
PRED = {"OFF onset": "OFF onset (NREM)", "crowding": "Crowded fraction (REM)",
        "pre-stim SWA": "Pre-stimulus SWA (NREM)",
        "pre-stim rate": "Pre-stimulus cortical rate (REM)",
        # panel C. "x tier" is the interaction; "<pred>, <tier>" is a simple slope.
        # Cortex is the reference level, so the interaction reads brainstem MINUS cortex.
        "OFF onset x tier": "OFF onset (NREM) \u00d7 tier  [brainstem \u2212 cortex]",
        "crowding x tier": "Crowded fraction (REM) \u00d7 tier  [brainstem \u2212 cortex]",
        "OFF onset, cortex": "    simple slope, OFF onset (NREM) in cortex",
        "OFF onset, brainstem": "    simple slope, OFF onset (NREM) in brainstem",
        "crowding, cortex": "    simple slope, crowded fraction (REM) in cortex",
        "crowding, brainstem": "    simple slope, crowded fraction (REM) in brainstem"}
# Which Fig. 5 panel each row backs. Read from the results CSV's `fig_panels` column,
# which 12_fig5_mechanism_lmm.R writes; blank for rows whose panel letter is not
# recorded anywhere in the repo, which is better than guessing one into a published table.
PANEL_COL = "Fig. 5 panel"


def fmt_p(p):
    if pd.isna(p): return "—"
    if p < 1e-4:  return f"{p:.1e}".replace("e-0", "e−").replace("e-", "e−")
    return f"{p:.4f}".rstrip("0").rstrip(".")


def split_label(m):
    """'M1 tau ~ OFF onset' -> ('tau', 'OFF onset')"""
    body = m.split(" ", 1)[1]
    out, pred = [s.strip() for s in body.split("~")]
    return out, pred


def build(df):
    rows = []
    for _, r in df.iterrows():
        out, pred = split_label(r["model"])
        binom = r["panel"] == "B"
        eff = (f"{r['OR']:.3f} ({r['OR_low']:.3f}–{r['OR_high']:.3f})" if binom
               else f"{r['estimate']:+.4f} ({r['ci_low']:+.4f}–{r['ci_high']:+.4f})")
        rows.append({
            "panel": r["panel"],
            PANEL_COL: str(r.get("fig_panels", "") or "").replace(" vs ", " vs. "),
            "Outcome": OUTCOME.get(out, out),
            "Predictor": PRED.get(pred, pred),
            ("OR (95% CI)" if binom else "Slope (95% CI)"): eff,
            "z" if binom else "t": f"{r['stat']:.2f}",
            "P": fmt_p(r["p"]),
            "P (BH-FDR)": fmt_p(r["p_bh"]),
            "Random effects": str(r.get("random_effects", "")),
            "Trials": f"{int(r['n']):,}",
            "Subjects": str(int(r["n_subjects"])),
        })
    d = pd.DataFrame(rows)
    # the panels use different effect columns (slope/t vs OR/z); building one frame
    # leaves the other panel's columns all-NaN, so drop empties per panel.
    # `drop` removes what a panel does not report AT ALL: the Fig. 5 panel letter and the
    # per-row random structure are panel C's, so A and B keep the shape they had and
    # nothing about the published panels moves.
    def _clean(sub, drop=()):
        sub = sub.drop(columns=["panel", *drop])
        keep = [c for c in sub.columns
                if sub[c].notna().any()
                and (sub[c].astype(str).str.strip() != "").any()
                and (sub[c].astype(str) != "nan").any()]
        order = [c for c in [PANEL_COL, "Outcome", "Predictor", "Slope (95% CI)",
                             "OR (95% CI)", "t", "z", "P", "P (BH-FDR)",
                             "Random effects", "Trials", "Subjects"] if c in keep]
        return sub[order]
    AB_DROP = (PANEL_COL, "Random effects")
    return (_clean(d[d.panel == "A"], AB_DROP), _clean(d[d.panel == "B"], AB_DROP),
            _clean(d[d.panel == "C"]))


def save_docx(panels, out_path, notes, title):
    """`panels` is a list of (header, dataframe); empty frames are skipped so an older
    results CSV with no tier rows still renders as the two-panel table it was.

    HOUSE STYLE (matches s12_table_crowding.py and s14_table_arousal_prestim.py, which
    are the reference for every supplementary stat table):
      title    one paragraph, bold "Table S11. " run then the sentence, both 10 pt
      panel    bold + italic 9 pt, 8 pt before / 2 pt after
      footnote ONE consolidated paragraph, italic 7.5 pt, 8 pt before
    This table used to emit no title at all, "(A)" style panel heads, and each note as
    its own 8 pt paragraph -- eight loose italic lines where the other tables have one.
    """
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    doc = Document()
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(9)

    tp = doc.add_paragraph()
    tr = tp.add_run("Table S11. ")
    tr.bold = True
    tr.font.size = Pt(10)
    tp.add_run(title).font.size = Pt(10)
    tp.paragraph_format.space_after = Pt(6)

    def rule(cell, edge, sz=6):
        tcPr = cell._tc.get_or_add_tcPr()
        borders = tcPr.find(qn("w:tcBorders"))
        if borders is None:
            borders = OxmlElement("w:tcBorders"); tcPr.append(borders)
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single"); el.set(qn("w:sz"), str(sz))
        el.set(qn("w:color"), "000000"); borders.append(el)

    def panel(header, d):
        p = doc.add_paragraph(); r = p.add_run(header)
        r.bold = True; r.italic = True; r.font.size = Pt(9)
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        t = doc.add_table(rows=len(d) + 1, cols=len(d.columns))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, c in enumerate(d.columns):
            cell = t.cell(0, j); cell.text = ""
            run = cell.paragraphs[0].add_run(c)
            run.bold = True; run.font.size = Pt(9)
            if c in ("P", "P (BH-FDR)", "t", "z"): run.italic = True
            rule(cell, "top"); rule(cell, "bottom")
        left = {PANEL_COL, "Outcome", "Predictor", "Random effects"}
        for i, (_, row) in enumerate(d.iterrows(), start=1):
            for j, c in enumerate(d.columns):
                cell = t.cell(i, j); cell.text = ""
                run = cell.paragraphs[0].add_run(str(row[c])); run.font.size = Pt(9)
                cell.paragraphs[0].alignment = (WD_ALIGN_PARAGRAPH.LEFT if c in left
                                                else WD_ALIGN_PARAGRAPH.CENTER)
                if i == len(d): rule(cell, "bottom")
        doc.add_paragraph()

    for header, d in panels:
        if d is None or d.empty:
            continue
        panel(header, d)
    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(8)
    fr = fn.add_run(" ".join(notes))
    fr.font.size = Pt(7.5)
    fr.italic = True
    doc.save(out_path)


def main():
    df = pd.read_csv(IN_CSV)
    A, B, C = build(df)
    # panel C prints its own structure per row, so the collective note covers A and B
    re_used = sorted(set(df.loc[df.panel != "C", "random_effects"]))
    notes = [
        # House style (S11, S13): the footnote OPENS with how the models were fitted and
        # how P values were obtained. This table stated neither -- it began mid-stream with
        # the z-scoring -- so a reader had no way to know panel B's z is Wald rather than
        # Satterthwaite, or why B carries no df.
        "Linear mixed models fitted with lme4 (REML) and tested with lmerTest, with "
        "degrees of freedom and P values from the Satterthwaite approximation "
        "(panels A and C); panel B is a binomial generalised linear mixed model with a "
        "logit link, tested by Wald z, for which no denominator degrees of freedom are "
        "defined and odds ratios are reported alongside the log-odds estimate.",
        "Predictors z-scored within subject, so each slope is a within-animal effect per "
        "1 SD and cannot be carried by between-animal differences.",
        "Random effects: " + "; ".join(re_used) + ". Terms were dropped from the full "
        "subject/session/probe/region structure only where the fit was singular.",
        "P values are two-sided. BH-FDR is applied WITHIN family: across the six models "
        "of panels A and B, and separately across the two interaction tests of panel C. "
        "The panel C simple slopes carry an uncorrected P and no BH value \u2014 they "
        "decompose an interaction that has already been corrected, rather than adding two "
        "further independent tests.",
        "Unit of analysis is the trial. Animal-level paired tests agree in direction for "
        "every model and are reported in the main text.",
    ]
    if any("neurons active" in m for m in df.model):
        # index 2, not 1: the method sentence now occupies 0 and the z-scoring note 1, and
        # this note was written to FOLLOW the z-scoring note, not precede it.
        notes.insert(2, "\u0394 neurons active (%) is, per trial, the percentage of that "
                        "trial's cortical units crossing 1 SD above their own baseline at "
                        "any point in 0\u2013190 ms, minus the same count over the 190 ms "
                        "before the stimulus, so each trial carries its own chance level. "
                        "It replaces the earlier \u201ccortical reach\u201d outcome, which "
                        "counted recruited regions; the two are not comparable.")
    if not C.empty:
        notes.append(
            "Panel C. Tier is a two-level factor with CORTEX as the reference, so the "
            "interaction is the brainstem slope minus the cortical one; a confidence "
            "interval spanning zero means the two tiers are not distinguishable, NOT "
            "that the brainstem slope is zero. The predictor is z-scored within subject "
            "over the pooled frame rather than within subject \u00d7 tier, so one SD "
            "means the same thing in both arms; the cortical simple slope is therefore "
            "close to, but not identical with, the corresponding row of panel A.")
        notes.append(
            "Panel C simple slopes are estimated marginal trends (emmeans) from the same "
            "fitted interaction model as the row above them, with Satterthwaite degrees "
            "of freedom, so they are consistent with it by construction.")
        notes.append(
            "Panel C is complete-case on tau, which is undefined where the trajectory "
            "never falls below half its peak; that happens more often in brainstem than "
            "in cortex, so the two arms are not selected identically. The NREM "
            "interaction holds in the same direction on the mean 0\u2013200 ms cosine, "
            "which has no missing values, and the REM interaction is null on both.")
    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    save_docx([("A. Response collapse on OFF timing and crowding "
                "(linear mixed models)", A),
               ("B. Arousal on pre-stimulus state "
                "(binomial generalised linear mixed models)", B),
               ("C. Tier interaction: is the effect local to cortex?", C)],
              OUT_DOCX, notes,
              "Trial-level mixed models underlying Fig. 5: cortical response measures "
              "on OFF timing and on crowding, arousal on pre-stimulus state, and the "
              "cortex\u2013brainstem interaction (Benjamini\u2013Hochberg "
              "FDR-corrected within family).")
    for d in (A, B, C):
        if not d.empty:
            print(d.to_string(index=False)); print()
    print(f"wrote {OUT_DOCX}")


if __name__ == "__main__":
    main()
