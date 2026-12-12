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

       Panel C carries a per-row random-effects column, as tables S13/S14 do: the ladder
       lands differently for the interaction models than for M1/M3, and that conditions
       how the estimate should be read, so it is reported rather than relegated to a note.

Mean cosine over a fixed window is deliberately absent: the claim is about how long the
evoked pattern persists, which tau expresses and a window mean cannot.

Reads:  tables/table_s11_fig5_mechanism.csv
Writes: tables/table_s11_fig5_mechanism.docx
"""

import sys
from pathlib import Path

import re
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code"))
import config as _cfg                                    # variant-aware paths
import sys as _sp, pathlib as _pp
_sp.path.insert(0, str(_pp.Path(__file__).resolve().parent))
from _page import portrait_1in


TAB_DIR = _cfg.TAB_DIR
IN_CSV = TAB_DIR / "table_s11_fig5_mechanism.csv"
OUT_DOCX = TAB_DIR / "table_s11_fig5_mechanism.docx"
if len(sys.argv) >= 2: IN_CSV = Path(sys.argv[1])
if len(sys.argv) >= 3: OUT_DOCX = Path(sys.argv[2])

OUTCOME = {"tau": "Time from peak to half-peak (t½, ms)",
           "neurons active": "\u0394 neurons active (%, 0\u2013190 ms)",
           # kept only so an OLD results CSV still renders with its own label; the
           # current chain never emits it (reach_per_trial.parquet is a dead input)
           "reach": "Cortical reach (fraction of regions) [SUPERSEDED]",
           "arousal": "Arousal (yes/no)",
           "cos_win": "Mean cosine to the wake template (0\u2013200 ms)",
           "cos_early": "Mean cosine to the wake template (0\u201380 ms)"}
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

# Panel D predictors arrive as "stratum (<stimulus>: <level> vs noOFF)" -- the R side
# carries the staged level names so the row stays traceable to fig5_cos_strata.csv.
# Those names are repo identifiers and must not reach a reader, so they are rewritten
# here, where every other label for this table is also set.
STRATUM = {"noOFF": "no OFF 50\u2013200 ms",
           "atOnset": "OFF present at stimulus onset",
           "w50_130": "OFF onset 50\u2013130 ms", "w130_200": "OFF onset 130\u2013200 ms"}
STIM = {"flash": "flashes", "click": "clicks", "puff": "air puffs",
        "all": "all stimuli"}
_STRAT_RE = re.compile(r"^stratum \((\w+(?: \w+)?): (\w+) vs (\w+)\)$")
_STIM_RE  = re.compile(r"^(.+) \((flash|click|puff)\)$")


def pred_label(pred):
    m = _STIM_RE.match(pred)
    if m:
        base, stim = m.groups()
        return f"{PRED.get(base, base)}  [{STIM.get(stim, stim)}]"
    m = _STRAT_RE.match(pred)
    if not m:
        return PRED.get(pred, pred)
    stim, lvl, ref = m.groups()
    return (f"{STRATUM.get(lvl, lvl)} vs. {STRATUM.get(ref, ref)}"
            f"  [{STIM.get(stim, stim)}]")
# Which Fig. 5 panel each row backs. Read from the results CSV's `fig_panels` column,
# which 12_fig5_mechanism_lmm.R writes; blank for rows whose panel letter is not
# recorded anywhere in the repo, which is better than guessing one into a published table.
PANEL_COL = "Fig. 5 panel"

# Fig. 5 panel letters, keyed on MODEL rather than on the incoming label.
#
# 12_fig5_mechanism_lmm.R records a `fig` string beside each model, and those strings are
# the pre-2026-11-06 layout -- from before fig 5 moved to puff and split the cosine panels
# by tier. Panel C PRINTS this column, so a reader checking the cortex-vs-brainstem
# contrast was sent to the NREM film (B) and the recruitment panel (C).
#
# The remap lives HERE, not in the R script, because a panel letter is a property of the
# current figure layout, not of the model. Changing it in R means re-fitting every lme4
# model in fig 5 to regenerate a string column -- exposure (a different ladder rung, a
# convergence difference) with no upside. The R script keeps recording WHICH MODEL each
# row is; this file owns which letter that model is drawn as.
#
# Keyed on model, not on the old letter, because the old letters are ambiguous: "B" means
# the tau model in panel A and the cortex simple slope in panel C, which map to different
# letters now. Keyed this way the map is also idempotent.
#
# Current letters, from fig5_mechanism.py ORDER (verified against the render):
#   C  Δ neurons active ~ OFF onset   D  CORTEX cosine   E  BRAINSTEM cosine
#   G  Δ neurons active ~ crowding    H  CORTEX cosine   I  BRAINSTEM cosine
FIG5_PANEL = {
    "M1 tau ~ OFF onset":             "D, E",
    "M2 neurons active ~ OFF onset":  "C",
    "M3 tau ~ crowding":              "H, I",
    "M4 neurons active ~ crowding":   "G",
    "M7 tau ~ OFF onset x tier":      "D vs E",
    "M7 tau ~ OFF onset, cortex":     "D",
    "M7 tau ~ OFF onset, brainstem":  "E",
    "M8 tau ~ crowding x tier":       "H vs I",
    "M8 tau ~ crowding, cortex":      "H",
    "M8 tau ~ crowding, brainstem":   "I",
}


def _mn(s):
    """ASCII hyphen -> U+2212, as in s1_table_adaptation.py. A column that mixes the
    two characters for the same sign reads as a typo."""
    return s.replace("-", "−")


def fmt_p(p):
    if pd.isna(p): return "—"
    # emmeans underflows to exactly 0 on the largest panel-D contrasts (|t| > 16 on
    # ~19,600 df). "P = 0" is not a p-value; report the floor of what double precision
    # can resolve and let the t column carry the magnitude.
    if p <= 0:    return "<1×10⁻¹⁶"
    if p < 1e-4:  return f"{p:.1e}".replace("e-0", "e−").replace("e-", "e−")
    return f"{p:.4f}".rstrip("0").rstrip(".")


def split_label(m):
    """'M1 tau ~ OFF onset' -> ('tau', 'OFF onset')"""
    body = m.split(" ", 1)[1]
    out, pred = [s.strip() for s in body.split("~")]
    return out, pred


def _humanise_re(s):
    """Column identifiers in the random-effects column read as repo names otherwise."""
    try:
        from _re_note import humanise
    except ImportError:
        return s
    return humanise(s)


def build(df):
    rows = []
    for _, r in df.iterrows():
        out, pred = split_label(r["model"])
        binom = r["panel"] == "B"
        # " to ", not an en-dash. The bounds carry an explicit sign, so a dash runs
        # straight into the next minus -- "(-2.1867–-0.7591)" -- which reads as one
        # mangled number and hides that both bounds are negative. s1_table_adaptation.py
        # uses the same idiom. _mn then matches the P column, which already prints a true
        # minus, so one row cannot show two different characters for the same sign.
        eff = _mn(f"{r['OR']:.3f} ({r['OR_low']:.3f} to {r['OR_high']:.3f})" if binom
                  else f"{r['estimate']:+.4f} ({r['ci_low']:+.4f} to {r['ci_high']:+.4f})")
        rows.append({
            "panel": r["panel"],
            # FIG5_PANEL first; the recorded `fig_panels` only as a fallback for a model
            # the map does not know, so a newly added row shows the R label rather than
            # a blank, and the omission is visible in review.
            PANEL_COL: FIG5_PANEL.get(
                str(r["model"]),
                str(r.get("fig_panels", "") or "")).replace(" vs ", " vs. "),
            "Outcome": OUTCOME.get(out, out),
            "Predictor": pred_label(pred),
            ("OR (95% CI)" if binom else "Slope (95% CI)"): eff,
            "z" if binom else "t": _mn(f"{r['stat']:.2f}"),
            "P": fmt_p(r["p"]),
            "P (FDR)": fmt_p(r["p_bh"]),
            "Random effects": _humanise_re(str(r.get("random_effects", ""))),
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
                             "OR (95% CI)", "t", "z", "P", "P (FDR)",
                             "Random effects", "Trials", "Subjects"] if c in keep]
        return sub[order]
    AB_DROP = (PANEL_COL, "Random effects")
    return (_clean(d[d.panel == "A"], AB_DROP), _clean(d[d.panel == "B"], AB_DROP),
            _clean(d[d.panel == "C"]), _clean(d[d.panel == "D"]))


def save_docx(panels, out_path, notes, title):
    """`panels` is a list of (header, dataframe); empty frames are skipped so an older
    results CSV with no tier rows still renders as the two-panel table it was.

    HOUSE STYLE (matches s13_table_crowding.py and s15_table_arousal_prestim.py, which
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
    doc.styles["Normal"].font.size = Pt(8)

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
            run.bold = True; run.font.size = Pt(8)
            if c in ("P", "P (FDR)", "t", "z"): run.italic = True
            rule(cell, "top"); rule(cell, "bottom")
        left = {PANEL_COL, "Outcome", "Predictor", "Random effects"}
        for i, (_, row) in enumerate(d.iterrows(), start=1):
            for j, c in enumerate(d.columns):
                cell = t.cell(i, j); cell.text = ""
                run = cell.paragraphs[0].add_run(str(row[c])); run.font.size = Pt(8)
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
    portrait_1in(doc)   # journal: 1in margins, portrait
    doc.save(out_path)


def main():
    df = pd.read_csv(IN_CSV)
    # IN_CSV is written by 12_fig5_mechanism_lmm.R and is also the table's shipped
    # machine-readable sibling, so its fig_panels column has to agree with the DOCX or
    # the data release contradicts the table. Correct it here, from the same map, rather
    # than re-running the models to change a label. Keyed on model, so running this twice
    # is a no-op.
    if "fig_panels" in df.columns:
        _fixed = df["model"].astype(str).map(FIG5_PANEL)
        _n = int((_fixed.notna() & (_fixed != df["fig_panels"])).sum())
        df["fig_panels"] = _fixed.fillna(df["fig_panels"])
        if _n:
            df.to_csv(IN_CSV, index=False)
            print(f"fig_panels: corrected {_n} row(s) in {IN_CSV.name}")
    A, B, C, D = build(df)
    # Panels A and B only. `panel != "C"` also swept in panel D, which carries its own
    # structure and is described in its own note.
    re_used = sorted(set(df.loc[df.panel.isin(["A", "B"]), "random_effects"]))
    # (humanise applied below, after the import)
    # Panel C used to print its own structure per row. It is now collapsed the same way
    # A and B are -- dominant structure in the note, exceptions marked. See _re_note.py.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _re_note import collapse_re, humanise
    # Both the per-row structures and the collapsed panel-C note come out of the
    # data, so the raw column names reach the page unless they pass through here.
    _cnote = humanise(collapse_re([C], ["Predictor"]))
    # ONE ordered pass: how the models were fitted, what the predictors and outcomes
    # are, the random structure, the P-value treatment, then one note per panel that
    # needs one. The other tables in this series run 130-240 words; keep this one there.
    # Anything explaining WHY an analysis choice was made belongs in Methods, not here.
    notes = [
        "Linear mixed models (lme4/lmerTest) with Satterthwaite degrees of freedom, "
        "except panel B, a binomial GLMM reported as odds ratios with Wald z.",
        "Continuous predictors are z-scored within subject, so each slope is a "
        "within-animal effect per 1 SD.",
        "Random effects, panels A and B: " + "; ".join(humanise(r) for r in re_used)
        + ". Panel C: " + _cnote.replace("Random effects were ", "")
        + "Panel D: (1 | subject) + (1 | session), with (OFF stratum | subject) for the "
        "stratum rows. Terms were dropped only where a fit was singular.",
        "P values are two-sided, Benjamini\u2013Hochberg corrected within family; the "
        "panel C simple slopes decompose an already-corrected interaction and carry an "
        "uncorrected P.",
        "Unit of analysis: the trial, and the region-trial in panels C and D.",
    ]
    if any("neurons active" in m for m in df.model):
        notes.insert(2, "\u0394 neurons active (%) is, per trial, the percentage of a "
                        "trial\u2019s cortical units crossing 1 SD above their own baseline "
                        "within 0\u2013190 ms, minus the same count over the preceding "
                        "190 ms.")
    if not C.empty:
        notes.append(
            "Panel C: tier is two-level with cortex as the reference, so the interaction "
            "is the brainstem slope minus the cortical one; the simple slopes are marginal "
            "trends from the same fit, complete-case on t\u00bd.")
    if not D.empty:
        notes.append(
            "Panel D: effects are estimated within stimulus. An OFF period is counted when "
            "it covers at least 60% of a trial\u2019s recorded regions, minimum three, "
            "within 50\u2013200 ms of the stimulus; other trials are unclassified, and "
            "no-OFF trials may contain OFF periods outside that window. Trials with an OFF "
            "already under way at stimulus onset form a separate stratum. Cosine contrasts "
            "between OFF strata use the first 80 ms after the template peak.")
    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    save_docx([("A. Response collapse on OFF timing and crowding "
                "(linear mixed models)", A),
               ("B. Arousal on pre-stimulus state "
                "(binomial generalised linear mixed models)", B),
               ("C. Tier interaction: is the effect local to cortex?", C),
               ("D. Modality-resolved effects (figs. S23a, b)", D)],
              OUT_DOCX, notes,
              "Trial-level mixed models underlying Fig. 5: cortical response measures "
              "on OFF timing and on crowding, arousal on pre-stimulus state, and the "
              "cortex\u2013brainstem interaction (Benjamini\u2013Hochberg "
              "FDR-corrected within family).")
    for d in (A, B, C, D):
        if not d.empty:
            print(d.to_string(index=False)); print()
    print(f"wrote {OUT_DOCX}")


if __name__ == "__main__":
    main()
