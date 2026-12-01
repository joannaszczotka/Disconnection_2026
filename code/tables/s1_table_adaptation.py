#!/usr/bin/env python
"""Table S1 - adaptation of the evoked response across a session, by regime.

The inferential companion to fig S2. The figure shows trajectories and bootstrap bands;
this is the model behind them, fitted the way the rest of the paper fits things.

MODEL (code/analysis/18_adaptation_lmm.R)
    y ~ pos_c * regime + (pos_c | animal/session) + (1 | neuron_uid)
fitted separately per vigilance state and per anatomical unit. `pos_c` runs -0.5 to +0.5
across each session's own clicks, so a coefficient is the change in the evoked increment
in Hz from the first to the last click of that state.

PANEL A  the two divisions - forebrain (cortex+hippocampus+thalamus) and brainstem.
PANEL B  the same resolved to the five families.

TWO TERMS CARRY THE ARGUMENT, and they answer different questions:
    pos_c              the slope under the SUBMITTED 14-17 s schedule, which is the
                       reference level. This is the paper's own design.
    pos_c:regimefast   the EXTRA slope at 2 s ISI -- the positive control. A
                       measurement that cannot detect adaptation where it exists says
                       nothing when it fails to find it.

THE TRAIN ARM IS TWO ANIMALS per cell (forebrain animals 2+3, brainstem animals 1+2), which
is why `n animals (train)` is a column and not a footnote. Every interaction term in this
table rests on two animals however small its q is. Where the animal variance was not
identifiable the fit drops a rung and `random effects` says so.

q is Benjamini-Hochberg within each (panel, term, state) family -- i.e. across the units a
reader compares side by side in one row block.

Reads:  data/r_stats/<artifact>/adaptation/adaptation_contrasts.csv
Writes: tables/<artifact>/table_s1_adaptation.csv
        tables/<artifact>/table_s1_adaptation.docx

Run: DISCO_ARTIFACT=masked DISCO_COHORT=standard python code/tables/s1_table_adaptation.py
"""
import sys as _sys
from pathlib import Path as _P

_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import config as _cfg
import pandas as pd

R_DIR = _cfg.R_STATS / "adaptation"
TABLES_DIR = _cfg.TAB_DIR
TABLES_DIR.mkdir(parents=True, exist_ok=True)
IN_CSV   = R_DIR / "adaptation_contrasts.csv"
CSV_OUT  = TABLES_DIR / "table_s1_adaptation.csv"
DOCX_OUT = TABLES_DIR / "table_s1_adaptation.docx"

STATE_ORDER = ["W", "N", "R"]
STATE_LABEL = {"W": "Wake", "N": "NREM", "R": "REM"}
TERMS = [("pos_c", "14–17 s ISI")]
# The interaction (pos_c:regimefast) is NO LONGER a row block. The train arm has one
# session per animal, so the by-animal slope variance is unidentified and every RE rung
# went singular; a q on that term is not interpretable. It moves to the footnote, and
# panel C reports the train arm descriptively as per-session slopes.
TRAIN_IN = R_DIR / "inputs" / "per_neuron_bin.csv"
DIV_ORDER = ["forebrain", "brainstem"]
FAM_ORDER = ["cortex", "thalamus", "hippocampus", "brainstem", "cerebellum"]
UNIT_LABEL = {"forebrain": "Forebrain", "brainstem": "Brainstem", "cortex": "Cortex",
              "thalamus": "Thalamus", "hippocampus": "Hippocampus",
              "cerebellum": "Cerebellum"}


SCHED_COL = "14–17 s schedule (95% CI)"


def _mn(s):
    """ASCII hyphen -> U+2212. The footnote already uses a true minus; a table that
    mixes the two in the same column reads as a typo."""
    return s.replace("-", "\u2212")


def fmt_p(p):
    if pd.isna(p): return "—"
    if p < 1e-300: return "< 1e-300"
    return f"{p:.3g}" if p >= 1e-4 else f"{p:.1e}"


def stars(q):
    if pd.isna(q): return ""
    return "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else "n.s."


_sys.path.insert(0, str(_P(__file__).resolve().parent))
from _hairline import hairline
import sys as _sp, pathlib as _pp
_sp.path.insert(0, str(_pp.Path(__file__).resolve().parent))
from _page import portrait_1in



def build(df, scope, order):
    rows = []
    for term, term_lab in TERMS:
        for st in STATE_ORDER:
            for unit in order:
                r = df[(df.scope == scope) & (df.term == term) &
                       (df.state == st) & (df.unit == unit)]
                if not len(r):
                    rows.append({"State": STATE_LABEL[st],
                                 "Unit": UNIT_LABEL.get(unit, unit),
                                 "Δ Hz / session": "not fitted", "95% CI": "",
                                 "P": "", "P (FDR)": "", "": "", "Neurons": "",
                                 "Sessions": "", "n animals (train)": "",
                                 "Random effects": ""})
                    continue
                r = r.iloc[0]
                rows.append({
                    "State": STATE_LABEL[st],
                    "Unit": UNIT_LABEL.get(unit, unit),
                    "Δ Hz / session": _mn(f"{r.estimate:+.3f}"),
                    "95% CI": _mn(f"{r.estimate - 1.96*r.se:+.2f} to "
                                  f"{r.estimate + 1.96*r.se:+.2f}"),
                    "P": fmt_p(r.p), "P (FDR)": fmt_p(r.q_fdr), "": stars(r.q_fdr),
                    "Neurons": f"{int(r.n_neurons):,}",
                    "Sessions": f"{int(r.n_sessions)}",
                    "n animals (train)": f"{int(r.n_animals_fast)}",
                    "Random effects": r.re_struct})
    return pd.DataFrame(rows)


def build_train(sched=None):
    """Panel C - the 2 s train, DESCRIPTIVE. One OLS slope per session, no model.

    Three animals, one session each, and they sample different structures (forebrain
    animals 2+3, brainstem animals 1+2, cerebellum animal 1), so a cell holds one or two
    sessions. That is too few to estimate between-animal variance, which is why this is
    a slope per session and carries no p or q.
    """
    import numpy as np
    d = pd.read_csv(TRAIN_IN)
    f = d[d.regime == "fast"]
    # ANONYMISED 2026-11-20. The column used to print the lab's animal names. Publication
    # tables carry no animal names; the map is alphabetical over the train-arm animals so
    # it is stable across re-renders and reproducible from the data alone.
    _ANON = {a: f"Animal {i}" for i, a in
             enumerate(sorted(f.animal.unique(), key=lambda x: x.split("-")[-1]), start=1)}
    rows = []
    for scope, col, order in (("division", "div", DIV_ORDER), ("family", "grp", FAM_ORDER)):
        for st in STATE_ORDER:
            for unit in order:
                sub = f[(f[col] == unit) & (f.state == st)]
                if not len(sub):
                    continue
                for (an, se), g in sorted(sub.groupby(["animal", "session"])):
                    if g.neuron_uid.nunique() < 10:
                        continue
                    pn = g.groupby("pos").y.mean()
                    if len(pn) < 4:
                        continue
                    sl = np.polyfit(pn.index.values, pn.values, 1)[0]
                    _k = (STATE_LABEL[st], UNIT_LABEL.get(unit, unit))
                    rows.append({"State": _k[0],
                                 "Unit": _k[1],
                                 "Animal": _ANON[an],
                                 "Δ Hz / session": _mn(f"{sl:+.2f}"),
                                 # the SAME cell under the 14-17 s schedule, carried over
                                 # from panels A/B. No new statistic: it is the reference
                                 # the train slopes are to be read against, and holding it
                                 # in the reader's head across two panels is what made
                                 # panel C look like it was dodging the comparison.
                                 SCHED_COL: (sched or {}).get(_k, ""),
                                 "Neurons": f"{g.neuron_uid.nunique():,}"})
    return pd.DataFrame(rows).drop_duplicates(subset=["State", "Unit", "Animal"])


def save_docx(a, b, c, path):
    # `n animals (train)` leaves the DOCX: 36 of its 42 cells read "2" and the column
    # costs 17 characters of a 6.5in page. It is NOT constant, though -- the six
    # cerebellum cells have ONE animal in the train arm, and one of those is the only
    # significant interaction in the table. That caveat moves into the footnote rather
    # than disappearing with the column. The CSV keeps the per-row value.
    _TRAIN = "n animals (train)"
    _one = sorted({u for f in (a, b) if _TRAIN in f.columns
                   for u, v in zip(f["Unit"], f[_TRAIN]) if str(v).strip() == "1"})
    a = a.drop(columns=[_TRAIN], errors="ignore")
    b = b.drop(columns=[_TRAIN], errors="ignore")
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(0.5)
    h = doc.add_paragraph()
    run = h.add_run("Table S1. ")
    run.bold = True; run.font.size = Pt(10)
    h.add_run("Adaptation of the evoked response across a session (linear mixed "
              "models for the 14–17 s ISI schedule, Benjamini–Hochberg FDR-corrected; "
              "per-session slopes for the 2 s ISI train)."
              ).font.size = Pt(10)
    # FOOTNOTE TEXT, emitted AFTER the panels -- Science style puts the note under the
    # table, not between the title and the first panel.
    _FOOT = (
        # The random-effects structure is a CONVERGENCE LADDER, not one formula: each
        # cell keeps the most complex rung that was not singular, and the rung used is
        # marked per row by the daggers in _RE_NOTE below. This sentence used to name
        # (position | animal/session) + (1 | neuron_uid) as if it were the model, which
        # contradicted its own daggers -- and the same wrong claim was copied into the
        # fig. S2a legend, where it named the intercept-only rung that no division cell
        # ever used. State the fixed effects and point at the daggers instead.
        # TIGHTENED 2026-11-30. A table footnote says how to READ the table: model,
        # units, symbols, exclusions, correction. The justification for each design
        # choice belongs in Methods, and that prose was most of the length here.
        "Linear mixed models of the evoked increment (0–150 ms after the click minus "
        "the preceding 1 s), fitted per vigilance state and anatomical unit over "
        "increasing-rate responders. Coefficients are the change in Hz from the first "
        "to the last click of a session. Panels A and B, 14–17 s ISI schedule; each "
        "model retains the most complex random-effects structure that converged, "
        "marked per row. Panel C, 2 s ISI train: ordinary least-squares slope per "
        "session, no P or q; last column repeats the modelled 14–17 s slope. Train "
        "animals sample different structures (forebrain, animals 2 and 3; brainstem, "
        "animals 1 and 2; cerebellum, animal 1), so a cell holds one or two sessions; "
        "cells with fewer than 10 neurons are omitted. Schedule × position interaction "
        "not separable from between-animal variation (waking forebrain −1.55 Hz per "
        "session, 95% CI −4.05 to +0.96, P (FDR) = 0.47). P (FDR), Benjamini–Hochberg "
        "within each state block of a panel. "
        # the table carries a stars column and defined nothing (pre-existing)
        "*, P (FDR) < 0.05; **, P (FDR) < 0.01; ***, P (FDR) < 0.001. "
        + globals().get("_RE_NOTE", ""))
    for title, panel in (("A. Divisions, 14\u201317 s ISI schedule", a),
                         ("B. Families, 14\u201317 s ISI schedule", b),
                         ("C. 2 s ISI train \u2014 per-session slopes (descriptive)", c)):
        hp = doc.add_paragraph(); r = hp.add_run(title)
        r.bold = True; r.italic = True; r.font.size = Pt(9)
        t = doc.add_table(rows=1, cols=len(panel.columns))
        for i, c in enumerate(panel.columns):
            cell = t.rows[0].cells[i]; cell.text = ""
            rr = cell.paragraphs[0].add_run(c); rr.bold = True; rr.font.size = Pt(8)
        for _, row in panel.iterrows():
            cells = t.add_row().cells
            for i, c in enumerate(panel.columns):
                cells[i].text = ""
                rr = cells[i].paragraphs[0].add_run(str(row[c])); rr.font.size = Pt(8)
                cells[i].paragraphs[0].alignment = (
                    WD_ALIGN_PARAGRAPH.LEFT if c in ("Term", "State", "Unit",
                                                     "Random effects")
                    else WD_ALIGN_PARAGRAPH.RIGHT)
        hairline(t)
    fp = doc.add_paragraph()
    fr = fp.add_run(_FOOT)
    fr.italic = True; fr.font.size = Pt(7.5)
    fp.paragraph_format.space_before = Pt(8)
    portrait_1in(doc)   # journal: 1in margins, portrait
    doc.save(path)


def main():
    print(_cfg.describe())
    if not IN_CSV.exists():
        raise SystemExit(f"missing {IN_CSV}\n  Run: Rscript code/analysis/18_adaptation_lmm.R")
    df = pd.read_csv(IN_CSV)
    a = build(df, "division", DIV_ORDER)
    b = build(df, "family", FAM_ORDER)
    # (State, Unit) -> "estimate (95% CI)" from the schedule arm. "Brainstem" appears in
    # both scopes with identical values, so a flat dict is unambiguous.
    _sched = {}
    for _p in (a, b):
        for _, _r in _p.iterrows():
            if _r["Δ Hz / session"] in ("", "not fitted"):
                continue
            _sched[(_r["State"], _r["Unit"])] = f'{_r["Δ Hz / session"]} ({_r["95% CI"]})'
    c = build_train(_sched)
    tidy = pd.concat([a.assign(Panel="A"), b.assign(Panel="B"), c.assign(Panel="C")],
                     ignore_index=True)
    tidy.to_csv(CSV_OUT, index=False)
    # The CSV keeps the per-row structure. The DOCX cannot afford the column: at the
    # journal's 1in margins a portrait page is 6.5in wide, and this column alone is 37
    # characters of it. All four structures are named in the note instead -- there is no
    # dominant one to quote (20/16/4/2), so every row carries a marker.
    from _re_note import collapse_re, humanise
    # humanise(): the key prints the fitted formula verbatim, so without it the page
    # carries `pos_c` and `neuron_uid` -- repository column names, not paper terms.
    globals()["_RE_NOTE"] = humanise(
        collapse_re([a, b], ["State", "State"], dominant=False))
    save_docx(a, b, c, DOCX_OUT)
    print(f"\nwrote {CSV_OUT}\nwrote {DOCX_OUT}")
    print("\nPanel A (divisions, 14–17 s schedule):\n")
    print(a[["State", "Unit", "Δ Hz / session", "95% CI", "P (FDR)", "",
             "Neurons", "Sessions"]].to_string(index=False))
    print("\nPanel C (2 s train, per-session slopes):\n")
    print(c.to_string(index=False))


if __name__ == "__main__":
    main()
