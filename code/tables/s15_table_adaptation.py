#!/usr/bin/env python
"""Table S15 - adaptation of the evoked response across a session, by regime.

The inferential companion to fig S2. The figure shows trajectories and bootstrap bands;
this is the model behind them, fitted the way the rest of the paper fits things.

MODEL (code/analysis/18_adaptation_lmm.R)
    y ~ pos_c * regime + (1 | animal/session) + (1 | neuron_uid)
fitted separately per vigilance state and per anatomical unit. `pos_c` runs -0.5 to +0.5
across each session's own clicks, so a coefficient is the change in the evoked increment
in Hz from the first to the last click of that state.

PANEL A  the two divisions - forebrain (cortex+hippocampus+thalamus) and brainstem.
PANEL B  the same resolved to the five families.

TWO TERMS CARRY THE ARGUMENT, and they answer different questions:
    pos_c              the slope under the SUBMITTED 13-17 s schedule, which is the
                       reference level. This is the paper's own design.
    pos_c:regimefast   the EXTRA slope on the 2.09 s train -- the positive control. A
                       measurement that cannot detect adaptation where it exists says
                       nothing when it fails to find it.

THE TRAIN ARM IS TWO ANIMALS per cell (forebrain Waxey+Dua, brainstem Batman+Dua), which
is why `n animals (train)` is a column and not a footnote. Every interaction term in this
table rests on two animals however small its q is. Where the animal variance was not
identifiable the fit drops a rung and `random effects` says so.

q is Benjamini-Hochberg within each (panel, term, state) family -- i.e. across the units a
reader compares side by side in one row block.

Reads:  data/r_stats/<artifact>/adaptation/adaptation_contrasts.csv
Writes: tables/<artifact>/table_s15_adaptation.csv
        tables/<artifact>/table_s15_adaptation.docx

Run: DISCO_ARTIFACT=masked DISCO_COHORT=standard python code/tables/s15_table_adaptation.py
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
CSV_OUT  = TABLES_DIR / "table_s15_adaptation.csv"
DOCX_OUT = TABLES_DIR / "table_s15_adaptation.docx"

STATE_ORDER = ["W", "N", "R"]
STATE_LABEL = {"W": "Wake", "N": "NREM", "R": "REM"}
TERMS = [("pos_c", "Submitted schedule (13–17 s)"),
         ("pos_c:regimefast", "Extra slope on the 2.09 s train")]
DIV_ORDER = ["forebrain", "brainstem"]
FAM_ORDER = ["cortex", "thalamus", "hippocampus", "brainstem", "cerebellum"]
UNIT_LABEL = {"forebrain": "Forebrain", "brainstem": "Brainstem", "cortex": "Cortex",
              "thalamus": "Thalamus", "hippocampus": "Hippocampus",
              "cerebellum": "Cerebellum"}


def fmt_p(p):
    if pd.isna(p): return "—"
    if p < 1e-300: return "< 1e-300"
    return f"{p:.3g}" if p >= 1e-4 else f"{p:.1e}"


def stars(q):
    if pd.isna(q): return ""
    return "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else "n.s."


def build(df, scope, order):
    rows = []
    for term, term_lab in TERMS:
        for st in STATE_ORDER:
            for unit in order:
                r = df[(df.scope == scope) & (df.term == term) &
                       (df.state == st) & (df.unit == unit)]
                if not len(r):
                    rows.append({"Term": term_lab, "State": STATE_LABEL[st],
                                 "Unit": UNIT_LABEL.get(unit, unit),
                                 "Δ Hz / session": "not fitted", "SE": "", "t": "",
                                 "P": "", "q (BH)": "", "": "", "Neurons": "",
                                 "Sessions": "", "n animals (train)": "",
                                 "Random effects": ""})
                    continue
                r = r.iloc[0]
                rows.append({
                    "Term": term_lab, "State": STATE_LABEL[st],
                    "Unit": UNIT_LABEL.get(unit, unit),
                    "Δ Hz / session": f"{r.estimate:+.3f}",
                    "SE": f"{r.se:.3f}", "t": f"{r.stat:+.2f}",
                    "P": fmt_p(r.p), "q (BH)": fmt_p(r.q_fdr), "": stars(r.q_fdr),
                    "Neurons": f"{int(r.n_neurons):,}",
                    "Sessions": f"{int(r.n_sessions)}",
                    "n animals (train)": f"{int(r.n_animals_fast)}",
                    "Random effects": r.re_struct})
    return pd.DataFrame(rows)


def save_docx(a, b, path):
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(0.5)
    h = doc.add_paragraph()
    run = h.add_run("Table S15 | Adaptation of the evoked response across a session")
    run.bold = True; run.font.size = Pt(11)
    p = doc.add_paragraph()
    p.add_run(
        "Linear mixed models, y ~ position × regime + (1 | animal/session) + "
        "(1 | neuron_uid), fitted separately per vigilance state and anatomical unit over "
        "increasing-rate responders. Position runs from the first to the last click of "
        "that state, so a coefficient is the change in the evoked increment (0–150 ms "
        "minus the preceding 1 s) in Hz across a whole session. The reference regime is "
        "the submitted 13–17 s interleaved schedule; the interaction is the additional "
        "slope under a fixed 2.09 s click train delivered to separate animals. "
        "q, Benjamini–Hochberg within each term × state block. "
        "The train arm comprises two animals in every cell — forebrain Waxey and Dua, "
        "brainstem Batman and Dua — so every interaction term rests on two animals "
        "irrespective of its q. Where the among-animal variance was not identifiable the "
        "model drops to a simpler random-effects structure, given in the last column."
    ).font.size = Pt(8)
    for title, panel in (("A · Divisions", a), ("B · Families", b)):
        hp = doc.add_paragraph(); r = hp.add_run(title); r.bold = True; r.font.size = Pt(9.5)
        t = doc.add_table(rows=1, cols=len(panel.columns)); t.style = "Table Grid"
        for i, c in enumerate(panel.columns):
            cell = t.rows[0].cells[i]; cell.text = ""
            rr = cell.paragraphs[0].add_run(c); rr.bold = True; rr.font.size = Pt(7)
        for _, row in panel.iterrows():
            cells = t.add_row().cells
            for i, c in enumerate(panel.columns):
                cells[i].text = ""
                rr = cells[i].paragraphs[0].add_run(str(row[c])); rr.font.size = Pt(7)
                cells[i].paragraphs[0].alignment = (
                    WD_ALIGN_PARAGRAPH.LEFT if c in ("Term", "State", "Unit",
                                                     "Random effects")
                    else WD_ALIGN_PARAGRAPH.RIGHT)
    doc.save(path)


def main():
    print(_cfg.describe())
    if not IN_CSV.exists():
        raise SystemExit(f"missing {IN_CSV}\n  Run: Rscript code/analysis/18_adaptation_lmm.R")
    df = pd.read_csv(IN_CSV)
    a = build(df, "division", DIV_ORDER)
    b = build(df, "family", FAM_ORDER)
    tidy = pd.concat([a.assign(Panel="A"), b.assign(Panel="B")], ignore_index=True)
    tidy.to_csv(CSV_OUT, index=False)
    save_docx(a, b, DOCX_OUT)
    print(f"\nwrote {CSV_OUT}\nwrote {DOCX_OUT}")
    print("\nPanel A (divisions):\n")
    print(a[["Term", "State", "Unit", "Δ Hz / session", "SE", "q (BH)", "",
             "Neurons", "n animals (train)"]].to_string(index=False))


if __name__ == "__main__":
    main()
