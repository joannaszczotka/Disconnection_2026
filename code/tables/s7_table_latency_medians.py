"""s7_table_latency_medians.py — reads 6_latency_lmm.R output, writes Table S7 DOCX."""
from pathlib import Path
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
import sys as _sp, pathlib as _pp
_sp.path.insert(0, str(_pp.Path(__file__).resolve().parent))
from _page import portrait_1in

CSV_PATH  = _cfg.R_STATS / "latency_cortex" / "latency_contrasts.csv"
DOCX_PATH = _cfg.TAB_DIR / "table_s7_latency.docx"
DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
MIN_N = 5

THIN = {"val":"single","sz":"4","color":"000000"}; NONE = {"val":"nil"}

def set_cell_border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr(); b = OxmlElement("w:tcBorders")
    for edge, val in kw.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), val.get("val","single")); el.set(qn("w:sz"), val.get("sz","4"))
        el.set(qn("w:space"),"0"); el.set(qn("w:color"), val.get("color","000000")); b.append(el)
    tcPr.append(b)

stars = lambda p: "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "n.s."
fmt_p = lambda p: "<0.001" if p<.001 else f"{p:.3f}"

df = pd.read_csv(CSV_PATH)
# ── Sign-consistency check: Δ (medians) vs β (model) ────────────────────────────
# RELAXED 2026-11-02 after it fired under DISCO_ARTIFACT=masked. Kept, not deleted.
#
# WHAT IT COMPARES. Δ and β are different functionals of different populations:
# Δ = difference of POOLED, UNIT-level raw medians (marginal, unadjusted, and
# quantised to the PSTH grid, so its smallest non-zero value is one bin = 5 ms);
# β = LMM coefficient, i.e. the difference in the MEAN of log(per-CELL median),
# adjusted for subject / region / probe-session, and fit on the per-cell table.
# They are only expected to share a sign when the effect is large enough to swamp
# the difference between a median and a mean-of-logs. They are NOT expected to
# agree in sign for a contrast whose CI spans 1.
#
# WHY IT FIRED UNDER masked (Onset / Click / R−W: Δ = +5.0 ms, exp(β) = 0.966,
# CI 0.79–1.18, p_fdr = 0.68). Diagnosed, not assumed:
#   1. The masked numbers are a GENUINE data change, not a bug. Masking the
#      solenoid-offset transient de-classifies units whose "excitatory response"
#      WAS that transient: click loses 97/832 REM responders (11.7%) against
#      147/2992 N (4.9%) and 189/3345 W (5.6%), and the dropped REM units have a
#      median onset of 207.5 ms with 79% inside 195–230 ms. The pooled REM median
#      onset therefore falls 62.5 → 47.5 ms while W (42.5) and N (37.5) do not
#      move at all. Both estimates move toward zero (Δ +20 → +5, β +0.102 →
#      −0.034); β crosses zero, Δ cannot, because one bin is 5 ms.
#   2. Neither sign is determinate at that row. Subject-cluster bootstrap CI of
#      Δ is [−5, +15] ms (P(Δ≤0) = 0.25); the CI of exp(β) spans 1; and removing
#      any ONE of 4 REM cells — 3 of them at the first bin (cell_med = 2.5 ms,
#      5–7 neurons each: the early intrinsic-activity mode noted in the legend)
#      — flips β positive. Dropping the first-bin cells gives β = +0.11, i.e.
#      Δ's sign. exp(β) = 0.966 on a 45 ms median is −1.5 ms: a THIRD of a bin.
#   3. The old thresholds were below the resolution of the data: 1 ms is a fifth
#      of a bin, and 2% of a 45 ms median is 0.9 ms, so the guards could never
#      exclude a one-bin tie — exactly the case they existed to exclude.
#
# RELAXATION. Fail only where the table publishes a sign as a CLAIM: the row is
# starred (p_fdr < 0.05) AND the model's own claim is bigger than one bin, so the
# two sides are actually resolvable against each other. Every other disagreement
# is PRINTED, never suppressed. Both gates exclude the offending row on their own
# (p = 0.68; exp(β) = 0.966 on 42.5 ms = −1.5 ms), and neither excludes any row
# the table stars: the check stays live on all 10 starred rows of the masked build
# and all 11 of raw (verified: min |implied| over starred rows = 7.7 ms).
# The twin check in code/analysis/6_latency_lmm.R is print-only (cat, not stop) and
# still carries the old thresholds, so its "SIGN CHECK: FAIL" line is advisory; this
# assertion is the one that gates the table. That script does not currently run at
# all (see the cohort-filter lines 12-16, which parse but cannot evaluate), so it was
# left untouched rather than half-fixed here.
BIN_MS = 5.0                                  # latency grid = PSTH bin width
implied_ms = df.med_second * (df.exp_beta - 1.0)   # β put on Δ's millisecond scale
disagree   = ((df.delta_ms.abs() > 1) & (df.beta.abs() > 0.02)
              & (np.sign(df.delta_ms) != np.sign(df.beta)))
claimed    = (df.p_fdr < 0.05) & (implied_ms.abs() > BIN_MS)
bad  = df[disagree & claimed]
warn = df[disagree & ~claimed]
print("Sign check:", "PASS" if bad.empty else "FAIL")
for i, r in warn.iterrows():
    why = ("the row is reported n.s." if r.p_fdr >= 0.05 else
           f"the fitted effect is under one {BIN_MS:.0f} ms bin")
    print(f"  note: {r.Measure}/{r.Stimulus}/{r.Contrast}: Δ={r.delta_ms:+.1f} ms vs "
          f"exp(β)={r.exp_beta:.3f} ({implied_ms[i]:+.1f} ms), p_fdr={r.p_fdr:.3f} — signs "
          f"differ, but {why}, so neither sign is a published claim. Reported, not "
          f"asserted on; see the note above.")
assert bad.empty, bad.to_string()

disp = pd.DataFrame({
    "Measure": df.Measure, "Stimulus": df.Stimulus,
    "Contrast": df.Contrast.str.replace("-", "\u2212", regex=False),
    "n (mice / units)": df.apply(lambda r: f"{int(r.n_mice)} / {int(r.n_units):,}", axis=1),
    "Median (ms)": df.apply(lambda r: f"{r.med_first:.0f} vs {r.med_second:.0f}", axis=1),
    "\u0394 (ms)": df.delta_ms.map(lambda x: f"{x:+.0f}"),
    "exp(\u03b2)": df.exp_beta.map(lambda x: f"{x:.2f}"),
    # THREE decimals, not two, although exp(beta) stays at two. The Peak/Puff R - W
    # interval is 1.005-1.232: it excludes 1, but printed at 2 dp its lower bound reads
    # "1.00" beside a significant P, which is the same apparent contradiction the
    # unadjusted-CI fix was made to remove (see 6_latency_lmm.R). The CI column is the
    # one a reader checks against the null, so it is the one that needs the precision.
    "95% CI": df.apply(lambda r: f"{r.ci_lo:.3f}\u2013{r.ci_hi:.3f}", axis=1),
    "P (FDR)": df.p_fdr.map(fmt_p), "Sig.": df.p_fdr.map(stars),
})

# Only added when such a row is actually present, so a build without one (e.g. the
# published raw build) produces a byte-identical footnote to before this change.
# The note must cover BOTH ways a row reaches `warn` -- not significant, OR an implied
# effect smaller than one bin. Saying only "not significant" happens to read correctly
# on the current data, where the single warn row has p = 0.68, but would be wrong the
# moment a significant sub-bin row appeared.
NOTE_NS_SIGN = ("" if warn.empty else
    " Where a contrast is not significant, or the fitted effect is smaller than the "
    "5 ms bin, Δ and exp(β) may differ in sign; they are different estimators "
    "(pooled unit-level median vs adjusted mean of log per-cell median) and neither "
    "resolves a difference below the bin width, so neither sign is a claim.")

doc = Document()
sty = doc.styles["Normal"]; sty.font.name = "Arial"; sty.font.size = Pt(8)
sec = doc.sections[0]; sec.page_width, sec.page_height = Inches(11), Inches(8.5)
sec.left_margin = sec.right_margin = Inches(0.7); sec.top_margin = sec.bottom_margin = Inches(0.6)

tp = doc.add_paragraph(); r = tp.add_run("Table S7. "); r.bold=True; r.font.size=Pt(10)
tp.add_run("Cortical sensory response latency across vigilance states (median "
           "latency, linear mixed model; Benjamini\u2013Hochberg FDR-corrected "
           "within measure and stimulus).").font.size = Pt(10)
tp.paragraph_format.space_after = Pt(6)

cols = list(disp.columns); t = doc.add_table(rows=len(disp)+1, cols=len(cols))
t.alignment = WD_TABLE_ALIGNMENT.CENTER
for j,c in enumerate(cols):
    cell = t.rows[0].cells[j]; cell.text = c
    for p in cell.paragraphs:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in p.runs: run.bold=True; run.font.size=Pt(8)

LEFT = {"Measure","Stimulus","Contrast","Median (ms)","95% CI"}
prev_m = prev_s = None
for i,(_,rd) in enumerate(disp.iterrows()):
    for j,c in enumerate(cols):
        cell = t.rows[i+1].cells[j]; v = str(rd[c])
        if c=="Measure":
            if v==prev_m: v=""
            else: prev_m = str(rd[c])
        if c=="Stimulus":
            if str(rd["Measure"])==prev_m and v==prev_s: v=""
            prev_s = str(rd["Stimulus"])
        cell.text = v
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c in LEFT else WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs: run.font.size=Pt(8)

n = len(disp)+1
for i,row in enumerate(t.rows):
    for cell in row.cells:
        set_cell_border(cell, left=NONE, right=NONE,
                        top=THIN if i<=1 else NONE,
                        bottom=THIN if (i==0 or i==n-1) else NONE)
prev=None
for i,(_,rd) in enumerate(disp.iterrows()):
    if prev is not None and rd["Measure"]!=prev:
        for cell in t.rows[i+1].cells: set_cell_border(cell, top=THIN)
    prev = rd["Measure"]

fn = doc.add_paragraph(); fn.paragraph_format.space_before = Pt(6)
fr = fn.add_run(
    "Excitatory responders in cortical regions (VISp, VISpm, VISa, VISam, RSP, SSp, "
    "MOp, MOs, ACA). Onset, first post-stimulus bin significantly above baseline; "
    "peak, bin of maximum post-stimulus rate. The model is fit on per-cell median "
    "latency: for each region \u00d7 subject \u00d7 probe-session \u00d7 state cell "
    "with \u2265 5 responders the median was taken, and those medians modelled as "
    "log(median) ~ state + (1|subject) + (1|region) + (1|probe-session) "
    "(lme4/lmerTest), dropping terms on singular fits. Contrasts (emmeans) are test "
    "state minus reference, so exp(\u03b2) > 1 is a longer latency in the first state. "
    "exp(\u03b2), multiplicative fold-change in median latency; 95% CI, Wald, "
    "unadjusted, while P values are FDR-corrected. "
    # WHY THE MEDIANS DO NOT SUBTRACT (2026-11-30). Every median is a 5 ms bin
    # CENTRE -- all 36 values in latency_contrasts.csv end in .5 -- and the column
    # rounds them for display while \u0394 is computed before rounding. Rounding
    # 37.5 up and 42.5 down opens a 1 ms gap, so in 8 of 18 rows the displayed pair
    # does not subtract to the displayed \u0394. The numbers are right; a reader
    # checking the arithmetic is not wrong to stop, so the note says why.
    "\u0394 (ms), difference in pooled raw median latency, descriptive only; "
    "medians are 5 ms bin centres rounded for display, so \u0394 may differ by "
    "1 ms from the difference of the rounded pair. "
    "Neither estimator resolves a difference below the 5 ms bin. "
    "P (FDR), Benjamini\u2013Hochberg across the three contrasts within each measure "
    "\u00d7 stimulus. n (mice / units), animals and responder units in the fit. "
    "W, Wake; N, NREM; R, REM. "
    "*, P (FDR) < 0.05; **, P (FDR) < 0.01; ***, P (FDR) < 0.001; n.s., not significant."
)
fr.font.size = Pt(7.5); fr.italic = True
portrait_1in(doc)   # journal: 1in margins, portrait
doc.save(DOCX_PATH); print("wrote", DOCX_PATH)

# CSV sibling. S7 and S9 were the only two tables shipping DOCX-only, which falsified
# both commit 868a12b's premise ("the CSV sibling every other table producer already
# emits") and README.md lines 24 and 162. CSV_PATH above is the r_stats INPUT, not an
# output -- the name collision is why this was missed. No panel column: S7 is one flat
# table, matching S5/S6/S12, where only the multi-panel tables (S8, S10, S13) carry one.
# `disp` is the rendered frame, so the CSV says exactly what the DOCX says, dashes and
# all; the DOCX is untouched by this.
OUT_CSV = DOCX_PATH.with_suffix(".csv")
disp.to_csv(OUT_CSV, index=False)
print("wrote", OUT_CSV, f"({len(disp)} rows)")