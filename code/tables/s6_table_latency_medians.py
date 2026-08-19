"""s6_table_latency_medians.py — reads 6_latency_lmm.R output, writes Table S6 DOCX."""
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
CSV_PATH  = _cfg.R_STATS / "latency_cortex" / "latency_contrasts.csv"
DOCX_PATH = _cfg.TAB_DIR / "table_s6_latency.docx"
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
bad = df[(df.delta_ms.abs()>1)&(df.beta.abs()>0.02)&(np.sign(df.delta_ms)!=np.sign(df.beta))]
print("Sign check:", "PASS" if bad.empty else "FAIL")
assert bad.empty, bad.to_string()

disp = pd.DataFrame({
    "Measure": df.Measure, "Stimulus": df.Stimulus,
    "Contrast": df.Contrast.str.replace("-", "\u2212", regex=False),
    "n (mice / units)": df.apply(lambda r: f"{int(r.n_mice)} / {int(r.n_units):,}", axis=1),
    "Median (ms)": df.apply(lambda r: f"{r.med_first:.0f} vs {r.med_second:.0f}", axis=1),
    "\u0394 (ms)": df.delta_ms.map(lambda x: f"{x:+.0f}"),
    "exp(\u03b2)": df.exp_beta.map(lambda x: f"{x:.2f}"),
    "95% CI": df.apply(lambda r: f"{r.ci_lo:.2f}\u2013{r.ci_hi:.2f}", axis=1),
    "P (FDR)": df.p_fdr.map(fmt_p), "Sig.": df.p_fdr.map(stars),
})

doc = Document()
sty = doc.styles["Normal"]; sty.font.name = "Arial"; sty.font.size = Pt(8)
sec = doc.sections[0]; sec.page_width, sec.page_height = Inches(11), Inches(8.5)
sec.left_margin = sec.right_margin = Inches(0.7); sec.top_margin = sec.bottom_margin = Inches(0.6)

tp = doc.add_paragraph(); r = tp.add_run("Table S6. "); r.bold=True; r.font.size=Pt(10)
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
    "Restricted to excitatory responders in cortical regions (VISp, VISpm, VISa, "
    "VISam, RSP, SSp, MOp, MOs, ACA). Onset: first post-stimulus bin significantly "
    "above baseline; peak: bin of maximum post-stimulus firing rate. To avoid "
    "distortion from the early intrinsic-activity mode that contaminates raw REM "
    "latencies, the model is fit on per-cell median latency: for each region \u00d7 "
    "subject \u00d7 probe-session \u00d7 state cell with \u2265" + str(MIN_N) +
    " responders the median latency was computed (the quantity in Fig. S15), and "
    "these medians were modeled in R (lme4/lmerTest) as log(median) ~ state + "
    "(1|subject) + (1|region) + (1|probe-session). The richest converging random-"
    "effects structure was retained per measure \u00d7 stimulus, dropping terms "
    "(probe-session, then region) on singular fits; the structure used is recorded "
    "per row. Contrasts (emmeans) are test-state-minus-reference, so exp(\u03b2) > 1 "
    "indicates longer latency in the first state. exp(\u03b2), multiplicative fold-"
    "change in median latency; 95% CI, Wald interval. \u0394 (ms), difference in "
    "pooled raw median latency (descriptive only \u2014 marginal, not adjusted for "
    "region/session). P (FDR), Benjamini\u2013Hochberg across the three contrasts "
    "within each measure \u00d7 stimulus. n (mice / units), animals and responder "
    "units contributing to the fit. W, Wake; N, NREM; R, REM. *, P < 0.05; **, "
    "P < 0.01; ***, P < 0.001; n.s., not significant.")
fr.font.size = Pt(7.5); fr.italic = True
doc.save(DOCX_PATH); print("wrote", DOCX_PATH)