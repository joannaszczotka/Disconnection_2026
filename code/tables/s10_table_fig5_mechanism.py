"""
Render Table S10 (Fig. 5 mechanism models) as a Science-style DOCX from the results CSV
written by code/analysis/12_fig5_mechanism_lmm.R.

Two panels, matching the two model families:

    A. Linear mixed models — ensemble persistence (tau) and cortical reach, against
       OFF onset (NREM) and the crowded fraction (REM). Slopes are per 1 SD of the
       predictor, z-scored WITHIN subject.
    B. Binomial GLMMs — arousal against pre-stimulus SWA (NREM) and pre-stimulus
       cortical rate (REM), reported as odds ratios per 1 SD.

Mean cosine over a fixed window is deliberately absent: the claim is about how long the
evoked pattern persists, which tau expresses and a window mean cannot.

Reads:  tables/table_s10_fig5_mechanism.csv
Writes: tables/table_s10_fig5_mechanism.docx
"""

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code"))
import config as _cfg                                    # variant-aware paths

TAB_DIR = _cfg.TAB_DIR
IN_CSV = TAB_DIR / "table_s10_fig5_mechanism.csv"
OUT_DOCX = TAB_DIR / "table_s10_fig5_mechanism.docx"
if len(sys.argv) >= 2: IN_CSV = Path(sys.argv[1])
if len(sys.argv) >= 3: OUT_DOCX = Path(sys.argv[2])

OUTCOME = {"tau": "Ensemble persistence, tau (ms)", "reach": "Cortical reach (fraction)",
           "arousal": "Arousal (yes/no)"}
PRED = {"OFF onset": "OFF onset (NREM)", "crowding": "Crowded fraction (REM)",
        "pre-stim SWA": "Pre-stimulus SWA (NREM)",
        "pre-stim rate": "Pre-stimulus cortical rate (REM)"}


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
            "Outcome": OUTCOME.get(out, out),
            "Predictor": PRED.get(pred, pred),
            ("OR (95% CI)" if binom else "Slope (95% CI)"): eff,
            "z" if binom else "t": f"{r['stat']:.2f}",
            "P": fmt_p(r["p"]),
            "P (BH-FDR)": fmt_p(r["p_bh"]),
            "Trials": f"{int(r['n']):,}",
            "Subjects": str(int(r["n_subjects"])),
        })
    d = pd.DataFrame(rows)
    # the two panels use different effect columns (slope/t vs OR/z); building one frame
    # leaves the other panel's columns all-NaN, so drop empties per panel
    def _clean(sub):
        sub = sub.drop(columns="panel")
        keep = [c for c in sub.columns if sub[c].notna().any() and (sub[c].astype(str) != "nan").any()]
        order = [c for c in ["Outcome", "Predictor", "Slope (95% CI)", "OR (95% CI)",
                             "t", "z", "P", "P (BH-FDR)", "Trials", "Subjects"] if c in keep]
        return sub[order]
    return _clean(d[d.panel == "A"]), _clean(d[d.panel == "B"])


def save_docx(panel_A, panel_B, out_path, notes):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    doc = Document()
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(9)

    def rule(cell, edge, sz=6):
        tcPr = cell._tc.get_or_add_tcPr()
        borders = tcPr.find(qn("w:tcBorders"))
        if borders is None:
            borders = OxmlElement("w:tcBorders"); tcPr.append(borders)
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single"); el.set(qn("w:sz"), str(sz))
        el.set(qn("w:color"), "000000"); borders.append(el)

    def panel(header, d):
        p = doc.add_paragraph(); r = p.add_run(header); r.bold = True; r.font.size = Pt(9)
        t = doc.add_table(rows=len(d) + 1, cols=len(d.columns))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, c in enumerate(d.columns):
            cell = t.cell(0, j); cell.text = ""
            run = cell.paragraphs[0].add_run(c)
            run.bold = True; run.font.size = Pt(9)
            if c in ("P", "P (BH-FDR)", "t", "z"): run.italic = True
            rule(cell, "top"); rule(cell, "bottom")
        for i, (_, row) in enumerate(d.iterrows(), start=1):
            for j, c in enumerate(d.columns):
                cell = t.cell(i, j); cell.text = ""
                run = cell.paragraphs[0].add_run(str(row[c])); run.font.size = Pt(9)
                cell.paragraphs[0].alignment = (WD_ALIGN_PARAGRAPH.LEFT if j < 2
                                                else WD_ALIGN_PARAGRAPH.CENTER)
                if i == len(d): rule(cell, "bottom")
        doc.add_paragraph()

    panel("(A)  Linear mixed models", panel_A)
    panel("(B)  Binomial generalised linear mixed models", panel_B)
    for n in notes:
        para = doc.add_paragraph(); run = para.add_run(n)
        run.font.size = Pt(8); run.italic = True
    doc.save(out_path)


def main():
    df = pd.read_csv(IN_CSV)
    A, B = build(df)
    re_used = sorted(set(df.random_effects))
    notes = [
        "Predictors z-scored within subject, so each slope is a within-animal effect per "
        "1 SD and cannot be carried by between-animal differences.",
        "Random effects: " + "; ".join(re_used) + ". Terms were dropped from the full "
        "subject/session/probe/region structure only where the fit was singular.",
        "P values are two-sided; BH-FDR applied across the six models in this table.",
        "Unit of analysis is the trial. Animal-level paired tests agree in direction for "
        "every model and are reported in the main text.",
    ]
    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    save_docx(A, B, OUT_DOCX, notes)
    print(A.to_string(index=False)); print(); print(B.to_string(index=False))
    print(f"\nwrote {OUT_DOCX}")


if __name__ == "__main__":
    main()
