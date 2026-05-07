"""
Table S4: Cortical excitatory peak latency LMM contrasts (DOCX + CSV).

Reads:
    data/r_stats/latency_cortex/lmm_emmeans.csv
    data/r_stats/latency_cortex/lmm_contrasts.csv

Writes:
    tables/table_s4_cortex_latency.csv
    tables/table_s4_cortex_latency.docx
"""

from pathlib import Path

import numpy as np
import pandas as pd

from docx import Document
from docx.shared import Pt, Inches
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
EMM_PATH = REPO_ROOT / "data" / "r_stats" / "latency_cortex" / "lmm_emmeans.csv"
CON_PATH = REPO_ROOT / "data" / "r_stats" / "latency_cortex" / "lmm_contrasts.csv"
TABLE_DIR = REPO_ROOT / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)

THIN = {"val": "single", "sz": "4", "color": "000000"}
NONE = {"val": "nil"}


def set_cell_border(cell, **kw):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge, val in kw.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), val.get("val", "single"))
        el.set(qn("w:sz"), val.get("sz", "4"))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), val.get("color", "000000"))
        tcBorders.append(el)
    tcPr.append(tcBorders)


def fmt_p(p):
    if pd.isna(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def stars(p):
    if pd.isna(p):
        return "—"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def main():
    emm = pd.read_csv(EMM_PATH)
    con = pd.read_csv(CON_PATH)

    rows = []
    for stim in ["flash", "click", "puff"]:
        emm_s = emm[emm["stimulus"] == stim].set_index("state")
        if emm_s.empty:
            continue
        m_ms = {st: float(emm_s.loc[st, "median_ms"])
                for st in ["W", "N", "R"] if st in emm_s.index}

        con_s = con[con["stimulus"] == stim]

        contrast_lookup = {
            "W - N": ("W", "N"),
            "W - R": ("W", "R"),
            "N - R": ("N", "R"),
        }

        for _, r in con_s.iterrows():
            label_raw = r["contrast"]
            if label_raw not in contrast_lookup:
                continue
            s1, s2 = contrast_lookup[label_raw]
            display_label = f"{s1} − {s2}"
            m1, m2 = m_ms.get(s1, np.nan), m_ms.get(s2, np.nan)

            rows.append({
                "Stimulus": stim.capitalize(),
                "Contrast": display_label,
                "n": int(r["n"]) if not pd.isna(r["n"]) else "—",
                "Median (ms)": (f"{m1:.0f} vs {m2:.0f}"
                                if not (np.isnan(m1) or np.isnan(m2))
                                else "—"),
                "Δ (ms)": (f"{m1 - m2:+.0f}"
                           if not (np.isnan(m1) or np.isnan(m2))
                           else "—"),
                "β (log)": f"{r['estimate']:+.3f}",
                "SE": f"{r['SE']:.3f}",
                "P (Holm)": fmt_p(r["p.value"]),
                "Sig.": stars(r["p.value"]),
            })

    df = pd.DataFrame(rows)

    csv_path = TABLE_DIR / "table_s4_cortex_latency.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")

    # ─ DOCX ─
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(8)

    section = doc.sections[0]
    section.page_width = Inches(11)
    section.page_height = Inches(8.5)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    section.top_margin = Inches(0.6)
    section.bottom_margin = Inches(0.6)

    tp = doc.add_paragraph()
    tr = tp.add_run("Table S4. ")
    tr.bold = True
    tr.font.size = Pt(10)
    tp.add_run(
        "Cortical excitatory peak latency across brain states "
        "(LMM, Holm-corrected within stimulus)."
    ).font.size = Pt(10)
    tp.paragraph_format.space_after = Pt(6)

    ncols = len(df.columns)
    nrows = len(df) + 1
    t = doc.add_table(rows=nrows, cols=ncols)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER

    for j, col in enumerate(df.columns):
        cell = t.rows[0].cells[j]
        cell.text = col
        for p in cell.paragraphs:
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(8)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    LEFT_COLS = {"Stimulus", "Contrast", "Median (ms)"}
    prev_stim = None
    for i, (_, rd) in enumerate(df.iterrows()):
        for j, col in enumerate(df.columns):
            cell = t.rows[i + 1].cells[j]
            val = str(rd[col]) if pd.notna(rd[col]) else ""
            if col == "Stimulus":
                if val == prev_stim:
                    val = ""
                else:
                    prev_stim = val
            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
                p.alignment = (WD_ALIGN_PARAGRAPH.LEFT
                               if col in LEFT_COLS
                               else WD_ALIGN_PARAGRAPH.CENTER)

    for i, row in enumerate(t.rows):
        for cell in row.cells:
            set_cell_border(
                cell,
                left=NONE, right=NONE,
                top=THIN if i <= 1 else NONE,
                bottom=THIN if (i == 0 or i == nrows - 1) else NONE,
            )

    prev_stim_g = None
    for i, (_, rd) in enumerate(df.iterrows()):
        cur = rd["Stimulus"]
        if prev_stim_g is not None and cur != prev_stim_g:
            for cell in t.rows[i + 1].cells:
                set_cell_border(cell, top=THIN)
        prev_stim_g = cur

    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(6)
    fn_run = fn.add_run(
        "Restricted to neurons classified as excitatory responders within "
        "cortical brain divisions (VISp, VISpm, VISam, VISa, VISl, RSP, MOp, "
        "MOs, ACA, SSp, SSs, AUD). Peak latency: time from stimulus onset to "
        "maximum post-stimulus firing rate. LMM: log(peak_ms) ~ state + "
        "(1|subject) + (1|sep) + (1|region), where sep is a unique "
        "probe-session combination; falls back to a simpler random-effects "
        "structure if singular. β: fixed-effect contrast on the "
        "log-millisecond scale (positive = later than the comparison state). "
        "Δ: difference in median peak latency in ms (descriptive). "
        "Holm correction applied across the 3 pairwise contrasts within each "
        "stimulus. n: number of cortical excitatory-responder observations "
        "contributing to the fit. W, Wake; N, NREM; R, REM. "
        "*, P < 0.05; **, P < 0.01; ***, P < 0.001; ns, not significant."
    )
    fn_run.font.size = Pt(7.5)
    fn_run.italic = True

    docx_path = TABLE_DIR / "table_s4_cortex_latency.docx"
    doc.save(docx_path)
    print(f"Saved {docx_path}")


if __name__ == "__main__":
    main()