"""Table S12: spontaneous firing of CCG-typed brainstem neurons by state and E/I type.

Two panels from one fitted model (code/analysis/17_brainstem_ei_lmm.R):

  A) Pooled across brainstem nuclei: the state contrasts within each type, and the
     state x type INTERACTION, which is the test the manuscript's claim rests on.
  B) Per nucleus: the REM interaction only, for every nucleus with at least 8 neurons of
     each type. Nuclei below that are not fitted; the R script lists them.

READ THE INTERVAL, NOT THE STAR. The manuscript claim this table supports is a NULL --
that inhibitory neurons are not preferentially recruited in REM. A non-significant row
is not evidence of absence, so every row carries a 95% CI in log2 units and the CI is
printed in the DOCX next to the estimate. 1 log2 unit = a doubling.

THE FLOOR DECIDES THE SIGN, SO PANEL A REPORTS BOTH FITS. log2 of a floored rate is
log2(0.01) = -6.64, an arbitrary value, and 13% of excitatory neurons fall to the floor
in REM against 0.8% of inhibitory ones. On the floored data the excitatory mean goes
DOWN (-0.46) while the median goes UP (+0.08): the fit is really counting silenced
neurons. The quotable rows are scope = "pooled_measurable" (above 0.05 Hz in every
state, so no floored value enters). The "pooled" rows are kept for transparency and
must not be quoted as rates. Silencing is reported separately by the R script as a
binomial test, which is where those neurons are informative rather than distorting.

WHAT THE MEASURABLE MODEL FOUND. Excitatory neurons INCREASE from wake to REM (+0.36,
CI [0.19, 0.52]), consistent with the brain-wide rise in spontaneous firing; inhibitory
neurons do not move (+0.01, CI [-0.10, 0.12]); and the interaction is NEGATIVE (-0.35,
CI [-0.55, -0.15]), i.e. inhibitory neurons increase LESS than excitatory ones. Per
nucleus, 0 of 6 show a preferential increase. This supports the manuscript's claim more
strongly than a null would: there is not merely no preferential recruitment of
inhibitory neurons, there is relatively less recruitment than of excitatory neurons.

Input:  <r_stats>/brainstem_ei/brainstem_ei_contrasts.csv
Output: tables/<artifact>/table_s12_brainstem_ei.{csv,docx}

Usage:
  DISCO_ARTIFACT=masked DISCO_COHORT=standard python code/tables/s12_table_brainstem_ei.py
"""

import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code"))
import config as _cfg  # noqa: E402

SRC = Path(_cfg.R_STATS) / "brainstem_ei" / "brainstem_ei_contrasts.csv"
TAB_DIR = Path(_cfg.TAB_DIR)
CSV_OUT = TAB_DIR / "table_s12_brainstem_ei.csv"
DOCX_OUT = TAB_DIR / "table_s12_brainstem_ei.docx"

LABEL = {"R vs W | excitatory": "REM vs wake, excitatory",
         "R vs W | inhibitory": "REM vs wake, inhibitory",
         "R vs W: inh vs exc": "REM vs wake, inhibitory vs excitatory (interaction)",
         "N vs W | excitatory": "NREM vs wake, excitatory",
         "N vs W | inhibitory": "NREM vs wake, inhibitory",
         "N vs W: inh vs exc": "NREM vs wake, inhibitory vs excitatory (interaction)",
         "Wake: inh vs exc": "Wake, inhibitory vs excitatory (level)"}

ORDER = ["R vs W | excitatory", "R vs W | inhibitory", "R vs W: inh vs exc",
         "N vs W | excitatory", "N vs W | inhibitory", "N vs W: inh vs exc",
         "Wake: inh vs exc"]


def _fmt_q(q):
    if pd.isna(q):
        return "--"
    return "<0.001" if q < 0.001 else f"{q:.3f}"


import sys as _sh; _sh.path.insert(0, str(Path(__file__).resolve().parent))
from _hairline import hairline
import sys as _sp, pathlib as _pp
_sp.path.insert(0, str(_pp.Path(__file__).resolve().parent))
from _page import portrait_1in



def _ci(r):
    return f"[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]"


def _grid(doc, header, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(header))
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        run = c.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(8)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(8)
            if i:
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    return hairline(t)


def _hdr(par):
    """House style for a panel header: bold + italic 9 pt, matching every other table."""
    for r in par.runs:
        r.bold = True; r.italic = True; r.font.size = Pt(9)
    par.paragraph_format.space_before = Pt(8)
    par.paragraph_format.space_after = Pt(2)


def _re_formula(rs):
    """Render a stored `re_struct` as valid lme4 syntax.

    17_brainstem_ei_lmm.R stores the retained structure packed, with a single " + "
    and no parentheses: "1|subject + 1|neuron". The footnote used to wrap the WHOLE
    string in one pair of brackets -- f"+ ({rs.replace('|', ' | ')})" -- which emitted
    `(1 | subject + 1 | neuron)`. That is not lme4 syntax, and it reads as one grouping
    factor rather than two crossed ones. Each term gets its own parentheses here. Also
    strips the annotation the R script appends when a rung was dropped, as in
    "1|neuron (subject dropped)" for SCiw.
    """
    out = []
    for t in str(rs).split(" + "):
        t = t.split("(")[0].strip()
        if t:
            out.append("(" + t.replace("|", " | ") + ")")
    return " + ".join(out)


def main():
    if not SRC.exists():
        raise SystemExit(f"missing {SRC}\n  Run: Rscript code/analysis/17_brainstem_ei_lmm.R")
    d = pd.read_csv(SRC)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    d.to_csv(CSV_OUT, index=False)

    def _scope(s):
        sub = d[d.scope == s]
        return sub.set_index("contrast").loc[
            [c for c in ORDER if c in set(sub.contrast)]].reset_index()
    pooled = _scope("pooled_measurable")           # the quotable fit
    floored = _scope("pooled") if (d.scope == "pooled").any() else None
    nuc = d[(d.scope == "nucleus") & (d.contrast == "R vs W: inh vs exc")].copy()
    nuc["n"] = nuc.n_exc + nuc.n_inh
    nuc = nuc.sort_values("n", ascending=False)

    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Pt(40)

    p = doc.add_paragraph()
    r = p.add_run("Table S12. ")
    r.bold = True
    r.font.size = Pt(10)
    p.add_run("Spontaneous firing rate of cross-correlogram-typed brainstem "
              "neurons across vigilance states, by excitatory/inhibitory type "
              "(linear mixed models, Benjamini–Hochberg FDR-corrected within contrast type)."
              ).font.size = Pt(10)

    ex = pooled.iloc[0]
    # Held back and emitted with the footnote AFTER the panels -- Science style puts the
    # note under the table, and the house style is ONE consolidated note, not two.
    _METHOD = (
        f"log2(firing rate) ~ state \u00d7 type + {_re_formula(ex.re_struct)}. "
        f"Random effects were reduced along a fixed ladder from a by-animal random "
        f"slope for state, (state | subject) + (1 | neuron); the structure above is "
        f"the richest that converged for the pooled fit, and each nucleus in panel B "
        f"was reduced independently. "
        f"Excitatory is the reference type and wake the reference state, so a positive "
        f"interaction means inhibitory neurons change more positively than excitatory "
        f"neurons. Estimates are log2 fold changes; 1 unit = a doubling. "
        # THE INTERVAL AND THE STAR ARE ON DIFFERENT FOOTINGS (2026-11-30). The CI
        # is Wald from the raw standard error; P is BH-corrected. In panel B the APN
        # interaction has a CI excluding zero (raw p = 0.043) beside q = 0.137 and an
        # n.s. mark, so a reader takes one of them to be wrong. This table's whole
        # stance is to read the interval rather than the star, which is unsafe while
        # the interval's footing is unstated. Table S7 already says this of itself.
        f"The 95% CI is Wald from the uncorrected standard error, while P is "
        f"BH-corrected, so an interval may exclude zero on a row marked n.s. "
        f"n = {int(ex.n_exc)} excitatory and {int(ex.n_inh)} inhibitory neurons from "
        f"{int(ex.n_subjects)} animals. Cohort {ex.cohort}, artifact {ex.artifact}. ")

    doc.add_paragraph().add_run(
        "A. Pooled across brainstem nuclei (neurons above 0.05 Hz in every state)")
    _hdr(doc.paragraphs[-1])
    _grid(doc,
          ["Contrast", "log2 fold", "95% CI", "SE", "t", "df", "P (FDR)", ""],
          [[LABEL.get(r.contrast, r.contrast), f"{r.log2_fold:+.3f}", _ci(r),
            f"{r.se:.3f}", f"{r.t:+.2f}", f"{r.df:.0f}", _fmt_q(r.q_fdr), r.stars]
           for r in pooled.itertuples()])

    # The floored fit ("pooled") is NOT drawn. It existed only to show that the 0.01 Hz
    # floor rather than the data sets the sign, which is an argument about our own method,
    # not a result -- and a panel a reader is told not to quote is a panel that should not
    # be in the table. It stays in the CSV, where the audit trail belongs.
    doc.add_paragraph()
    doc.add_paragraph().add_run(
        "B. Per nucleus: REM vs wake, inhibitory vs excitatory (interaction)")
    _hdr(doc.paragraphs[-1])
    _grid(doc,
          ["Nucleus", "n exc", "n inh", "log2 fold", "95% CI", "t", "P (FDR)", ""],
          [[r.region, int(r.n_exc), int(r.n_inh), f"{r.log2_fold:+.3f}", _ci(r),
            f"{r.t:+.2f}", _fmt_q(r.q_fdr), r.stars] for r in nuc.itertuples()])

    foot = doc.add_paragraph()
    foot.paragraph_format.space_before = Pt(8)
    _fr = foot.add_run(
        _METHOD +
        "*, P (FDR) < 0.05; **, P (FDR) < 0.01; ***, P (FDR) < 0.001; n.s., not significant. "
        "Rates are measured on neurons detectable in every state; 13% of excitatory "
        "neurons fall below 0.01 Hz in REM against 0.8% of inhibitory neurons, and those "
        "are counted as silencing rather than entered as a rate. "
        "FDR within contrast type (marginal, interaction, level). Nuclei with fewer "
        "than 8 neurons of either type were not fitted; ambiguous CCG calls are "
        "excluded. Inhibitory labels are censored at low firing rates, so these "
        "results describe CCG-typable neurons rather than a random sample of the "
        "brainstem.")
    _fr.italic = True; _fr.font.size = Pt(7.5)

    portrait_1in(doc)   # journal: 1in margins, portrait
    doc.save(DOCX_OUT)
    print(f"wrote {CSV_OUT}")
    print(f"wrote {DOCX_OUT}")
    print(f"\npooled rows: {len(pooled)} | nuclei fitted: {len(nuc)}")
    key = pooled[pooled.contrast == "R vs W: inh vs exc"].iloc[0]
    print(f"primary interaction: {key.log2_fold:+.3f} {_ci(key)} q={_fmt_q(key.q_fdr)} {key.stars}")


if __name__ == "__main__":
    main()
