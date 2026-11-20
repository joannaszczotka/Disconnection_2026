"""
Fig S1 - stimulus delivery is not contingent on ongoing brain activity.

Two panels, the exogeneity check that the causal framing rests on:

    A  slow-oscillation phase at stimulus onset in NREM, 24 bins, against uniform.
       If the scheduler were listening to the cortex, onsets would pile up at a
       preferred phase; the resultant vector length R says how far from uniform they
       actually are.
    B  cortical firing in a 100 ms window at stimulus onset in REM, against firing at
       randomly sampled REM times. Each animal is divided by its own random-REM median,
       so the test is within-animal and an animal with a high baseline cannot carry it.

This figure is the reason the paper can treat stimulus timing as as-if-random with
respect to brain state. It was ADDED during revision, which is what pushed every later
supplementary figure down by one -- see code/qc/figure_map.csv.

The 2 s isochronous train is computed and printed but deliberately NOT drawn: it is a
different schedule and belongs in the response text, not in a panel about the jittered
one. Panel B keeps every jittered-schedule animal with any REM onset and any ambient
draw, with no per-animal minimum (v2 dropped five animals with <20 REM stimuli); the
small animals make the within-animal ratio noisier but each is still one value in the
per-animal test.

Harvested 2026-10-31 from notebooks/revision_reply/01_causal_framework/
figS1_exogeneity.ipynb, cell 7 ("FINAL v3"), which supersedes the five earlier draft
cells in that notebook. Changes on the way in: paths resolve through config rather than
the notebook's nbpaths helper and a hardcoded cache path, and the figure is saved as
well as shown. The analysis is unchanged.

Cohort: NO filter is applied, and none is needed -- measured 2026-10-31, the ambient
cache contains 26 subjects and select_cohort under `standard` drops 0.0% of its rows,
because it was built from the jittered-schedule animals only. The phase caches are
likewise already restricted. Adding a filter here would be a no-op that implied
otherwise.

Artifact: rem_ambient_activity.parquet exists ONLY as a masked build, so this script
requires DISCO_ARTIFACT=masked and will fail loudly under raw rather than silently
resolving to a different population.

Inputs:
  <revision>/rebuttal_cache/exo_phase.npz     NO PRODUCER - see code/qc/
  <revision>/rebuttal_cache/train_phase.npz   NO PRODUCER   audit_data_provenance.py
  <revision>/rem_ambient_activity.parquet     (code/preprocessing/build_rem_ambient_activity.py)

Outputs:
  figures/<artifact>/figS1_exogeneity.{png,pdf}
"""
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import config as _cfg
from config import FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT = _cfg.ARTIFACT
CACHE = str(_cfg.SHARED_REVISION_OUT / "rebuttal_cache")   # cache is artifact-invariant
REVISION_OUT = str(_cfg.REVISION_OUT)
import os
import numpy as np, pandas as pd
from scipy import stats
import matplotlib as mpl
import matplotlib.pyplot as plt

BLUE, RED, INK = "#4878A8", "#B2182B", "#222222"
GREY = "#C5CEDA"   # soft blue-grey: sits with A's blue, lets the red trace read on top
NBIN, DPI = 24, 600
CM = 1 / 2.54

def resultant(ph):
    ph = np.asarray(ph, float); ph = ph[np.isfinite(ph)]
    return float(np.abs(np.exp(1j*ph).mean())), ph.size
def frac_hist(ph, nb=NBIN):
    h, e = np.histogram(np.mod(np.asarray(ph, float), 2*np.pi), bins=nb, range=(0, 2*np.pi))
    return e, h / h.sum()

# ── data ─────────────────────────────────────────────────────────────────────────────
ph_jit = np.load(f"{CACHE}/exo_phase.npz", allow_pickle=True)["allph"]
# exo_phase.npz (no producer) stores each trial once per recording channel/probe: 42,217
# entries but 13,456 distinct phases, each repeated 1-6 times (one value 30 times). The
# legend's n was entries, not stimuli, and exceeded the 20,599 NREM trials that exist.
# Collapse to one phase per trial; identical values to 1e-9 rad are the same trial.
ph_jit = np.unique(np.round(ph_jit[np.isfinite(ph_jit)], 9))
_tr    = np.load(f"{CACHE}/train_phase.npz", allow_pickle=True)
ph_trn = np.concatenate([_tr[k] for k in _tr.files if k.endswith("_click_ph")])

AMB  = pd.read_parquet(f"{REVISION_OUT}/rem_ambient_activity.parquet")
MEAS = "fr_mean"

# one row per animal: within-animal normalisation, no minimum stimulus count
_rand, _stim, _ratio, _mo, _ma, _no = [], [], [], [], [], []
for _a, _g in AMB.groupby("subject"):
    o = _g.loc[_g.kind == "onset",   MEAS].dropna().values
    m = _g.loc[_g.kind == "ambient", MEAS].dropna().values
    if not len(o) or not len(m):
        continue
    med = np.median(m)
    if not np.isfinite(med) or med <= 0:
        continue
    _rand.append(m / med); _stim.append(o / med); _ratio.append(np.median(o) / med)
    _mo.append(np.median(o)); _ma.append(med); _no.append(len(o))
RAND, STIM = np.concatenate(_rand), np.concatenate(_stim)
RATIO, _mo, _ma, _no = map(np.array, (_ratio, _mo, _ma, _no))

# ── figure ───────────────────────────────────────────────────────────────────────────
RC = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
      "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
      "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
      "xtick.major.size": 2.5, "ytick.major.size": 2.5}
with mpl.rc_context(RC):
    fig = plt.figure(figsize=(18*CM, 8.2*CM), dpi=DPI)
    gs  = fig.add_gridspec(1, 2, width_ratios=[1, 1.04], wspace=.30,
                           bottom=.20, top=.90, left=.06, right=.98)

    axA = fig.add_subplot(gs[0, 0], projection="polar")
    e, fj = frac_hist(ph_jit); w = np.diff(e); ctr = e[:-1] + w/2
    axA.bar(ctr, fj, width=w, color=BLUE, alpha=.55, edgecolor="white", lw=.4, zorder=2)
    axA.plot(np.linspace(0, 2*np.pi, 200), np.full(200, 1/NBIN), color=INK, lw=.8,
             ls=(0, (4, 3)), zorder=5)
    axA.set_yticklabels([]); axA.set_xticks(np.deg2rad([0, 90, 180, 270]))
    axA.tick_params(labelsize=7.5); axA.grid(alpha=.25, lw=.5); axA.set_ylim(0, fj.max()*1.18)
    Rj, nj = resultant(ph_jit); Rt, nt = resultant(ph_trn)
    axA.text(.5, -.22, f"NREM · {nj:,} stimuli", transform=axA.transAxes,
             ha="center", fontsize=8.5, color=BLUE, fontweight="bold")

    axB = fig.add_subplot(gs[0, 1])
    _hi = np.nanpercentile(np.r_[RAND, STIM], 99)
    _bins = np.linspace(0, _hi, 34)
    axB.hist(RAND, bins=_bins, density=True, color=GREY, lw=0, zorder=2,
             label="random REM times")
    axB.hist(STIM, bins=_bins, density=True, histtype="step", color=RED, lw=1.4, zorder=4,
             label="at stimulus onset")
    axB.set_xlim(0, _hi)
    axB.set_xlabel("cortical firing rate (normalized)", fontsize=8.5)
    axB.set_ylabel("density", fontsize=8.5)
    axB.tick_params(labelsize=7.5)
    axB.legend(frameon=False, fontsize=8, loc="upper right", handlelength=1.3,
               handletextpad=.6, borderaxespad=.2)
    for sp in ("top", "right"):
        axB.spines[sp].set_visible(False)
    axB.text(.5, -.22, f"REM · {len(STIM):,} stimuli vs {len(RAND):,} random times",
             transform=axB.transAxes, ha="center", fontsize=8.5, color=BLUE, fontweight="bold")

    for a, L in zip([axA, axB], "AB"):
        p = a.get_position()
        fig.text(p.x0 - .045, p.y1 + .02, L, fontsize=12, fontweight="bold", va="bottom", color=INK)
    png = FIG_DIR / "figS1_exogeneity.png"
    pdf = FIG_DIR / "figS1_exogeneity.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"\nSaved: {png}\nSaved: {pdf}")

# ── numbers for the legend and the response text (printed, never drawn) ──────────────
print(f"ARTIFACT={ARTIFACT}")
print(f"A  NREM jittered  R = {Rj:.4f}  n = {nj:,}")
print(f"   (2 s train R = {Rt:.4f}, n = {nt:,} -- NOT drawn; keep in the response text)")
print(f"\nB  REM: {len(RATIO)} animals | {len(STIM):,} stimuli vs {len(RAND):,} random REM times")
print(f"   REM stimuli per animal: median {int(np.median(_no))}, range {_no.min()}-{_no.max()}")
print(f"   WITHIN-ANIMAL ratio (stimulus / random), one value per animal:")
print(f"     median {np.median(RATIO):.3f}  ({100*(np.median(RATIO)-1):+.1f}%)   "
      f"IQR {np.percentile(RATIO,25):.3f}-{np.percentile(RATIO,75):.3f}")
print(f"     {int((RATIO>1).sum())}/{len(RATIO)} animals above 1 (chance {len(RATIO)/2:.1f})")
print(f"   paired Wilcoxon on medians: p = {stats.wilcoxon(_mo, _ma).pvalue:.3f}")
_afr = []
for _a, _g in AMB.groupby("subject"):
    o = _g.loc[_g.kind == 'onset', 'af'].dropna().values
    m = _g.loc[_g.kind == 'ambient', 'af'].dropna().values
    if len(o) and len(m) and np.median(m) > 0:
        _afr.append(np.median(o) / np.median(m))
_afr = np.array(_afr)
print(f"   robustness, af(>0.5 Hz): within-animal ratio median {np.median(_afr):.3f}, "
      f"{int((_afr>1).sum())}/{len(_afr)} above 1")
