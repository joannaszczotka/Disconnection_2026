"""
Fig S3 panel B - recording coverage by region.

A horizontal bar panel: for every region the cohort covers, how many probe INSERTIONS,
how many SESSIONS and how many SUBJECTS it was recorded in. The forty best-covered
regions occupy the main axis; the long tail goes in an inset at its own scale, so the
thinly covered structures stay readable instead of collapsing against the axis.

PANEL A IS NOT DRAWN HERE. The four translucent brain renders showing probe insertions
on the Allen atlas are made by hand in Blender and composited separately; this script
owns panel B only. See code/qc/release_policy.csv.

THE COLLAPSE. Raw histology labels are collapsed to the level the figure claims: cortex
loses its layers (RSPv5 -> RSP), and a few subcortical FAMILIES whose subdivisions carry
no separate claim in the paper are pooled (DG-mo/sg/po -> DG, SCig/SCiw/... -> SC,
MGv/m/d -> MG, LGd-co/ip/sh + LGv -> LG, CENT2/3, CUL4). Everything else keeps its Allen
acronym, so ICc/ICd/ICe, VPL vs VPMpc and LSc vs LSr stay apart. White matter, ventricles
and `root` are dropped: they are not recording targets, not regions with no coverage.
Regions seen in fewer than MIN_INS insertions are pooled out of the figure entirely and
the count of what that removed is printed.

COHORT -- AND A DISCREPANCY WORTH KNOWING. The filter is applied HERE, via
cohort.in_cohort, not in the cached inventory, so the cohort stays a read-time decision.
The PUBLISHED figure was made with DISCO_COHORT=extended, the full 31 animals: that
reproduces its printed numbers exactly (CA1 1,474 units / 73 insertions; MB 1,039 / 66),
while `standard` gives 1,422 / 68 and `published` gives 1,321 / 62.

That is defensible and probably deliberate -- S2 documents what was RECORDED, and a
coverage figure that hid three animals because a later analysis excluded them would be
describing the experiment inaccurately. But it does mean this figure counts a different
population from every analysis figure in the paper, which use `standard` (28 animals;
the three FAST_ISI animals Batman, Waxey and Dua run a different stimulus design). If
that asymmetry is intended it should be stated in the legend; if not, this is where it
is decided. Run with DISCO_COHORT=extended to match the submitted figure.

Inputs:
  <revision>/figS3_region_inventory.parquet
      (code/preprocessing/build_figS3_region_inventory.py)

Outputs:
  figures/<artifact>/figS3_recording_coverage.{png,pdf}

Harvested 2026-10-31 from notebooks/revision_reply/13_cohort_coverage/
figS3_recording_coverage.ipynb, cells 2 and 3. Changes on the way in: paths through
config, the inventory read from the SHARED tree (region membership is anatomy and does
not follow DISCO_ARTIFACT), and the figure saved rather than only shown.
"""
import os
import re
import sys as _sys
from pathlib import Path as _P

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import config as _cfg
import cohort
import regions as _reg
from config import FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

INV = _cfg.SHARED_REVISION_OUT / "figS3_region_inventory.parquet"
if not INV.exists():
    raise SystemExit(f"missing {INV}\n  build it: python code/preprocessing/"
                     "build_figS3_region_inventory.py")
inv = pd.read_parquet(INV)
# Self-contained: re-runs cell 1's loader if needed.


COHORT  = os.environ.get("DISCO_COHORT", "extended")   # "published" = the 24 of the submission
MIN_INS = 3        # regions seen in fewer insertions than this are pooled out of the figure


# ── the collapse ─────────────────────────────────────────────────────────────
# Cortex loses its layers (RSPv5 -> RSP); a handful of subcortical FAMILIES whose
# subdivisions carry no separate claim in the paper are pooled (DG-mo/sg/po -> DG,
# SCig/SCiw/... -> SC, MGv/m/d -> MG, LGd-co/ip/sh + LGv -> LG, CENT2/3, CUL4).
# Everything else keeps its Allen acronym, so ICc/ICd/ICe, VPL vs VPMpc, LSc vs LSr
# stay apart. White matter, ventricles and `root` are dropped: they are not targets.
CTX = ["VISp", "VISpm", "VISa", "VISam", "VISl", "VISrl",
       "SSp", "SSs", "MOp", "MOs", "AUD", "ACA", "RSP"]
DROP_EXACT = {"root", "fiber tracts", "AQ", "V3", "VL", "SEZ", "chpl", "ICB"}
DROP_TRACT = re.compile(r'^(cc[sb]|cing|dhc|alv|fp|ml|mtg|int|pc|fi|or|scwm|cpd|fr|sm'
                        r'|scp|mlf|hbc|em|df|vhc|bsc|ll|arb|st|opt)$')
POOL = [(re.compile(r'^DG-'),                       "DG"),
        (re.compile(r'^SC(ig|iw|dg|dw|op|sg|zo)$'), "SC"),
        (re.compile(r'^MG[vmd]$'),                  "MG"),
        (re.compile(r'^LG(d-(co|ip|sh)|v)$'),       "LG"),
        (re.compile(r'^CENT\d'),                    "CENT"),
        (re.compile(r'^CUL'),                       "CUL")]

def collapse(h):
    h = str(h).strip()
    if h in DROP_EXACT or DROP_TRACT.match(h) or h in cohort_excl: return None
    b = re.sub(r'\d+[/\da-z ]*$', '', re.sub(r'_(infra|supra)$', '', h.split("-")[0])).strip()
    if b in CTX: return b
    for c in sorted(CTX, key=len, reverse=True):
        if b.startswith(c): return c
    for rx, name in POOL:
        if rx.match(h): return name
    return h

cohort_excl = _reg.EXCLUDE_REGIONS_ALWAYS          # AT — excluded everywhere

d = inv.copy()
d["region"] = d.histology.map(collapse)
d = d.dropna(subset=["region"])
d = d[d.subject_expt_probe.map(cohort.in_cohort)]

tab = (d.groupby("region")
         .agg(units=("cluster_ids", "size"), insertions=("subject_expt_probe", "nunique"),
              sessions=("session", "nunique"), subjects=("subject", "nunique"))
         .sort_values(["insertions", "units"], ascending=False))

shown, rest = tab[tab.insertions >= MIN_INS], tab[tab.insertions < MIN_INS]
print(f"cohort={COHORT}  {d.subject_expt_probe.nunique()} insertions / "
      f"{d.session.nunique()} sessions / {d.subject.nunique()} subjects / {len(d):,} units")
print(f"{len(tab)} regions; {len(shown)} shown (>= {MIN_INS} insertions), "
      f"{len(rest)} pooled out ({rest.units.sum():,} units, "
      f"{100*rest.units.sum()/tab.units.sum():.1f}% of units)")
print(shown.to_string())


plt.rcParams["figure.dpi"]  = 200      # crisp inline render
plt.rcParams["savefig.dpi"] = 400

MAIN_N   = 40        # regions in the main axis; the rest go in the inset
INS, SES, SUB = "#66c2a5", "#fc8d62", "#8da0cb"      # Set2 1-3, as in the submitted figure
INK, MUTE = "#000000", "#6b6b6b"                     # labels black, bar-end counts grey
BH = 0.27


main, ins_tab = shown.iloc[:MAIN_N], shown.iloc[MAIN_N:]
SERIES = [("Insertions", "insertions", INS), ("Sessions", "sessions", SES),
          ("Subjects", "subjects", SUB)]


def _labels(vals, ys, xmax, fs, ax):
    """Bar-end counts that never collide.

    The three bars of a group sit ~5 pt apart, so their end labels overlap whenever the
    values are close. Two rules fix it: identical neighbours collapse to ONE label at the
    midpoint of the bars it covers, and what remains is laid out left to right, each label
    pushed past the end of the one above it. Within a group that is a guaranteed no-overlap;
    between groups a whole row of spacing already separates them.
    """
    w = ax.get_window_extent().width / ax.figure.dpi * 72.0      # axis width in points
    per_pt = xmax / w                                            # data units per point
    runs = []                                                    # (value, mid-y, order)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        runs.append((vals[i], float(np.mean(ys[i:j + 1]))))
        i = j + 1
    runs.sort(key=lambda r: -r[1])                               # top row first
    cursor = -np.inf
    for v, yy in runs:
        txt = f"{v:g}"
        x = max(v + 0.9 * per_pt * fs * 0.35, cursor)
        ax.text(x, yy, txt, va="center", ha="left", fontsize=fs, color=MUTE, zorder=4)
        cursor = x + len(txt) * fs * 0.62 * per_pt + 1.2 * per_pt * fs * 0.35


def draw(ax, t, fs_lab, fs_val, xmax, xtick):
    y = np.arange(len(t))[::-1].astype(float)
    for k, (lab, col, c) in enumerate(SERIES):
        off = (k - 1) * BH                      # Subjects on top, Insertions at the bottom
        ax.barh(y + off, t[col].values, height=BH * 0.92, color=c, zorder=3,
                label=lab if ax is ax_main else None)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r} [{n}]" for r, n in zip(t.index, t.units)],
                       fontsize=fs_lab, color=INK)
    ax.set_ylim(-0.9, len(t) - 0.3)
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_locator(MultipleLocator(xtick))
    ax.tick_params(axis="x", labelsize=fs_lab - 1.6, length=3, color=MUTE, labelcolor=INK)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTE); ax.spines[s].set_linewidth(.8)
    ax.figure.canvas.draw()                     # window extents, for the label layout
    for rank in range(len(t)):
        vals = [t[col].values[rank] for _, col, _ in SERIES]
        ys   = [y[rank] + (k - 1) * BH for k in range(3)]
        _labels(vals, ys, xmax, fs_val, ax)


fig = plt.figure(figsize=(6.8, 12.0))
ax_main = fig.add_axes([0.185, 0.040, 0.78, 0.925])
xmax = int(np.ceil(main.insertions.max() / 10) * 10)
draw(ax_main, main, 9.0, 5.8, xmax, 10)
ax_main.set_xlabel("Count", fontsize=8, color=INK)

ax_ins = fig.add_axes([0.590, 0.062, 0.370, 0.525])
imax = int(np.ceil(ins_tab.insertions.max() / 5) * 5)
draw(ax_ins, ins_tab, 7.4, 5.2, imax, 5)
for s in ("top", "right"):
    ax_ins.spines[s].set_visible(True); ax_ins.spines[s].set_color(MUTE)
ax_ins.patch.set_alpha(1.0)

h, l = ax_main.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.57, 1.0), ncol=3, frameon=False,
           fontsize=8, handlelength=1.1, handleheight=.9, columnspacing=1.6,
           labelcolor=INK)
png = FIG_DIR / "figS3_recording_coverage.png"
pdf = FIG_DIR / "figS3_recording_coverage.pdf"
fig.savefig(png, dpi=400, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
print(f"\nSaved: {png}\nSaved: {pdf}")
