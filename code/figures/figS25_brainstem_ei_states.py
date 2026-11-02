"""
Fig S25 - functionally classified brainstem neurons across vigilance states.

One composite, five panels:

    A  E/I census: every CCG-typed brainstem neuron as excitatory, inhibitory or ambiguous
    B  excitatory and inhibitory fractions by nucleus, ordered by sample size
    C  spontaneous firing rate on a log axis, Wake -> NREM -> REM
    D  the same rates normalised to each neuron's own Wake rate
    E  the normalised view again, one panel per nucleus, ordered by n

Types come from the continuous-CCG classification (Lozano 2026 criteria, jitter-corrected
peaks, thresholds set on the corrected distribution); see code/preprocessing/
build_ei_labels_ccg.py and code/preprocessing/stage_ei_labels.py. Rates are spontaneous,
measured away from stimuli, one value per neuron per state.

Panel E shows EVERY nucleus with no minimum n, down to n=1, so the plate is the complete
picture rather than a selection; each panel carries its own n so the thin ones read as
thin. Colliculus subdivisions are pooled (SC*, IC*) because those are layers.

A NOTE ON THE CENSUS NUMBER. Panel A's split is the classification AS PUBLISHED. The
trough-censoring control (code/controls/ccg_detectability_censoring.py) shows that a CCG
trough is bounded below by the coincidence density while a peak is not, so pairs with
lambda < thr_neg^2 CANNOT yield an inhibitory label: 43.1% of pairs are inhibition-
censored. On the uncensored subset the balance is 78.4% inhibitory against 59.3% here.
The published figure is therefore a FLOOR on the inhibitory fraction, not a point
estimate, and the honest bracket is 59.3-78.4%. Both are above half, so the claim the
figure supports is unchanged.

Harvested 2026-10-31 from notebooks/revision_reply/05_brainstem_ei/
brainstem_ei_lozano_plots.ipynb, cell 18, which was already written self-contained.
Changes on the way in: the two input paths resolve through config instead of being
hardcoded, and the figure is saved rather than only shown. Nothing else differs.

COHORT -- NOT APPLIED, AND THAT IS WHAT THE PUBLISHED FIGURE DID. Measured
2026-10-31: under DISCO_COHORT=standard, select_cohort would drop 7.4% of
ei_labels_ccg (986 -> 913 typed neurons, 22 -> 20 animals) and 6.6% of
brainstem_baseline_fr. So the published census of 986 is the UNFILTERED count, and
this figure counts a different population from the evoked-analysis figures, which run
on standard (28 animals).

For an E/I classification census that is defensible: the three FAST_ISI animals are
excluded from `standard` because their click is relabelled and carries no comparable
evoked response, which has no bearing on cross-correlogram typing or on spontaneous
firing rate. But it is an asymmetry, it is not stated in the legend, and S2 has the
same one. If it should be made consistent, add _cfg.select_cohort on both inputs here
-- the census would then read 913, not 986, and the caption number changes with it.

Inputs:
  data/processed/ei_labels_ccg.parquet        (code/preprocessing/stage_ei_labels.py)
  <revision>/brainstem_baseline_fr.parquet    (code/preprocessing/build_brainstem_baseline_fr.py)

Outputs:
  figures/<artifact>/figS25_brainstem_ei_states.{png,pdf}
"""
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import config as _cfg
from config import FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# SHARED_, not PROCESSED: the CCG E/I labels are artifact-INVARIANT and have no masked
# twin. extract() reads spike times from the sorting, never from psths/, so the stimulus-
# offset mask cannot reach them -- verified by rebuilding under both settings and getting
# byte-identical OUT/CACHE/CENSUS. Routing this through the forked PROCESSED would just
# point at a directory that does not exist.
LAB = str(_cfg.SHARED_PROCESSED / "ei_labels_ccg.parquet")
# artifact-aware: this one HAS a masked build, and spontaneous rates are measured in
# windows that can overlap the edited band, so the fork is meaningful here.
FR  = str(_cfg.REVISION_OUT / "brainstem_baseline_fr.parquet")

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom",
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.linewidth": 0.6, "figure.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
    # the cell set no dpi, so the inline PNG came out at matplotlib's default 100 and the
    # 180 mm figure rendered ~709 px wide. 300 gives ~2126 px at the same physical size,
    # i.e. print resolution with every font and line width unchanged.
    "figure.dpi": 300, "savefig.dpi": 300,
})
EXC, EXC_D = "#E0613A", "#B8431F"
INH, INH_D = "#6C5CE0", "#4A3CB0"
INK = "#1a1a1a"
ST, SN = ["W", "N", "R"], {"W": "Wake", "N": "NREM", "R": "REM"}
FLOOR, MIN_N, YCLIP = 0.01, 10, 5.0


def pool_colliculi(r):
    """Colliculus subdivisions are layers; pooling keeps the structure, not a coarse family."""
    r = str(r)
    if r.startswith("SC"): return "SC"
    if r.startswith("IC"): return "IC"
    return r


lab = pd.read_parquet(LAB)
assert lab.groupby(["sep", "source"]).ngroups == len(lab), "labels duplicated — regenerate"
lab["region"] = lab.region.map(pool_colliculi)
L = (lab[lab.ei.isin(["excitatory", "inhibitory"])]
     .rename(columns={"sep": "subject_expt_probe", "source": "cluster_ids"}))
w = (pd.read_parquet(FR)
       .pivot_table(index=["subject_expt_probe", "cluster_ids"], columns="state", values="fr")
       .reset_index())
m = L.merge(w, on=["subject_expt_probe", "cluster_ids"], how="inner")
m = m[np.isfinite(m.W) & np.isfinite(m.N) & np.isfinite(m.R)].copy()
for s in ST:
    m[f"d{s}"] = np.log2((m[s] + FLOOR) / (m.W + FLOOR))

# Every nucleus, ordered by sample size. No minimum: panels down to n=1 are shown so the
# plate is the complete picture rather than a selection, and each panel carries its own n
# so the thin ones read as thin. "all brainstem" is not repeated here — panels C and D are
# that same pooled view at full size.
order  = m.groupby("region").size().sort_values(ascending=False)
panels = list(order.index)
ncol   = 4
nrow   = int(np.ceil(len(panels) / ncol))

fig = plt.figure(figsize=(180/25.4, (56 + 58 + 38*nrow)/25.4))
outer = fig.add_gridspec(3, 1, height_ratios=[56, 58, 38*nrow], hspace=.30,
                         left=.085, right=.975, top=.945, bottom=.035)

# ── a · census: overall balance, and composition per nucleus ─────────────────
gsa = outer[0].subgridspec(1, 2, width_ratios=[1, 2.5], wspace=.30)

ax = fig.add_subplot(gsa[0, 0])
cnt = lab.ei.value_counts()
vals = [cnt.get("excitatory", 0), cnt.get("inhibitory", 0), cnt.get("ambiguous", 0)]
cols = [EXC, INH, "#c9c9c9"]
wedges, _ = ax.pie(vals, colors=cols, startangle=90, counterclock=False,
                   wedgeprops=dict(width=.42, edgecolor="white", linewidth=1.1))
tot = sum(vals)
ax.text(0, .08, f"{tot:,}", ha="center", va="center", fontsize=13, fontweight="bold")
ax.text(0, -.20, "neurons", ha="center", va="center", fontsize=7, color="0.45")
ax.set_aspect("equal")
ax.set_title("A   E/I census", loc="left", fontsize=8.6, fontweight="bold", pad=6)
ax.legend(handles=[Line2D([], [], marker="s", ls="", color=c, ms=6,
                          label=f"{n}  {v:,}  ({v/tot*100:.0f}%)")
                   for n, v, c in zip(["excitatory", "inhibitory", "ambiguous"], vals, cols)],
          frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(-.30, -.28),
          handletextpad=.4)

ax = fig.add_subplot(gsa[0, 1])
comp = (lab[lab.ei.isin(["excitatory", "inhibitory"])]
        .groupby(["region", "ei"]).size().unstack(fill_value=0))
comp = comp[(comp.sum(1) >= MIN_N)].sort_values("inhibitory", ascending=True)
frac = comp.div(comp.sum(1), axis=0)
y = np.arange(len(comp))
ax.barh(y, frac.excitatory, color=EXC, height=.72, edgecolor="white", linewidth=.5)
ax.barh(y, frac.inhibitory, left=frac.excitatory, color=INH, height=.72,
        edgecolor="white", linewidth=.5)
ax.axvline(.5, color=INK, lw=.8, ls=(0, (3, 2)), zorder=4)
for i, (_, r) in enumerate(comp.iterrows()):
    ax.text(1.015, i, f"{int(r.sum())}", va="center", fontsize=6.1, color="0.45")
ax.set_yticks(y); ax.set_yticklabels(comp.index, fontsize=6.8)
ax.set_xlim(0, 1.07); ax.set_xticks([0, .25, .5, .75, 1])
ax.set_xticklabels(["0", "25", "50", "75", "100%"])
ax.set_xlabel("composition"); ax.set_ylim(-.7, len(comp) - .3)
ax.set_title("B   Composition by nucleus", loc="left", fontsize=8.6,
             fontweight="bold", pad=6)

# ── c/d · pooled dynamics, every neuron ─────────────────────────────────────
gsb = outer[1].subgridspec(1, 2, wspace=.26)
GRPS = [("excitatory", m[m.ei == "excitatory"], EXC, EXC_D),
        ("inhibitory", m[m.ei == "inhibitory"], INH, INH_D)]

ax = fig.add_subplot(gsb[0, 0])
for nm, g, c, cd in GRPS:
    Y = np.log10(g[ST].clip(lower=FLOOR).values)
    for row in Y:
        ax.plot([0, 1, 2], row, color=c, lw=.45, alpha=.07, zorder=1, rasterized=True)
    ax.plot([0, 1, 2], [np.log10(g[s].median()) for s in ST], color=cd, lw=2.6,
            marker="o", ms=5, mec="white", mew=1.2, zorder=5, label=f"{nm}  n={len(g)}")
tk = [0.01, 0.1, 1, 10, 100]
ax.set_yticks(np.log10(tk)); ax.set_yticklabels([f"{t:g}" for t in tk])
ax.set_xticks([0, 1, 2]); ax.set_xticklabels([SN[s] for s in ST])
ax.set_ylabel("spontaneous firing rate (Hz)"); ax.set_xlim(-.25, 2.25)
ax.set_title("C   Absolute rate", loc="left", fontsize=8.6, fontweight="bold", pad=6)
ax.legend(frameon=False, fontsize=6.6, loc="lower right", handlelength=1.4)

ax = fig.add_subplot(gsb[0, 1])
ends = []
for nm, g, c, cd in GRPS:
    Y = np.clip(g[[f"d{s}" for s in ST]].values, -YCLIP, YCLIP)
    for row in Y:
        ax.plot([0, 1, 2], row, color=c, lw=.45, alpha=.07, zorder=1, rasterized=True)
    med = [g[f"d{s}"].median() for s in ST]
    ax.plot([0, 1, 2], med, color=cd, lw=2.6, marker="o", ms=5, mec="white",
            mew=1.2, zorder=5)
    ends.append((med[2], cd))
ends.sort()
off = [-.42, .42] if ends[1][0] - ends[0][0] < .8 else [0, 0]
for (v, c), o in zip(ends, off):
    ax.annotate(f"{v:+.2f}", xy=(2, v + o), xytext=(8, 0), textcoords="offset points",
                color=c, fontsize=7.4, fontweight="semibold", va="center")
ax.axhline(0, color="#b0b0b0", lw=1.0, ls=(0, (4, 3)))
ax.set_xticks([0, 1, 2]); ax.set_xticklabels([SN[s] for s in ST])
ax.set_ylim(-YCLIP - .3, YCLIP + .3); ax.set_xlim(-.25, 2.45)
ax.set_ylabel("log$_2$ change from own Wake")
ax.set_title("D   Normalised to each neuron's Wake", loc="left", fontsize=8.6,
             fontweight="bold", pad=6)

# ── e · every nucleus ───────────────────────────────────────────────────────
gsc = outer[2].subgridspec(nrow, ncol, hspace=.55, wspace=.14)
x = np.arange(3)
for k, reg in enumerate(panels):
    ax = fig.add_subplot(gsc[k // ncol, k % ncol])
    d = m[m.region == reg]
    lbl = []
    for ei, c, cd in [("excitatory", EXC, EXC_D), ("inhibitory", INH, INH_D)]:
        g = d[d.ei == ei]
        if not len(g): continue
        Y = np.clip(g[[f"d{s}" for s in ST]].values, -YCLIP, YCLIP)
        for row in Y:
            ax.plot(x, row, color=c, lw=.4, alpha=.13, zorder=1, rasterized=True)
        med = [g[f"d{s}"].median() for s in ST]
        ax.plot(x, med, color=cd, lw=2.0, marker="o", ms=3.4, mec="white", mew=.9, zorder=5)
        lbl.append((med[2], cd, len(g)))
    lbl.sort()
    o2 = [-.9, .9] if len(lbl) == 2 and lbl[1][0] - lbl[0][0] < 1.6 else [0] * len(lbl)
    for (v, c, _), oo in zip(lbl, o2):
        ax.annotate(f"{v:+.2f}", xy=(2, v + oo), xytext=(4, 0), textcoords="offset points",
                    color=c, fontsize=6.0, fontweight="semibold", va="center")
    ax.axhline(0, color="#b0b0b0", lw=.8, ls=(0, (4, 3)), zorder=2)
    ne = (d.ei == "excitatory").sum(); ni = (d.ei == "inhibitory").sum()
    ax.text(.03, .95, reg, transform=ax.transAxes,
            fontsize=7.4, fontweight="bold", va="top")
    ax.text(.03, .80, f"{ne} exc · {ni} inh", transform=ax.transAxes,
            fontsize=5.9, color="0.45", va="top")
    ax.set_ylim(-YCLIP - .4, YCLIP + .4); ax.set_xlim(-.25, 2.6)
    ax.set_xticks(x)
    ax.set_xticklabels([SN[s] for s in ST] if k // ncol == nrow - 1 else [], fontsize=6.8)
    ax.set_yticks([-4, -2, 0, 2, 4])
    if k % ncol == 0:
        ax.set_ylabel("log$_2$ from Wake", fontsize=6.6)
    else:
        ax.set_yticklabels([])
for k in range(len(panels), nrow * ncol):
    fig.add_subplot(gsc[k // ncol, k % ncol]).axis("off")
fig.text(.085, outer[2].get_position(fig).y1 + .006, "E   Every nucleus",
         ha="left", fontsize=8.6, fontweight="bold")

fig.text(.085, .972, "Brainstem excitatory and inhibitory neurons across Wake, NREM and REM",
         ha="left", fontsize=10, fontweight="bold")
png = FIG_DIR / "figS25_brainstem_ei_states.png"
pdf = FIG_DIR / "figS25_brainstem_ei_states.pdf"
fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
print(f"\nSaved: {png}\nSaved: {pdf}")

print(f"{len(m)} neurons with all three states | {m.subject_expt_probe.nunique()} insertions")
print(f"census: {dict(lab.ei.value_counts())}")
print(f"panels: {panels}")
print("\nmedian log2 REM ramp by nucleus (exc / inh):")
print(m.assign(rem=m.dR).groupby(["region", "ei"]).rem.agg(["size", "median"])
        .unstack("ei").round(2).to_string())
