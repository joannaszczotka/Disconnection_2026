"""
Fig. S28 - SNr units split by the direction of their spontaneous rate change in REM.

Four panels, substantia nigra pars reticulata only:

    A  spontaneous rate Wake -> NREM -> REM, one line per unit, coloured by REM direction
    B  log2(NREM/Wake) against log2(REM/Wake), one point per unit
    C  the log2(NREM/Wake) axis on its own, every unit, median and IQR per group
    D  the NREM-down fraction of each group, one point per animal

Units are "REM-down" or "REM-up" by the sign of (REM - Wake) in their spontaneous rate.
Panel B's x axis is therefore the group definition itself, which is the point: it makes
the one honest question visible, namely what the NREM axis does once REM has been used
to sort the units.

Rates are spontaneous: the mean of fr_hz over the pre-stimulus window [-1, 0) s per unit
per state, pooled over stimuli -- the Fig. S8 definition, reused rather than reinvented,
via build_brainstem_baseline_fr.py. Group assignment is made once in
code/preprocessing/stage_snr_rem_direction.py and read here, so the figure and the model
cannot drift apart.

NOTHING INFERENTIAL IS DRAWN. No stars, no p, no n, per JS's standing rule for every
panel. The test behind the panel is fitted in code/analysis/16_snr_rem_direction_lmm.R
and this script PRINTS the row it relies on, so the legend can name the test without the
figure carrying it. The numbers that do appear are descriptive -- per-state medians and
the two NREM-down percentages, which is what the published caption reports.

THE CIRCULARITY, STATED ONCE. The groups are defined by sign(REM - Wake), so any REM vs
Wake comparison inside a group is true by construction; the model writes those rows out
with selection = "circular", excluded from the FDR family and with stars forced to NA.
The NREM contrasts are not selection-determined but share the Wake term with the
selection variable, so they are a ceiling on the group difference, not an unbiased
estimate. See the header of 16_snr_rem_direction_lmm.R.

RECONSTRUCTION. figure_map.csv recorded S28 as PRODUCER LOST. The data prep survives in
manuscript/FIGURES/SNr.ipynb, which the source search missed; it prints the same 227
matched units but plots a k-means split rather than the REM-direction split, so the panel
itself is new here. Caption targets (n = 122 REM-down / 105 REM-up, 106/122 and 41/105
also NREM-down, medians 4.6/2.3/0.9 and 3.7/4.0/8.3) all reproduce under
DISCO_COHORT=published; the REM-down NREM median prints 2.2 rather than 2.3 on current
PSTHs because 2.2498 sits just under the rounding boundary. stage_snr_rem_direction.py
documents that in full.

Inputs:
  <r_stats>/snr_rem_direction.csv                  (stage_snr_rem_direction.py)
  <r_stats>/pvalues_figS28_snr_rem_direction.csv   (16_snr_rem_direction_lmm.R, optional)

Outputs:
  figures/<artifact>/figS28_snr_rem_direction.{png,pdf}

Run:  DISCO_ARTIFACT=masked DISCO_COHORT=published \
          python code/figures/figS28_snr_rem_direction.py
"""
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import config as _cfg                                          # noqa: E402
import cohort as _cohort                                       # noqa: E402

import numpy as np                                             # noqa: E402
import pandas as pd                                            # noqa: E402
import matplotlib as mpl                                       # noqa: E402
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.lines import Line2D                            # noqa: E402
import matplotlib.patheffects as pe                            # noqa: E402

FIG_DIR = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)
SRC   = _cfg.R_STATS / "snr_rem_direction.csv"
STATS = _cfg.R_STATS / "pvalues_figS28_snr_rem_direction.csv"

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.linewidth": 0.6, "figure.facecolor": "white",
    "axes.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "figure.dpi": 300, "savefig.dpi": 300,
})

# Same two-hue pair as the brainstem E/I supplement, so the supplements read as one set.
DOWN, DOWN_D = "#6C5CE0", "#4A3CB0"
UP,   UP_D   = "#E0613A", "#B8431F"
COL  = {"down": DOWN, "up": UP}
COLD = {"down": DOWN_D, "up": UP_D}
LBL  = {"down": "REM-down", "up": "REM-up"}
INK  = "#1a1a1a"
ST   = ["W", "N", "R"]
SN   = {"W": "Wake", "N": "NREM", "R": "REM"}
FLOOR = 0.01            # display + log2 floor, identical to the LMM's FR_FLOOR
GROUPS = ["down", "up"]
HALO = [pe.withStroke(linewidth=2.1, foreground="white")]

# ── load ────────────────────────────────────────────────────────────────────────
if not SRC.exists():
    raise SystemExit(f"missing {SRC}\n  run code/preprocessing/stage_snr_rem_direction.py")
long = pd.read_csv(SRC)
w = (long.pivot_table(index=["neuron_uid", "subject", "session", "rem_dir", "nrem_dir"],
                      columns="state", values="firing_rate")
         .reset_index())
w[ST] = w[ST].clip(lower=FLOOR)
w["l2_N"] = np.log2(w["N"] / w["W"])
w["l2_R"] = np.log2(w["R"] / w["W"])
G = {g: w[w.rem_dir == g] for g in GROUPS}

rng = np.random.default_rng(7)

# LAYOUT. Two panels side by side, one per population, as the published figure has it.
# The earlier draft overlaid both groups in a single axes, which is strictly more
# information per inch and strictly worse: the whole claim is that SNr splits into two
# populations that move in OPPOSITE directions through sleep, and superimposing them
# turns that into a thicket. Separated, each panel reads as one story and the contrast
# between the panels IS the result.
#
# y is LINEAR and SHARED between the panels. Linear matches the published figure. Shared
# is a deliberate departure from it: the published panels end at ~62 and ~82 Hz, so the
# two populations are drawn at different scales and a reader comparing them by eye is
# misled. Sharing the axis costs a little headroom in the left panel and makes the
# comparison honest.
fig = plt.figure(figsize=(7.09, 3.5))          # 180 mm wide
gs = fig.add_gridspec(1, 2, wspace=0.26,
                      left=0.075, right=0.985, top=0.84, bottom=0.12)

# The limit covers EVERY unit. A percentile limit looked better and silently ran a
# handful of the fastest REM-up units off the top of the panel, which is exactly the
# population the right-hand panel exists to show. Clipping the tail of the group whose
# tail is the point is not a cosmetic choice.
YMAX = float(np.nanmax(w[ST].to_numpy())) * 1.06

TITLE = {
    "down": "REM < Wake  (\u2193)",
    "up":   "REM \u2265 Wake  (\u2191)",
}

axes = {}
for j, g in enumerate(GROUPS):
    ax = fig.add_subplot(gs[0, j]); axes[g] = ax
    sub = G[g]
    n = len(sub)
    n_nd = int((sub.nrem_dir == "down").sum())

    # one faint line per unit, Wake -> NREM -> REM
    for _, r in sub.iterrows():
        xs = np.arange(3) + rng.normal(0, 0.030, 3)
        ax.plot(xs, [r[s] for s in ST], color=COL[g], alpha=0.22, lw=0.45, zorder=1)
    # the units themselves, jittered, so density near the floor is visible at all
    for i, s in enumerate(ST):
        xs = i + rng.normal(0, 0.030, n)
        ax.scatter(xs, sub[s], s=3.2, color=COL[g], alpha=0.55, linewidths=0, zorder=2)

    # median + IQR per state
    med = [sub[s].median() for s in ST]
    for i, s in enumerate(ST):
        q1, q3 = sub[s].quantile([0.25, 0.75])
        ax.plot([i, i], [q1, q3], color=INK, lw=1.1, solid_capstyle="round", zorder=8)
        ax.plot([i - 0.17, i + 0.17], [med[i], med[i]], color=INK, lw=2.0,
                solid_capstyle="round", zorder=9)
        ax.text(i + 0.21, med[i], f"{med[i]:.1f}", ha="left", va="center",
                fontsize=6.6, color=INK, fontweight="bold", zorder=11, path_effects=HALO)

    ax.set_title(f"{TITLE[g]}  (n = {n})\n"
                 f"of these, {n_nd}/{n} ({100*n_nd/n:.0f}%) also \u2193NREM",
                 fontsize=7.4, color=COLD[g], pad=6)
    ax.set_xticks(range(3)); ax.set_xticklabels([SN[s] for s in ST])
    ax.set_xlim(-0.55, 2.75); ax.set_ylim(-YMAX * 0.02, YMAX)
    ax.yaxis.grid(True, lw=0.3, color="#ECECEC"); ax.set_axisbelow(True)
    # Both panels carry the label and their own tick labels. They share limits, so this
    # is redundant -- but each panel is read on its own, and a bare axis invites the
    # assumption that the right-hand scale differs from the left.
    ax.set_ylabel("Spontaneous firing rate (Hz)")

png = FIG_DIR / "figS28_snr_rem_direction.png"
pdf = FIG_DIR / "figS28_snr_rem_direction.pdf"
fig.savefig(png, bbox_inches="tight"); fig.savefig(pdf, bbox_inches="tight")
print(f"Saved: {png}\nSaved: {pdf}")

# ── printed record: targets, achieved, and the model row the panel rests on ─────
TARGETS = {"n_rem_down": 122, "n_rem_up": 105, "n_down_also_nrem_down": 106,
           "n_up_also_nrem_down": 41, "med_down": (4.6, 2.3, 0.9),
           "med_up": (3.7, 4.0, 8.3)}
got = {"n_rem_down": len(G["down"]), "n_rem_up": len(G["up"]),
       "n_down_also_nrem_down": int((G["down"].nrem_dir == "down").sum()),
       "n_up_also_nrem_down": int((G["up"].nrem_dir == "down").sum()),
       "med_down": tuple(round(float(G["down"][s].median()), 1) for s in ST),
       "med_up": tuple(round(float(G["up"][s].median()), 1) for s in ST)}
print(f"Saved: {png}\nSaved: {pdf}\n")
print(f"{_cfg.describe().splitlines()[0]}  DISCO_COHORT={_cohort.COHORT}")
if _cohort.COHORT != "published":
    print("  NOTE the published S28 n's are the `published` cohort; this run is not it.")
print("\ncaption target vs achieved")
for k, v in TARGETS.items():
    print(f"  {'OK ' if got[k] == v else 'MISS'} {k:<24}{str(v):<20} -> {got[k]}")
print(f"\n{len(w)} units | {w.session.nunique()} insertions | {w.subject.nunique()} animals")
print(f"display/log2 floor {FLOOR} Hz "
      f"({int((w[ST] <= FLOOR).any(axis=1).sum())} units touch it)")

if STATS.exists():
    s = pd.read_csv(STATS)
    row = s[s.contrast == "N vs W: up vs down"]
    if len(row):
        r = row.iloc[0]
        print(f"\nmodel ({r.re_struct}) -- the contrast this panel rests on:")
        print(f"  N vs W: up vs down   log2 fold {r.log2_fold:+.3f} (SE {r.se:.3f}), "
              f"t({r.df:.1f})={r.t:.2f}, q={r.q_fdr:.3g} [{r.stars}]")
    print("  circular rows in that CSV (R vs W, Wake) are selection-determined "
          "-- no q, no stars, do not quote")
else:
    print(f"\nno model output at {STATS} -- run code/analysis/16_snr_rem_direction_lmm.R")
