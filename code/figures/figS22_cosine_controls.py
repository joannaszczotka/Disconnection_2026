"""
Fig S22 — cosine similarity controls (reviewer 3, point 7).

One composite, four panels -- one per objection -- to the
wake-template cosine analysis:

    a  peak cosine under shorter baseline windows (200 -> 100 -> 50 ms)
    b  the NREM-vs-REM tau contrast with its equivalence bound
    c  observed vs unit-identity shuffle, per state
    d  peak cosine per state, all trials vs trials matched across states

The within-state decay panel was cut (JS, 2026-10-28). It duplicated Fig 4's half-life
inset, and it was the one place in the manuscript printing a half-life NUMBER: the LMM
emmean, an arithmetic mean over per-row tau_ms. On a right-skewed distribution (wake
skew 1.8, max 324 ms) that exceeds the half-peak of the averaged curve Fig 4 plots --
69.0 vs 49.2 ms -- so the figure and its own inset disagreed by ~20 ms on wake. Fig 4's
inset is curve-derived and prints no number, so cutting this panel leaves exactly one
definition of half-life in the paper. Panel b survives: it reports DIFFERENCES against
the equivalence bound, not levels.

The phasic-trial panel was cut (JS, 2026-10-28): it was a two-mark null -- excluding
phasic-scored REM trials shifted the peak cosine by +0.011 against +0.015 expected from
the trial loss alone, i.e. no phasic-specific effect -- which belongs in the response
letter as a sentence rather than taking a sixth of the figure. drop_phasic is still
computed by the producer, so the number stays available.

Points are per-animal means; bars are median and IQR over cells. Every variant
reuses the same trials, so all comparisons are paired.

Harvested 2026-10-28 from notebooks/revision_reply/09_cosine_controls/
cosine_controls_R3_7.ipynb (single code cell). Changes on the way in: paths via
config instead of the notebook's hardcoded bootstrap, a cohort filter, and the
figure is saved rather than only shown.

Cohort: DISCO_COHORT via config.select_cohort. Run with DISCO_COHORT=standard.

Inputs:
  <psths>/cosine_r3_7_controls/peaks.csv   (code/controls/cosine_shuffle_baseline.py)
  data/r_stats/cosine/{lmm_contrasts,lmm_emmeans,cosine_summary}.csv
                                           (code/analysis/9_cosinesimilarity_lmm.R)

Outputs:
  figures/<artifact>/figS22_cosine_controls.{png,pdf}
"""
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import config as _cfg
from config import PSTH_DIR, R_STATS, PROCESSED, FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

# %% R3.7 — one composite: all three objections (self-contained)
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pathlib import Path
from scipy import stats

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom",
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.linewidth": 0.6, "figure.facecolor": "white",
})
STATES = ["W", "N", "R"]
SNAME  = {"W": "Wake", "N": "NREM", "R": "REM"}
SCOL   = {"W": "#1a1a1a", "N": "#3B6FA8", "R": "#C1121F"}
CHANCE, INK = "#9a9a9a", "#1a1a1a"
DROP_STIM = {"fast_isi_click", "omission"}

def _repo():
    p = Path.cwd()
    while not (p / "code" / "config.py").is_file() and p != p.parent:
        p = p.parent
    return p
REPO  = _repo()
import os as _os
PEAKS = Path(_os.environ.get("DISCO_COSCTRL_PEAKS",
                             Path(PSTH_DIR) / "cosine_r3_7_controls" / "peaks.csv"))
# Was REPO/"data"/"r_stats"/"cosine" -- hardcoded to the RAW tree, so panels B and C
# were drawn from raw LMM output while A, D and E were masked (found 2026-10-28, same
# class of bug as the hardcoded psths path in cosine_shuffle_baseline.py). R_STATS is
# already imported from config above and follows DISCO_ARTIFACT.
RS    = R_STATS / "cosine"

K = ["subject_expt_probe", "region", "stimulus", "state"]
if not PEAKS.exists():
    raise FileNotFoundError(
        f"Missing {PEAKS}. Build it with:\n"
        f"    python code/controls/cosine_shuffle_baseline.py")
d = pd.read_csv(PEAKS)
# Cohort is a READ-TIME filter (config.select_cohort / DISCO_COHORT). DROP_STIM below
# is kept as a SEPARATE guard: under DISCO_COHORT=extended the FAST_ISI animals are in
# the cohort, and their relabelled stimuli must still not enter a wake-template contrast.
_n0 = len(d)
d = _cfg.select_cohort(d)
print(f"[cohort] {_cfg.describe().splitlines()[0]}")
print(f"[cohort] peaks.csv {_n0:,} -> {len(d):,} rows "
      f"({'%d probes, %d subjects' % _cfg.cohort_counts(d)})")
d = d[~d.stimulus.isin(DROP_STIM)]
W = d.pivot_table(index=K, columns="variant", values="peak").reset_index()
W = W.merge(d.groupby(K).n_trials.median().rename("n_trials").reset_index(), on=K)

W["subject"] = W.subject_expt_probe.str.split("_").str[0]
NAN = W.subject.nunique()
_rng = np.random.default_rng(7)
def jit(n, w=.055): return _rng.uniform(-w, w, n)

con = pd.read_csv(RS / "lmm_contrasts.csv"); emm = pd.read_csv(RS / "lmm_emmeans.csv")
# the cells the decay model was fitted on, so objection 2 can show its data too
TAU = _cfg.select_cohort(pd.read_csv(RS / "cosine_summary.csv"))   # same filters as the LMM
TAU = TAU[(TAU.analysis_type == "within_state") & TAU.state.isin(STATES)
          & ~TAU.stimulus.isin(DROP_STIM)].copy()
TAU["subject"] = TAU.subject_expt_probe.str.split("_").str[0]
TAU_AN = TAU.groupby(["subject", "state"]).tau_ms.mean().unstack()
m2c = con[con.model == "m2_tau_within_state"].copy()
m2e = emm[emm.model == "m2_tau_within_state"].set_index("state")
# Bound = smallest WAKE contrast. "Smallest significant effect" is circular now that
# N-R is itself significant: it would test N-R against itself.
SESOI = float(m2c[m2c.contrast.str.startswith("W - ")].estimate.abs().min())
crit = m2c.df.map(lambda x: stats.t.ppf(.95, x))
m2c["lo90"], m2c["hi90"] = m2c.estimate - crit*m2c.SE, m2c.estimate + crit*m2c.SE
m2c["p_tost"] = [max(stats.t.sf((e+SESOI)/s, x), stats.t.cdf((e-SESOI)/s, x))
                 for e, s, x in zip(m2c.estimate, m2c.SE, m2c.df)]

fig = plt.figure(figsize=(180/25.4, 205/25.4))
# 2x2 one panel per objection (the decay-rate panel was cut, see docstring), plus a
# full-width fifth panel for the precedence control.
gs  = fig.add_gridspec(3, 2, hspace=.42, wspace=.30, height_ratios=[1, 1, .62],
                       left=.098, right=.975, top=.955, bottom=.065)

def _bare(ax):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)

# The three "Objection N" band headers were removed 2026-10-28: the panels carry the
# argument themselves and the bands cost a row of white space each.

# ══ objection 1 — baseline contamination ════════════════════════════════════

ax = fig.add_subplot(gs[0, 0])
VARS = [("base_100", "100 ms"), ("base_50", "50 ms"), ("base_none", "none")]
ax.axhline(0, color=INK, lw=.9, ls=(0, (4, 3)), zorder=2)
for j, (v, lab) in enumerate(VARS):
    for k, st in enumerate(STATES):
        s = W[W.state == st].dropna(subset=["observed", v]).copy()
        s["diff"] = s[v] - s.observed
        per_an = s.groupby("subject")["diff"].mean()          # one point per ANIMAL
        x = j + (k - 1) * .25
        ax.scatter(x + jit(len(per_an)), per_an.values, s=4.5, color=SCOL[st],
                   alpha=.42, linewidth=0, zorder=3)
        ax.plot([x, x], np.percentile(s["diff"], [25, 75]), color=SCOL[st],
                lw=1.3, alpha=.9, zorder=4)
        ax.scatter([x], [s["diff"].median()], s=24, color=SCOL[st], zorder=6,
                   edgecolor="white", linewidth=.6)
        # ALL THREE are labelled, base_none included. It used to be skipped as "not what
        # the reviewer asked about", but base_none is the one column that MOVES (+0.12 to
        # +0.19 against -0.003 to -0.017 for the two shortened windows), so leaving it as
        # the only unlabelled condition made the large shifts read as small ones. The
        # white bbox keeps the label legible where it falls inside the scatter cloud.
        ax.annotate(f"{s['diff'].median():+.3f}", (x, s["diff"].median()),
                    textcoords="offset points", xytext=(0, -11), ha="center",
                    fontsize=5.6, color=SCOL[st], zorder=7,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=.78))
ax.set_xticks(range(len(VARS))); ax.set_xticklabels([l for _, l in VARS], fontsize=7)
ax.set_xlabel("baseline window used instead of 200 ms", fontsize=7)
ax.set_ylabel("shift in peak cosine")
ax.set_title("A   Baseline window", loc="left",
             fontsize=8.4, fontweight="bold", pad=8)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=SCOL[s], ms=4.5, label=SNAME[s])
                   for s in STATES], frameon=False, fontsize=6.3, loc="upper left",
          handletextpad=.3, borderpad=.2); _bare(ax)

# ══ objection 2 — equivalence ═══════════════════════════════════════════════

ax = fig.add_subplot(gs[0, 1])
ax.axvspan(-SESOI, SESOI, color="#cfe0f0", alpha=.55, lw=0, zorder=1)
ax.axvline(0, color=INK, lw=.9, ls=(0, (4, 3)), zorder=2)
order = ["N - R", "W - N", "W - R"]
for i, ct in enumerate(order):
    r = m2c[m2c.contrast == ct].iloc[0]
    col = SCOL["R"] if ct == "N - R" else "0.35"
    a, b = ct.split(" - ")
    dv = (TAU_AN[a] - TAU_AN[b]).dropna()          # one paired difference per ANIMAL
    ax.scatter(dv.values, i + .30 + jit(len(dv), .085), s=6, color=col, alpha=.35,
               linewidth=0, zorder=3)
    ax.plot([r.lo90, r.hi90], [i, i], color=col, lw=1.5, zorder=4)
    ax.scatter([r.estimate], [i], s=30, color=col, zorder=6, edgecolor="white", linewidth=.7)
    # Show the TOST p, not the difference-from-zero p. The panel asks whether the
    # difference is SMALLER than the bound; p.value answers the opposite question, and
    # printing it under an "Equivalence bound" title inverted what the panel said.
    # W - N is the bound by construction, so its TOST p is exactly 0.5 -- a definition,
    # not a result, and it is labelled as such.
    lab = ("bound by definition" if ct == "W - N"
           else (r"$p_{TOST}$<0.001" if r.p_tost < .001 else rf"$p_{{TOST}}$={r.p_tost:.3f}"))
    ax.text(r.estimate, i - .30, f"{r.estimate:.1f}  {lab}",
            va="top", ha="center", fontsize=6.3, color=col)
ax.set_yticks(range(3)); ax.set_yticklabels(order, fontsize=7)
ax.set_ylim(-.6, 2.85); ax.set_xlim(-32, 92)   # no per-animal point clipped
ax.set_xlabel("difference in time to half-peak (ms), 90% CI", fontsize=7)
ax.set_title(f"B   Equivalence bound ±{SESOI:.0f} ms",
             loc="left", fontsize=8.4, fontweight="bold", pad=8); _bare(ax)

# ══ objection 3 — chance level ══════════════════════════════════════════════

ax = fig.add_subplot(gs[1, 0])
for i, st in enumerate(STATES):
    s = W[W.state == st].dropna(subset=["observed", "shuffle_units"])
    pa = s.groupby("subject")[["observed", "shuffle_units"]].mean()   # one row per ANIMAL
    xo, xs = i - .17, i + .17
    jo = jit(len(pa), .045)
    for (yo, ys), dx in zip(pa.values, jo):                       # pair each animal
        ax.plot([xo + dx, xs + dx], [yo, ys], color="0.55", lw=.35, alpha=.5, zorder=3)
    ax.scatter(xo + jo, pa.observed, s=8, color=SCOL[st], alpha=.75,
               linewidth=0, zorder=5)
    ax.scatter(xs + jo, pa.shuffle_units, s=8, color=CHANCE, alpha=.8,
               linewidth=0, zorder=5)
    for x, col, colour in ((xo, "observed", SCOL[st]), (xs, "shuffle_units", CHANCE)):
        q1, med, q3 = np.percentile(s[col].values, [25, 50, 75])
        ax.plot([x - .14, x + .14], [med, med], color=colour, lw=2.0, zorder=7,
                solid_capstyle="butt")
        ax.plot([x, x], [q1, q3], color=colour, lw=1.0, zorder=6)
    ax.text(i, 1.0, f"{s.observed.median()/s.shuffle_units.median():.1f}×", ha="center",
            va="bottom", fontsize=6.8, color=SCOL[st], fontweight="bold")
ax.set_xticks(range(3)); ax.set_xticklabels([SNAME[s] for s in STATES])
ax.set_ylabel("peak cosine to wake template"); ax.set_ylim(-.02, 1.06)
ax.set_title(f"C   Observed vs shuffle ({NAN} animals)", loc="left", fontsize=8.4, fontweight="bold", pad=8)
# Anchored below y=1.0, where the per-state "N.N x" labels sit, so the two stop
# colliding: the data tops out near 0.68, leaving this band free.
ax.legend(handles=[Line2D([], [], marker="o", ls="", color="0.3", ms=3.6, label="observed"),
                   Line2D([], [], marker="o", ls="", color=CHANCE, ms=3.6,
                          label="unit-identity shuffle")],
          frameon=False, fontsize=6.3, loc="upper left", bbox_to_anchor=(0, .94),
          handlelength=1.1, handletextpad=.4, borderpad=.2); _bare(ax)

ax = fig.add_subplot(gs[1, 1])
# Panel F used to plot chance against trial count. That showed the MECHANISM (a curve
# averaged over fewer trials is noisier, so its peak-over-time sits higher) but invited
# the reading that REM's low cosine is itself a trial-count artefact. The direct test is
# better: resubsample every state to a common MATCH_N trials and compare the margin
# (observed - chance), which is the trial-count-immune statistic — both terms inflate
# together, so their difference does not. The mechanism moves to the caption.
Wm = W.dropna(subset=["observed", "shuffle_units", "match_trials", "match_shuffle"]).copy()
# Plot RAW peak cosine, not the margin over chance (JS, 2026-10-28). Margin exists to
# correct the trial-count bias -- a curve averaged over fewer trials is noisier, so its
# peak-over-time sits higher, and REM averages ~11 trials against wake's ~92. But
# MATCHING already removes that: at n=10 the chance levels converge to 0.131/0.124/0.128
# (spread 0.007) from 0.096/0.085/0.114 unmatched, so there is nothing left to subtract.
# Raw cosine is directly interpretable and shares panel E's units.
Wm["margin_raw"]     = Wm.observed
Wm["margin_matched"] = Wm.match_trials
MN = int(Wm.attrs.get("match_n", 10))
for i, st in enumerate(STATES):
    s = Wm[Wm.state == st]
    pa = s.groupby("subject")[["margin_raw", "margin_matched", "match_shuffle"]].mean()
    xo, xs = i - .17, i + .17
    jo = jit(len(pa), .045)
    for (yr, ym, _c), dx in zip(pa.values, jo):
        ax.plot([xo + dx, xs + dx], [yr, ym], color="0.55", lw=.35, alpha=.5, zorder=3)
    ax.scatter(xo + jo, pa.margin_raw,     s=8, color=SCOL[st], alpha=.75, linewidth=0, zorder=5)
    ax.scatter(xs + jo, pa.margin_matched, s=8, facecolors="none", edgecolors=SCOL[st],
               linewidths=.6, alpha=.9, zorder=5)
    for x, col in ((xo, "margin_raw"), (xs, "margin_matched")):
        q1, med, q3 = np.percentile(s[col].values, [25, 50, 75])
        ax.plot([x - .14, x + .14], [med, med], color=SCOL[st], lw=2.0, zorder=7,
                solid_capstyle="butt")
        ax.plot([x, x], [q1, q3], color=SCOL[st], lw=1.0, zorder=6)
    # The matched chance level was drawn here as a faint floor bar. Removed (JS,
    # 2026-10-28): it only sat under the matched position, which read lopsided, and the
    # panel is about whether the MARGIN moves. Chance is already subtracted out of every
    # value plotted; its rise under matching belongs in the caption, not as a third mark.
# No zero line here: it marked chance back when this panel plotted the margin, and on a
# raw-cosine axis it means nothing -- it was also running straight through the legend.
ax.set_xticks(range(3)); ax.set_xticklabels([SNAME[s] for s in STATES])
ax.set_ylabel("peak cosine to wake template")
ax.set_ylim(bottom=min(-0.02, ax.get_ylim()[0]))
ax.set_title(f"D   Peak cosine at matched trial count (n = {MN})", loc="left",
             fontsize=8.4, fontweight="bold", pad=8)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color="0.3", ms=3.6, label="all trials"),
                   Line2D([], [], marker="o", ls="", mfc="none", mec="0.3", ms=3.6,
                          label=f"matched to {MN} trials")],
          frameon=False, fontsize=6.3, loc="lower left", handlelength=1.1,
          handletextpad=.4, borderpad=.2); _bare(ax)

# paired tests on the matched margin, printed so the caption can quote them
_piv = Wm.pivot_table(index=["subject_expt_probe", "region", "stimulus"],
                      columns="state", values="margin_matched")
for _a, _b in (("W", "R"), ("N", "R"), ("W", "N")):
    _d = _piv[[_a, _b]].dropna()
    if len(_d) > 5:
        _p = stats.wilcoxon(_d[_a], _d[_b]).pvalue
        print(f"  matched peak cosine {_a} vs {_b}: n={len(_d)} "
              f"median diff {np.median(_d[_a]-_d[_b]):+.3f}  p={_p:.2e}")

# ══ objection 5 — does the response predict WHEN the OFF period arrives? ════
# Fig. S20 shows a later OFF period goes with a longer-lived evoked pattern. Two causal
# accounts predict that: the OFF period truncates the response, or the trial was already
# weak and that produced both. They differ only BEFORE the OFF, so this panel correlates
# the peak cosine over 0-80 ms -- a window closing >= 20 ms before the OFF -- against the
# latency of that trial's own OFF period. A pre-existing weakness would show here.
gsE = gs[2, :].subgridspec(1, 2, width_ratios=[1.0, 1.42], wspace=.42)

# E-left: what the analysis does. Schematic, not data -- a single NREM trial's population
# firing with its OFF period, the 0-80 ms measurement window, and the arrow running back
# from the OFF to what preceded it.
axd = fig.add_subplot(gsE[0])
_t = np.arange(-90., 300., 1.)
_y = 1.0 + 2.25*np.exp(-((_t - 48.)**2)/(2*26.**2))*(_t > 0) \
     + .055*np.sin(_t/7.3) + .035*np.cos(_t/2.9)
_ON, _OFFEND = 106., 196.
_m = (_t >= _ON) & (_t < _OFFEND)
_y[_m] = .045 + .02*np.sin(_t[_m]/4.)
_y[_t >= _OFFEND] = 1.05 + .33*np.exp(-(_t[_t >= _OFFEND] - _OFFEND)/45.) \
                    + .05*np.sin(_t[_t >= _OFFEND]/6.1)
axd.axvspan(_ON, _OFFEND, color="#7f8a93", alpha=.16, lw=0, zorder=0)
axd.axvspan(0, 80, color=SCOL["N"], alpha=.13, lw=0, zorder=0)
axd.plot(_t, _y, color=INK, lw=1.1, zorder=4, solid_joinstyle="round")
axd.plot([0], [-.16], marker="^", ms=4.5, color="#B91C1C", clip_on=False, zorder=6)
axd.annotate("", xy=(40., 3.42), xytext=(_ON + 1., 3.42),
             arrowprops=dict(arrowstyle="-|>", color=SCOL["N"], lw=1.2,
                             shrinkA=0, shrinkB=0,
                             connectionstyle="arc3,rad=.22"), zorder=6)
axd.text(40., .26, "0\u201380 ms", color=SCOL["N"], fontsize=6.4, ha="center", va="bottom")
axd.text((_ON + _OFFEND)/2, 1.28, "OFF", color="#7f8a93", fontsize=6.6,
         ha="center", va="bottom")
axd.set_xlim(-90, 296); axd.set_ylim(-.05, 3.85); axd.set_xticks([0, 100, 200])
axd.set_yticks([]); axd.set_xlabel("time from stimulus (ms)", fontsize=7.2)
axd.set_ylabel("population firing", fontsize=7.2)
axd.tick_params(labelsize=6.8)
_bare(axd)

ax = fig.add_subplot(gsE[1])
PRE = pd.read_csv(R_STATS / "off_qf" / "off_lmm" / "inputs" / "precedence"
                  / "peak_cosine_pre_off.csv")
PRE = _cfg.select_cohort(PRE)
PRE = PRE[(~PRE.ongoing_at_stim.astype(bool)) & (PRE.off_onset_ms >= 100)]
PROWS = [("peak_cos_wake", "wake template"), ("peak_cos_within", "within-state")]
ax.axvline(0, color=INK, lw=.9, zorder=4)
_pn = []
for i, (col, lab) in enumerate(PROWS):
    g = PRE.dropna(subset=[col]).groupby("subject").filter(lambda z: len(z) >= 25)
    r = (g.groupby("subject")
           .apply(lambda z: stats.spearmanr(z[col], z.off_onset_ms)[0]).dropna())
    _pn.append(len(r))
    y = len(PROWS) - 1 - i
    ax.scatter(r.values, y + jit(len(r), .085), s=9, color=SCOL["N"],
               alpha=.75, linewidth=0, zorder=5)
    q1, med, q3 = np.percentile(r.values, [25, 50, 75])
    ax.plot([q1, q3], [y - .26, y - .26], color=SCOL["N"], lw=1.3, zorder=6)
    ax.plot([med, med], [y - .36, y + .36], color=SCOL["N"], lw=2.2, zorder=7)
ax.set_yticks(range(len(PROWS))[::-1]); ax.set_yticklabels([l for _, l in PROWS])
ax.set_ylim(-.7, len(PROWS) - .3); ax.set_xlim(-.62, .62)
ax.set_xlabel("Spearman correlation of peak cosine (0\u201380 ms) with OFF period latency")
axd.set_title("E   Response before the OFF period vs its latency",
              loc="left", fontsize=8.4, fontweight="bold", pad=8)
_bare(ax)

png = FIG_DIR / "figS22_cosine_controls.png"
pdf = FIG_DIR / "figS22_cosine_controls.pdf"
fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
print(f"\nSaved: {png}\nSaved: {pdf}")
