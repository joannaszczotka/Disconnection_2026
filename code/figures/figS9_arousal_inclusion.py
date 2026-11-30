#!/usr/bin/env python
"""Fig S9 -- the arousal-INCLUSION panels (Reviewer 1, pt 5), harvested from fig. R6.

The reviewer objects that the published analyses define their dataset by the trial
OUTCOME: arousing trials are excluded, and arousal is far commoner in NREM than in REM,
so the two states are not selected the same way. Five panels answer it.

  A  pooled change from wake by region, all modalities      } the EXISTING fig S9,
  B  the same regions with "Arousal from NREM" overlaid     } drawn in place, unchanged
  C  the selection asymmetry itself: arousal rate by state, per animal
  D  responder fractions by anatomical family, arousal EXCLUDED vs INCLUDED
  E  within-state cosine time courses, arousal EXCLUDED vs INCLUDED
  F  the joint model: arousal as a covariate instead of an exclusion (forest plot)
  G  response truncation by an evoked OFF, arousing vs non-arousing, across pre-stimulus
     OFF occupancy and modality

ATTACHED, NOT REPLACING (JS, 2026-11-27). The arousal-inclusion panels extend the
existing all-modalities supplement rather than superseding it, so this producer draws
both: A and B come from figS6_S7_S9_modality_supplements, whose functions take a target
`ax`, and C-G are harvested from fig. R6. figS6_S7_S9 still writes its own standalone
panelsAB_all_modalities_arousal.{png,pdf}; this one writes the combined figure.

THE STATISTICS ARE READ, NOT FITTED. Panels D and E originally fitted statsmodels GEEs
inside the figure cell. Every other inferential number in this manuscript comes from
code/analysis/*.R into data/r_stats/ and is rendered into a table; fig 5's dose panel
states the rule outright, and a model fitted at draw time sits in no FDR family and no
table. Both models are now 19_arousal_inclusion_glmm.R and this figure reads
arousal_inclusion.csv.

GEE -> GLMM, and what moved. 1_arousal_glmm.R line 2 records that table S2's arousal
analysis was already migrated from GEE to a binomial GLMM; nothing in code/analysis/ fits
a GEE any more, and keeping one here would print marginal odds ratios beside the
subject-specific ones in tables S2 and S11. No CONCLUSION changed. Two reported
statements did:
  * the arousal term in D went from OR 0.95, p = 0.49 (GEE) to OR 0.91, p = 8e-8 (GLMM),
    so it can no longer be described as null -- the argument now rests on the state
    effect being ~5x larger, which is the harder version to attack;
  * pre-stimulus OFF occupancy in E went from OR 1.36, p = 0.007 to OR 0.94, p = 0.52.
    That term is NOT annotated on the panel: its estimate runs 1.36 / 1.06 / 0.94 / 0.26
    across the four specifications tried, i.e. it inverts with the definition of
    truncation, which is the signature of the per-trial-threshold detectability bias
    rather than of biology. It stays in the model as a control; it is not a finding.

AND THE n IN E WAS WRONG BEFORE. off_causal/per_trial.csv is one row per PROBE per trial,
so the 42,217 "NREM trials" in the response letter counted the same trial up to six times.
The export collapses to 13,214 trials, consistent with the 13,456 fig. S1 reports for the
same schedule. Panel E bins the SAME collapsed file the model was fitted on, so the
picture and the odds ratio cannot disagree.

PANEL B IS KEPT AS DRAWN (JS, 2026-11-27), AND HERE IS WHAT IT DOES. In the "included"
analysis a neuron counts as a responder if it passed the test on arousing OR on
non-arousing trials -- two separate detections, OR-ed at read time by base_state +
.any(). Those are two chances to pass, and the chances are not equal between states:
all 28 animals have arousal-from-NREM rows, but only 6 of 26 have arousal-from-REM. So
the union adds +13.8 points to NREM and +2.0 to REM, and the NREM-REM gap WIDENS from
32 to 44 points -- in every anatomical family, not just cortex. The panel's fractions are
factual; what must not be claimed from them is that the gap surviving is evidence, since
unequal opportunity alone would do that. The legend states the scoring rule, and the
response text carries the matched comparison (non-arousing NREM 64% vs REM 32%; arousing
62% vs 19%), which makes the same point without the loophole.

VARIANT, AND WHERE THIS WRITES. DISCO_VARIANT must be "arousal" -- that is what keeps the
arousal-state rows and sets the `arousal` flag (config.select_trials), and it is set
BELOW BEFORE config is imported, because setting it afterwards is a no-op (the notebook
cell could silently run `main` and produce a constant arousal term with p = nan). The
variant also REDIRECTS config.FIG_DIR to figures/arousal/artifact_<x>. This is a
manuscript figure, so it is written to the MAIN figures directory, resolved explicitly.

COHORT. select_cohort is applied wherever the frame carries a session key. The notebook
applied it to panel D only, so A, B, C and E were drawn over the 31-animal superset.

Inputs:
  <processed>/df_trials.parquet
  <processed>/df_responders.parquet
  <processed>/cosine_curves/cosine_hybrid/{cosine_curves,time_grid}.csv
  <r_stats>/arousal_inclusion_truncation.csv   (export_arousal_inclusion.py)
  <r_stats>/arousal_inclusion.csv              (19_arousal_inclusion_glmm.R)

Outputs:
  figures/<artifact>/figS9_arousal_inclusion.{png,pdf}

RUN
    DISCO_ARTIFACT=masked DISCO_COHORT=standard \
        python code/preprocessing/export_arousal_inclusion.py
    DISCO_ARTIFACT=masked DISCO_COHORT=standard DISCO_VARIANT=arousal \
        Rscript code/analysis/19_arousal_inclusion_glmm.R
    DISCO_ARTIFACT=masked DISCO_COHORT=standard \
        python code/figures/figS9_arousal_inclusion.py

PROVENANCE. Harvested 2026-11-27 from cell 18 ("R1.5 composite v2") of
notebooks/revision_reply/03_arousal/arousal_inclusion_comparison.ipynb.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("DISCO_VARIANT", "arousal")     # BEFORE config; see above
os.environ.setdefault("DISCO_COHORT", "standard")

import numpy as np                                                     # noqa: E402
import pandas as pd                                                    # noqa: E402
import matplotlib as mpl                                               # noqa: E402
mpl.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "code"))
sys.path.insert(0, str(_REPO / "code" / "figures"))
import config as CFG                                                   # noqa: E402
import cohort as COH                                                   # noqa: E402
import fig2_brainwide_responders_glmm as F2                             # noqa: E402
from fig2_brainwide_responders_glmm import PANEL_DEFS                  # noqa: E402
# The EXISTING fig S9 -- pooled change-from-wake (A) and the arousal overlay (B) -- is
# drawn by this module's own functions, both of which take a target `ax`. Importing is
# safe: its main() is guarded by __main__. Attaching rather than replacing was JS's call
# (2026-11-27): the arousal-inclusion panels extend the existing supplement, they do not
# supersede it.
import figS6_S7_S9_modality_supplements as S9OLD                       # noqa: E402

assert CFG.VARIANT == "arousal", f"DISCO_VARIANT is {CFG.VARIANT!r}, not 'arousal'"

PROC = Path(CFG.PROCESSED)
R_STATS = Path(CFG.R_STATS)

# The variant redirects FIG_DIR to figures/<variant>/artifact_<x>. This is a manuscript
# figure, so strip the variant segment and write where the other supplements live.
_fd = Path(CFG.FIG_DIR)
FIG_DIR = (_fd.parent.parent / _fd.name) if _fd.parent.name == CFG.VARIANT else _fd
FIG_DIR.mkdir(parents=True, exist_ok=True)
print(f"[paths] figures -> {FIG_DIR}")
print(f"[paths] stats   -> {R_STATS}")
# A and B need the MAIN variant's r_stats: session_counts_all.csv and
# pvalues_all_neuron.csv live in data/r_stats/artifact_<x>, while the arousal variant
# redirects R_STATS to data/r_stats/arousal/artifact_<x>. fig2 binds R_STATS at IMPORT
# (`from config import R_STATS as R_STATS_DIR`), so without this panel A silently draws
# nothing -- "all: session_counts not found, skipping" and a blank axis.
MAIN_R_STATS = (R_STATS.parent.parent / R_STATS.name
                if R_STATS.parent.name == CFG.VARIANT else R_STATS)
print(f"[paths] stats (main variant, for A/B) -> {MAIN_R_STATS}")

STATS = pd.read_csv(R_STATS / "arousal_inclusion.csv")
print(f"[stats] {len(STATS)} rows (variant={STATS.variant.iloc[0]}, "
      f"artifact={STATS.artifact.iloc[0]}, cohort={STATS.cohort.iloc[0]})")


def stat(model_prefix, term):
    """One term's OR / CI / p from the GLMM CSV. Raises if absent -- a panel that quietly
    drew nothing where a number belongs is worse than one that fails."""
    m = STATS[STATS.model.str.startswith(model_prefix) & (STATS.term == term)]
    if len(m) != 1:
        raise KeyError(f"{model_prefix!r}/{term!r}: {len(m)} rows in arousal_inclusion.csv")
    r = m.iloc[0]
    return float(r.OR), float(r.OR_low), float(r.OR_high), float(r.p)


def ptxt(p):
    return "p < 1e-10" if p < 1e-10 else f"p = {p:.2g}"


FAM = {fam: list(regs) for fam, regs in PANEL_DEFS}
FAM_ORDER = ["Cortex", "Thalamus", "Hippocampus", "Basal ganglia", "Brainstem"]
famof = {rg: f for f, l in FAM.items() for rg in l}
STATES = ["W", "N", "R"]
SC = {"W": "#6a6a6a", "N": "#3B6EA5", "R": "#C1121F"}
SNAME = {"W": "Wake", "N": "NREM", "R": "REM"}
AR_C, NO_C, INK = "#E67E22", "#3B6EA5", "#1a1a1a"
MM = 1 / 25.4
rng = np.random.default_rng(0)

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.linewidth": .6, "figure.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False})


def base_state(s):
    return pd.Series(s).replace({"Arousal from N": "N", "Arousal from R": "R"}).values


def cohort_filter(df, tag):
    """select_cohort where a session key exists, else filter on subject names."""
    n0 = len(df)
    if "subject_expt_probe" in df.columns:
        out = CFG.select_cohort(df, session_col="subject_expt_probe")
    else:
        keep = set(COH.SUBJECTS) - set(COH.EXCLUDED)
        col = "subject" if "subject" in df.columns else "animal"
        out = df[df[col].astype(str).isin(keep)]
        print(f"  [cohort] {tag}: no session key, filtered on {col}")
    col = "subject" if "subject" in out.columns else "animal"
    print(f"  [cohort] {tag:<22} {n0:,} -> {len(out):,} rows, "
          f"{out[col].nunique()} animals")
    return out.copy()


# ONE FIGURE, SEVEN PANELS. A and B are the existing S9; C-G are the arousal-inclusion
# panels harvested from fig. R6. The width is the EXISTING figure's 14.5 in, not the
# notebook composite's 180 mm, so A and B are drawn at the proportions they were designed
# for; the five new panels spread across that width instead.
# PANEL FONT SCALE. C-G were sized for the notebook composite's 180 mm canvas; this
# figure is the existing S9's 14.5 in (368 mm) wide, so every explicit point size in them
# renders at roughly half its intended relative size. Matplotlib font sizes are absolute
# points, so widening the canvas does not scale them -- they have to be scaled here.
# 368/180 = 2.04; 1.95 leaves a little headroom against the panel titles.
FS = 1.95


def fs(x):
    return round(x * FS, 1)


def lab(ax, L):
    """Panel letter. 11 pt was the notebook composite's size on a 180 mm canvas; on this
    14.5 in plate it reads as a footnote, so it scales with everything else."""
    p = ax.get_position()
    fig.text(max(.008, p.x0 - .042), p.y1 + .014, L,
             fontsize=fs(11), fontweight="bold", va="bottom", ha="left")


F2.setup_style()
mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(14.5, 19.4))
G = fig.add_gridspec(5, 6, height_ratios=[1.00, 1.00, .95, .90, 1.00],
                     hspace=.95, wspace=1.05,
                     left=.075, right=.975, top=.965, bottom=.040)

# ── A, B · the existing fig S9, drawn in place ──────────────────────────────────────────
print("\nA, B · existing S9 (pooled change from wake; arousal overlay)")
_keep_rs = F2.R_STATS_DIR
F2.R_STATS_DIR = MAIN_R_STATS
try:
    _dfold = S9OLD.load()
    _axA = fig.add_subplot(G[0, 0:6])
    if F2.make_change_from_wake_plot("all", "All modalities", ax=_axA,
                                     title=False) is None:
        raise RuntimeError(
            f"make_change_from_wake_plot found nothing in {MAIN_R_STATS}; panel A would "
            f"be blank. Expected session_counts_all.csv and pvalues_all_neuron.csv there.")
finally:
    F2.R_STATS_DIR = _keep_rs
lab(_axA, "A")
_axB = fig.add_subplot(G[1, 0:6])
S9OLD.plot_arousal_overlay(S9OLD.arousal_change_from_wake(_dfold), _axB)
# plot_arousal_overlay puts its key inside the axes, where on this canvas it lands on the
# left-hand (most suppressed) regions. Move it below the axes, horizontally, so it cannot
# cover data at either end.
_lg = _axB.get_legend()
if _lg is not None:
    _h, _l = _axB.get_legend_handles_labels()
    _lg.remove()
    # BELOW the x-axis label, measured. -0.16 was a guess and landed ON the label
    # ("Brain regions (most -> least suppressed in REM)"). Render first, read where the
    # label actually ends, then put the legend under it.
    fig.canvas.draw()
    _r0 = fig.canvas.get_renderer()
    _xl = _axB.xaxis.label.get_window_extent(renderer=_r0)
    _ab = _axB.get_window_extent(renderer=_r0)
    _drop = (_ab.y0 - _xl.y0) / _ab.height + 0.10      # label depth, in axes fractions
    _axB.legend(_h, _l, loc="upper center", bbox_to_anchor=(0.5, -_drop), ncol=len(_l),
                frameon=False, fontsize=fs(6.6))
    print(f"  B legend placed {_drop:.2f} axes-heights below the axis (label-aware)")
lab(_axB, "B")


# ── A · selection asymmetry ─────────────────────────────────────────────────────────────
print("\nA · selection asymmetry")
ax = fig.add_subplot(G[2, 0:2])
t = cohort_filter(pd.read_parquet(PROC / "df_trials.parquet"), "df_trials")
# THE THREE REPORTED MODALITIES ONLY (JS, 2026-11-30). df_trials also carries movie
# (533 NREM trials, 10.3% arousing) and usv (101, 20.8%), neither of which belongs to the
# click/flash/puff design the manuscript describes. Pooling all five pulled this panel to
# 27% / 4% while the text reported 28% -- that gap WAS the discrepancy between the figure,
# the manuscript and the response letter. Restricted, per-animal means are 28.1% / 3.8%,
# i.e. the 28% / 4% now stated in both documents.
t = t[t.stimulus.astype(str).isin(["click", "flash", "puff"])]
_acol = "animal" if "animal" in t.columns else "subject"
t["ar"] = t.arousal.astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])
per = t[t.state.isin(["N", "R"])].groupby([_acol, "state"]).ar.mean().mul(100).reset_index()
for i, s in enumerate(["N", "R"]):
    v = per[per.state == s].ar.values
    ax.bar(i, v.mean(), width=.6, color=SC[s], alpha=.80, edgecolor="w", zorder=2)
    ax.scatter(np.full(len(v), i) + rng.uniform(-.12, .12, len(v)), v, s=10,
               color="#2b2b2b", alpha=.5, zorder=3, lw=0)
    # ON ITS OWN BAR, not above the highest scattered point. v.max()*1.02 put the NREM
    # label at ~70% -- level with the panel title, which it then collided with. Sitting
    # just above the bar top it also reads as a label of that bar rather than of the
    # column of points. White halo so it stays legible where points fall behind it.
    ax.text(i, v.mean() * 1.06, f"{v.mean():.0f}%", ha="center", va="bottom",
            fontweight="bold", fontsize=fs(7.5), zorder=6,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=.78))
    print(f"  {s}: {v.mean():.1f}% over {len(v)} animals")
ax.set_xticks([0, 1]); ax.set_xticklabels(["NREM", "REM"])
ax.set_ylabel("arousal rate (%)")
ax.set_title("Selection asymmetry", loc="left", fontweight="bold", fontsize=fs(8.4))
lab(ax, "C")

# ── B · responder fractions, excluded vs included ───────────────────────────────────────
# KEPT AS DRAWN. See the header: "included" OR-s two separate detections, and the two
# states do not get equal opportunity. The fractions are reported; the delta is not.
print("\nB · responder fractions (excluded vs included)")
r = cohort_filter(pd.read_parquet(PROC / "df_responders.parquet"), "df_responders")


def per_animal(states):
    d = r[r.state.isin(states)].copy()
    d["st"] = base_state(d.state)
    d["fam"] = d.region_group.map(famof)
    d = d.dropna(subset=["fam"])
    nr = (d.groupby(["subject", "subject_expt_probe", "cluster_ids", "fam", "st"])
            .is_responder.any().reset_index())
    pa = nr.groupby(["subject", "fam", "st"]).is_responder.agg(n="size", k="sum").reset_index()
    pa["pct"] = 100 * pa.k / pa.n
    return pa[pa.n >= 10]


EXCL = per_animal(["W", "N", "R"])
INCL = per_animal(["W", "N", "R", "Arousal from N", "Arousal from R"])
for _s in ("N", "R"):
    _n = r[r.state == f"Arousal from {_s}"].subject.nunique()
    print(f"  animals with arousal-from-{_s} rows: {_n}")
Bg = G[2, 2:6].subgridspec(1, 2, wspace=.10)
_b0 = None
for bi, (pa, ti) in enumerate([(EXCL, "arousal excluded"), (INCL, "arousal included")]):
    ax = fig.add_subplot(Bg[0, bi], sharey=_b0) if _b0 is not None else fig.add_subplot(Bg[0, bi])
    if _b0 is None:
        _b0 = ax
    fams = [f for f in FAM_ORDER if f in pa.fam.unique()]
    for fi, fam in enumerate(fams):
        for si, s in enumerate(STATES):
            v = pa[(pa.fam == fam) & (pa.st == s)].pct.values
            if not len(v):
                continue
            x = fi + (si - 1) * .27
            ax.bar(x, v.mean(), width=.25, color=SC[s], alpha=.55, edgecolor="w", zorder=2)
            ax.scatter(np.full(len(v), x) + rng.uniform(-.065, .065, len(v)), v, s=4.5,
                       color="#2b2b2b", alpha=.45, zorder=4, lw=0)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels(fams, fontsize=fs(6.2), rotation=30, ha="right")
    ax.set_ylim(0, 104)
    ax.set_title(ti, loc="left", fontsize=fs(7.6), fontweight="bold")
    if bi == 0:
        ax.set_ylabel("responder neurons (%)")
        lab(ax, "D")
    else:
        ax.tick_params(labelleft=False)

# ── C · within-state cosine ─────────────────────────────────────────────────────────────
print("\nC · within-state cosine")
CD = PROC / "cosine_curves" / "cosine_hybrid"
_d = pd.read_csv(CD / "cosine_curves.csv")
_d = cohort_filter(_d, "cosine_curves")
_tms = pd.read_csv(CD / "time_grid.csv")["time_s"].values * 1000
_cc = [c for c in _d.columns if c.startswith("cos_")]
_d["st"] = base_state(_d.state)
_curves = lambda df: {s: df[df.st == s][_cc].mean().values for s in STATES}
Cg = G[3, 0:6].subgridspec(1, 2, wspace=.10)
_c0 = None
for ci, (cur, ti) in enumerate([
        (_curves(_d[_d.state.isin(["W", "N", "R"])]), "arousal excluded"),
        (_curves(_d), "arousal included")]):
    ax = fig.add_subplot(Cg[0, ci], sharey=_c0) if _c0 is not None else fig.add_subplot(Cg[0, ci])
    if _c0 is None:
        _c0 = ax
    for s in STATES:
        ax.plot(_tms, cur[s], color=SC[s], lw=1.8, label=SNAME[s])
    ax.axhline(0, color="#c8c8c8", lw=.7, zorder=1)
    ax.axvline(0, color="#c8c8c8", lw=.7, ls=(0, (2, 2)), zorder=1)
    ax.set_xlabel("time from response peak (ms)")
    ax.set_title(ti, loc="left", fontsize=fs(7.6), fontweight="bold")
    print(f"  {ti}: " + "  ".join(f"{s} {np.nanmax(cur[s]):.2f}" for s in STATES))
    if ci == 0:
        ax.set_ylabel("within-state cosine")
        ax.legend(frameon=False, fontsize=fs(6.6), loc="upper right")
        lab(ax, "E")
    else:
        ax.tick_params(labelleft=False)

# ── D · the joint model, READ from the GLMM ─────────────────────────────────────────────
print("\nD · joint model (read from arousal_inclusion.csv)")
ax = fig.add_subplot(G[4, 0:2])
TERMS = [("stateR", "REM vs NREM", SC["R"]),
         ("arousal", "arousal trial", AR_C),
         ("stimulusflash", "flash vs click", "#8a8f94"),
         ("stimuluspuff", "puff vs click", "#8a8f94")]
for i, (term, nm, col) in enumerate(TERMS):
    o, lo, hi, p = stat("M1", term)
    y = len(TERMS) - 1 - i
    ax.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="round", zorder=3)
    ax.scatter([o], [y], s=34, color=col, zorder=4, edgecolors="white", linewidths=.8)
    # above the point, not on it: at this width the label was crossing the marker
    ax.text(o, y + .30, f"OR {o:.2f}  {ptxt(p)}", va="bottom", ha="center",
            fontsize=fs(5.8), color="#333")
    print(f"  {nm:<16} OR {o:.3f} [{lo:.3f}, {hi:.3f}]  {ptxt(p)}")
ax.axvline(1, color="#9aa0a6", ls="--", lw=.9, zorder=1)
ax.set_xscale("log"); ax.set_xlim(.14, 3.4); ax.set_ylim(-.55, len(TERMS) - .05)
ax.set_yticks(range(len(TERMS)))
ax.set_yticklabels([nm for _, nm, _ in TERMS][::-1], fontsize=fs(6.8))
ax.set_xlabel("odds ratio (responder)")
ax.set_title("Joint model", loc="left", fontweight="bold", fontsize=fs(8.4))
lab(ax, "F")

# ── E · truncation, binned on the SAME trial-level file the model used ──────────────────
print("\nE · truncation by pre-stimulus OFF occupancy")
pt = pd.read_csv(R_STATS / "arousal_inclusion_truncation.csv")
print(f"  {len(pt):,} trials, {pt.subject.nunique()} animals "
      f"({100*pt.arousal.mean():.1f}% arousing, {100*pt.trunc.mean():.1f}% truncated)")
EDGES = [0, .001, .10, .25, .50, 1.01]
LBL = ["0", "0-.1", ".1-.25", ".25-.5", ".5+"]
pt["ob"] = pd.cut(pt.pre_off_frac, EDGES, right=False, labels=LBL)
Eg = G[4, 2:6].subgridspec(1, 3, wspace=.12)
_e0, _eax = None, []
for ei, stim in enumerate(["flash", "click", "puff"]):
    ax = fig.add_subplot(Eg[0, ei], sharey=_e0) if _e0 is not None else fig.add_subplot(Eg[0, ei])
    if _e0 is None:
        _e0 = ax
    _eax.append(ax)
    s = pt[pt.stimulus == stim]
    for av, col, nm in [(0, NO_C, "non-arousing"), (1, AR_C, "arousing")]:
        g = (s[s.arousal == av].groupby("ob", observed=True)
               .trunc.agg(["mean", "sem", "size"]).reset_index())
        g = g[g["size"] >= 25]
        x = [LBL.index(str(b)) for b in g.ob]
        ax.errorbar(x, 100 * g["mean"], yerr=100 * g["sem"], color=col, lw=1.5,
                    marker="o", ms=3.2, capsize=1.6, elinewidth=.8, label=nm, zorder=3)
    ax.set_xticks(range(len(LBL)))
    ax.set_xticklabels(LBL, fontsize=fs(5.8), rotation=35, ha="right")
    ax.set_title(stim, loc="left", fontsize=fs(7.6), fontweight="bold")
    if ei == 0:
        ax.set_ylabel("response truncated by\nan evoked OFF (%)")
        ax.legend(frameon=False, fontsize=fs(6.0), loc="lower right")
        lab(ax, "G")
    else:
        ax.tick_params(labelleft=False)
    if ei == 1:
        ax.set_xlabel("pre-stimulus OFF occupancy")

# ONLY the arousal term is annotated. pre_off_frac is in the model as a control and its
# estimate inverts with the definition of truncation (1.36 / 1.06 / 0.94 / 0.26 across
# four specifications), so it is not reported as a result -- see the header.
_or, _lo, _hi, _p = stat("M2", "arousal")
print(f"  arousal OR {_or:.3f} [{_lo:.3f}, {_hi:.3f}]  {ptxt(_p)}")
_b0p, _b1p = _eax[0].get_position(), _eax[-1].get_position()
# ABOVE the panel titles, measured. .038 floated and .006 ran through "flash/click/puff";
# the titles are drawn at the axes' top, so read their actual extent and clear it.
fig.canvas.draw()
_r1 = fig.canvas.get_renderer()
# loc="left" titles live on ax._left_title, and get_title()/ax.title both refer to the
# CENTRE title, which is empty here -- that is why the first attempt raised on an empty
# sequence rather than finding the "flash"/"click"/"puff" labels.
_tt = [a._left_title for a in _eax if a.get_title(loc="left")]
_ttop = (max(t.get_window_extent(renderer=_r1).y1 / fig.bbox.height for t in _tt)
         if _tt else 0.0)
_yann = max(_ttop + .004, max(_b0p.y1, _b1p.y1) + .006)
print(f"  G annotation at y={_yann:.4f} (titles top {_ttop:.4f})")
fig.text((_b0p.x0 + _b1p.x1) / 2, _yann,
         f"arousal OR {_or:.2f} [{_lo:.2f}–{_hi:.2f}], {ptxt(_p)}"
         "    GLMM controls: pre-stimulus OFF occupancy + modality",
         ha="center", va="bottom", fontsize=fs(6.2), fontweight="bold", color="#333")

# Output names are LITERALS: code/qc/audit_figure_outputs.py matches FIG_DIR / "<name>.png"
# and an interpolated path drops the figure out of the staleness audit entirely.
_PNG = FIG_DIR / "figS9_arousal_inclusion.png"
_PDF = FIG_DIR / "figS9_arousal_inclusion.pdf"
for _p in (_PNG, _PDF):
    fig.savefig(_p, dpi=400, bbox_inches="tight", facecolor="white")
    print(f"wrote {_p}")
plt.close(fig)
