#!/usr/bin/env python
"""Fig S2 - click adaptation: a dense 2.09 s train against the submitted 14-17 s schedule.

THE QUESTION (Reviewer 2.3). The submitted experiments deliver one stimulus every 14-17 s,
drawn at random from flash / puff / click, so any one modality recurs about every 33 s. A
reviewer can reasonably ask whether the evoked responses this paper reports are adapted
away by repetition. The answer is an experiment run FOR the revision, not a re-analysis:
three animals (Batman, Waxey, Dua) received clicks as a fixed ~2.09 s isochronous train.
The two regimes are never pooled - cohort.py forbids it - but they are overlaid, because x
is the same quantity in both: position from the first to the last click of that state.

THE RESULT, as the model has it since the random slope went in (2026-11-11). Under the
14-17 s schedule the response is flat in wake and REM; in NREM it declines (cortex -1.04
Hz/session, q = 0.028). The 2 s train arm is THREE ANIMALS, and its interaction with
position is null everywhere with intervals ~6 Hz wide (wake forebrain -1.55, 95% CI
-4.05 to +0.96, q = 0.47), so it neither shows the train adapting more nor establishes
that the measure would have seen it. Do not cite it as a positive control.

The bands drawn here are bootstraps over NEURONS and will look far more decisive than
that -- thousands of neurons from three animals. The grain the claim lives at is the
animal, which is what the model uses and the band does not.

WHAT IT DRAWS. Two figures, selected by DISCO_FIG_PART (default: both).

  a (S2a)      population mean over every increasing-rate responder, forebrain
                  (cortex + hippocampus + thalamus) and brainstem, three states
               b  the same per anatomical family, five families x three states
  b (S2b)      every structure carrying >= MIN_UNITS units in BOTH regimes, ALL
                  recorded units (no responder selection), so the effect cannot come
                  from re-identifying responders within a state
               b  change as a share of each family's own first window, paired bars

Cerebellum is never pooled with brainstem: it facilitates, and pooling cancels both.
A responder is named by what its firing rate DOES - "increasing-rate", not "excitatory" -
because the detector reports the direction the rate moved, not the cell's transmitter.

WINDOWS. Evoked 0-150 ms, baseline the preceding 1 s, fixed 2026-09-19 to match
detect_responders.py so responder status and the measured response come from the same
interval. The notebook's older EVK_W = (0.02, 0.15) is NOT what these caches use: a 20 ms
floor cuts 22% of brainstem and 39% of cerebellar responder onsets and would bias the very
forebrain/hindbrain contrast this figure rests on.

SESSION, NEVER SUBJECT. 19 of the 27 irregular-schedule animals were recorded on both day1
and day2; those are two independent click sequences. Keying by subject takes kmax across
both days and squashes the shorter session into the left of the axis.

COHORT. Read-time, and ASYMMETRIC on purpose - see _cohort_filter() below. The irregular
arm follows DISCO_COHORT. The fast arm is PINNED to cohort.FAST_ISI, because DISCO_COHORT=
standard is defined as "extended minus the FAST_ISI animals" and would empty the arm this
figure exists to show. The pinning is printed, never silent.

ARTIFACT. Invariant, and verified rather than assumed - see the assertion under WINDOWS in
the code. The masked tree differs from raw ONLY in the 30 bins centred 197.5-342.5 ms
(measured 2026-11-11 on ANPIX59-Dua imec0: 9.6 M rows, max |diff| exactly 0 everywhere
else). Both windows here close at or before 150 ms, so raw and masked are bit-identical for
this analysis and the raw-built caches are correct under either setting. DISCO_ARTIFACT
still selects the output directory, so a masked run lands beside the other masked figures.

INPUTS (both built by revision/build_habituation_caches.py, ~45 min):
  <revision>/outputs/rebuttal_cache/habituation_perneuron_fasttrain.parquet
        3 sessions, 3 subjects, 1,055 neurons, 2.72 M neuron x trial rows
  <revision>/outputs/rebuttal_cache/habituation_perneuron_irregular.parquet
        46 sessions, 27 subjects, 29,311 neurons, 5.43 M rows
        27 and not 28, because Francis has no click at all (cohort.PARADIGM).
  habituation_perneuron_regularclicks.parquet is an EARLIER build of the same irregular
  arm (Sep 19 18:37 vs 20:24) keyed by subject rather than session. Not used. Do not
  substitute it: it merges each animal's two days.

STATISTICS. The panels' bands are descriptive bootstraps over neurons; every STAR and
every q comes from the mixed model, so the figure and the paper infer the same way:
  code/preprocessing/stage_adaptation_for_r.py  ->  per_neuron_bin.csv
  code/analysis/18_adaptation_lmm.R             ->  adaptation_contrasts.csv
  code/tables/s1_table_adaptation.py            ->  table S1
The model is y ~ pos_c * regime + (pos_c | animal/session) + (1 | neuron_uid), fitted per
state and per unit. The RANDOM SLOPE is the point: adaptation is a slope, and intercepts
alone force every session to share one, letting the neuron-richest sessions decide it.
Pooling neurons made the submitted schedule's waking forebrain response a SIGNIFICANT
INCREASE (+0.27 Hz [+0.14, +0.41], n = 7,236 neurons), and the intercept-only fit put the
train's extra slope at -1.86 Hz (q = 1.2e-06). Neither survives letting the slope vary:
the train's extra slope is -1.55 Hz, q = 0.47. See 18_adaptation_lmm.R:79.

OUTPUTS:
  figures/<artifact>/figS2a_click_adaptation.{png,pdf}   population + families
  figures/<artifact>/figS2b_click_adaptation.{png,pdf}   every structure

RUN
    DISCO_ARTIFACT=masked DISCO_COHORT=standard python code/figures/figS2_click_adaptation.py

  ~2 min, dominated by the two parquet reads. DISCO_FIG_PART=population renders one.

NUMBERING. This figure took slot S2 on 2026-11-11, which shifted every supplementary
figure from the old S2 (recording coverage) through S28 down by one, to S3..S29. S1 is the
stimulus design, S2 is "the design does not habituate" and S3 is the recording coverage --
the order the opening paragraph cites them in. FIG_NUM is still the single place the
number appears in this file.

HARVESTED 2026-11-11 from notebooks/revision_reply/08_stimuli_adaptation/
habituation_across_animals.ipynb, cells 19 (figure 1) and 21 (figure 2). Changes on the
way in, all of them structural - no number moves except through the cohort filter:
  * the load-and-prepare block was duplicated verbatim across the two cells and is now
    done once, so the two figures cannot drift apart;
  * cell 21 contained the entire pct_lost / P / BOOT / DIF block TWICE, back to back;
    the second copy recomputed the same values over the first. Removed;
  * style() and change_table() were defined in both cells and called in neither. Removed;
  * the cohort filter is NEW - the caches were built under the default DISCO_COHORT=
    extended and the notebook applied nothing at read time;
  * plt.show() -> savefig, and the backend is forced to Agg so importing draws nothing.
"""
import os
import sys as _sys
from pathlib import Path as _P

_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import config as _cfg
import cohort as _cohort
from config import FIG_DIR

import matplotlib
matplotlib.use("Agg")
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FIG_DIR.mkdir(parents=True, exist_ok=True)

# The supplementary number is undecided. One line, one place.
FIG_NUM = os.environ.get("DISCO_FIGNUM", "S2")
PART    = os.environ.get("DISCO_FIG_PART", "both").lower()
if PART not in {"both", "population", "structures"}:
    raise ValueError(f"DISCO_FIG_PART={PART!r}; expected both | population | structures")

# ── inputs ──────────────────────────────────────────────────────────────────
# SHARED_REVISION_OUT, not REVISION_OUT: the latter moves under artifact_masked/, and
# these caches are artifact-INVARIANT (the assertion below proves why), so a second copy
# must not exist. An artifact-specific copy is still preferred if someone builds one, and
# _src() prints which it chose, so the log says where each arm came from rather than
# leaving it to be inferred from DISCO_ARTIFACT.
_SHARED = _cfg.SHARED_REVISION_OUT / "rebuttal_cache"
_OWN    = _cfg.REVISION_OUT / "rebuttal_cache"
_PROV   = {}


def _src(name):
    p = _OWN / name
    if p.exists() and _OWN != _SHARED:
        _PROV[name] = f"artifact_{_cfg.ARTIFACT}"
        return p
    p = _SHARED / name
    if not p.exists():
        raise SystemExit(f"missing {p} - build it with revision/build_habituation_caches.py")
    _PROV[name] = "shared (artifact-invariant)"
    return p


SRC = {"fast": _src("habituation_perneuron_fasttrain.parquet"),
       "reg":  _src("habituation_perneuron_irregular.parquet")}

# ── the inference comes from the model, not from the bootstrap ──────────────
# The bootstrap bands below describe the data and stay; what they must NOT do is
# carry the significance claim. Resampling NEURONS pooled across sessions treats
# 7,236 neurons from 46 sessions as 7,236 independent units, and on this figure that
# was not harmless: wake forebrain on the submitted schedule read +0.27 Hz
# [+0.14, +0.41] that way. Every star and every q here comes from
# code/analysis/18_adaptation_lmm.R, which fits
#     y ~ pos_c * regime + (1 | animal/session) + (1 | neuron_uid)
# per state and per unit, exactly as the rest of the paper fits things.
LMM_CSV = _cfg.R_STATS / "adaptation" / "adaptation_contrasts.csv"


def _lmm():
    """The fitted contrasts, or None with a loud note. The figure still draws."""
    if "_LMM" in globals():
        return globals()["_LMM"]
    if not LMM_CSV.exists():
        print(f"!! {LMM_CSV} missing -- panels will draw WITHOUT model statistics.\n"
              f"   Run: python code/preprocessing/stage_adaptation_for_r.py\n"
              f"        Rscript code/analysis/18_adaptation_lmm.R")
        globals()["_LMM"] = None
        return None
    L = pd.read_csv(LMM_CSV)
    # THE LEGEND CANNOT NAME ONE RANDOM-EFFECTS STRUCTURE. 18_adaptation_lmm.R walks a
    # convergence ladder per cell, so the panels of one figure routinely come off
    # different rungs. The fig. S2a legend named (1|animal/session)+(1|neuron) for two
    # months -- an intercept-only rung that NO division cell used -- and the random slope
    # is the whole story here (it took the train's extra slope from -1.86 Hz, q = 1.2e-06
    # to -1.55 Hz, q = 0.47). Print what was actually used so the legend is written from
    # the fit rather than from memory.
    for _sc, _g in L.groupby("scope"):
        print(f"[re] scope={_sc}: " + "; ".join(
            f"{_n}x {_s}" for _s, _n in _g.re_struct.value_counts().items()))
    globals()["_LMM"] = L
    return L


def _term(scope, unit, state, term):
    L = _lmm()
    if L is None: return None
    r = L[(L.scope == scope) & (L.unit == unit) & (L.state == state) & (L.term == term)]
    return None if not len(r) else r.iloc[0]


def _stars(q):
    if q is None or not np.isfinite(q): return ""
    return "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else "n.s."

# ── windows, and why the artifact axis cannot reach them ────────────────────
# These are the windows build_habituation_caches.py used; they are restated here so the
# assertion below is a statement about THIS figure and not about a file somewhere else.
BASE_W, EVK_W = (-1.000, 0.000), (0.000, 0.150)
# Measured, not inferred: raw vs psths_post_artifact differ in exactly these 30 bin
# centres and nowhere else (ANPIX59-Dua imec0, all clusters x trials, -1.0 to 0.4 s).
MASKED_SPAN_S = (0.1975, 0.3425)
assert EVK_W[1] <= MASKED_SPAN_S[0] and BASE_W[1] <= MASKED_SPAN_S[0], (
    f"evoked/baseline windows {BASE_W}/{EVK_W} reach into the masked span "
    f"{MASKED_SPAN_S}; this figure is no longer artifact-invariant and the caches "
    f"would have to be rebuilt under DISCO_ARTIFACT=masked")

# ── shared constants ────────────────────────────────────────────────────────
STATES = ["W", "N", "R"]
SNAME  = {"W": "Wake", "N": "NREM", "R": "REM"}
SCOL   = {"W": "#1a1a1a", "N": "#3B6FA8", "R": "#C1121F"}
FAM    = ["cortex", "thalamus", "hippocampus", "brainstem", "cerebellum"]
FCOL   = {"cortex": "#1F4E79", "hippocampus": "#3F8F80", "thalamus": "#C98A17",
          "brainstem": "#C1121F", "cerebellum": "#8E6BA8"}
REG    = ["fast", "reg"]
RNAME  = {"fast": "2 s ISI",
          "reg":  "14–17 s ISI"}
RCOL   = {"fast": None, "reg": "#9A9A9A"}   # fast takes the family colour, submitted grey
MIN_UNITS, NBOOT, PAD = 10, 2000, .14
# a faint wash of the state's own colour behind every panel; REM stays lighter than the
# SD shading drawn on top of it, so the band never disappears into the background
SBG  = {"W": "white", "N": "#EBF2F9", "R": "#FDF4F3"}
POOL = ["SSp", "SSs", "RSP", "VIS", "AUD", "ACA", "MOp", "MOs", "SC", "DG", "PRN", "IRN"]
FORE = {"cortex", "hippocampus", "thalamus"}
DIV  = [("forebrain", FORE, "#1F4E79"), ("brainstem", {"brainstem"}, "#C1121F")]

mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "axes.linewidth": .7,
                     "xtick.major.width": .7, "ytick.major.width": .7,
                     "savefig.dpi": 300})


# ── cohort ──────────────────────────────────────────────────────────────────
def _cohort_filter(A, arm):
    """Restrict one regime's cache to the selected cohort, and say what that cost.

    ASYMMETRIC, and the asymmetry is the point. `sess` is subject_experiment, so
    cohort.in_cohort gets a synthetic third field.

      irregular  follows DISCO_COHORT exactly. Under `standard` this is a no-op in
                 practice (the FAST_ISI animals carry no `click` label, so they were
                 never in this cache); under `published` it drops Robin / Mina / Tula /
                 Terra and the added Lucius / Ernie day1 sessions.
      fast       PINNED to cohort.FAST_ISI. DISCO_COHORT=standard is *defined* as
                 extended minus exactly these three animals, so routing this arm through
                 in_cohort empties it and the figure silently becomes one regime drawn
                 against nothing. The fast-ISI train is a revision experiment that by
                 construction sits outside the standard design; excluding it here would
                 not be a cohort choice, it would be deleting the comparison.
    """
    sess = A.sess.astype(str)
    if arm == "fast":
        keep = sess.str.split("_").str[0].isin(_cohort.FAST_ISI)
        note = (f"PINNED to cohort.FAST_ISI (DISCO_COHORT={_cohort.COHORT} would "
                f"{'keep' if all(s in _cohort.SUBJECTS for s in _cohort.FAST_ISI) else 'EMPTY'} "
                f"this arm)")
    else:
        keep = sess.map(lambda s_: _cohort.in_cohort(f"{s_}_x"))
        note = f"DISCO_COHORT={_cohort.COHORT}"
    n0, s0 = A.uid.nunique(), sess.nunique()
    B = A[keep.to_numpy()].copy()
    if not len(B):
        raise SystemExit(f"the {arm!r} arm is empty after the cohort filter ({note})")
    for c in ("sess", "uid", "grp", "area", "state"):
        if hasattr(B[c], "cat"):
            B[c] = B[c].cat.remove_unused_categories()
    n1 = B.uid.nunique(); s1 = B.sess.astype(str).nunique()
    print(f"  {arm:4s}  {note}\n"
          f"        {s1}/{s0} sessions, {n1:,}/{n0:,} neurons, {len(B):,} rows")
    return B


# ── load and prepare, once for both figures ─────────────────────────────────
def load():
    """D / PN_FAM / PN_AREA / PN_ALL / NB / SESS, one pass per regime.

    Everything plotted is an aggregate of the per-neuron x bin tables built here rather
    than a fresh boolean mask per panel: the panel-by-panel version cost ~110 s in masks
    alone, 144 scans over 5.4 M rows.
    """
    D, PN_FAM, PN_AREA, PN_ALL, NB, SESS = {}, {}, {}, {}, {}, {}
    for k, p_ in SRC.items():
        A = pd.read_parquet(p_)
        A = _cohort_filter(A, k)
        # Keep the categoricals: astype(str) on these columns costs ~4 s and slows every
        # mask. Pooling merges categories (SCig/SCiw/SCsg -> SC), so remap the CODES;
        # rename_categories refuses to produce duplicates.
        if hasattr(A.area, "cat"):
            cats = np.array([next((q for q in POOL if str(c).startswith(q)), str(c))
                             for c in A.area.cat.categories])
            new, inv = np.unique(cats, return_inverse=True)
            codes = A.area.cat.codes.to_numpy()
            A["area"] = pd.Categorical.from_codes(np.where(codes < 0, -1, inv[codes]),
                                                  categories=new)
        else:
            A["area"] = [next((q for q in POOL if a.startswith(q)), a) for a in A.area]
        # "increasing" / "decreasing" firing rate, not "excitatory" / "inhibitory":
        # the flags say which way the rate moved, not what the cell is. Neurons flagged
        # both ways are excluded rather than assigned.
        A["exc_only"] = A.is_excitatory & ~A.is_inhibitory
        # position through each SESSION's own clicks, 0 -> 1
        kmax = A.groupby(["sess", "state"], observed=True).k.transform("max")
        A["f"] = (A.k - 1)/np.maximum(kmax - 1, 1)
        sess = A.groupby(["sess", "state"], observed=True).k.max()
        SESS[k] = sess
        # one bin count per state, so every structure of a state shares an x grid
        NB[k] = {st: int(np.clip(float(sess.xs(st, level="state").median())//15, 3, 10))
                 for st in STATES if st in sess.index.get_level_values("state")}
        A["bin"] = [min(int(f_*NB[k].get(st_, 3)), NB[k].get(st_, 3) - 1)
                    for f_, st_ in zip(A.f.to_numpy(), A.state.astype(str).to_numpy())]
        D[k] = A
        PN_FAM[k] = (A[A.exc_only].groupby(["grp", "state", "bin", "uid"], observed=True)
                     .evk_bs.mean().rename("y").reset_index())
        PN_AREA[k] = (A.groupby(["area", "state", "bin", "uid"], observed=True)
                      .evk_bs.mean().rename("y").reset_index())
        # every responder, family ignored: the population panel is about neurons
        PN_ALL[k] = (A[A.exc_only].groupby(["state", "bin", "uid"], observed=True)
                     .evk_bs.mean().rename("y").reset_index())
        print(f"        bins per state: "
              + ", ".join(f"{SNAME[s]} {NB[k][s]}" for s in STATES if s in NB[k]))
    return D, PN_FAM, PN_AREA, PN_ALL, NB, SESS


# ── measures ────────────────────────────────────────────────────────────────
def curve(pn, key, col, st):
    """mean +/- sem over neurons, from the per-neuron x bin table."""
    d = pn[(pn[col] == key) & (pn.state == st)]
    if not len(d): return None
    a = d.groupby("bin").y.agg(["mean", "sem"])
    nb = max(a.index.max() + 1, 1)
    return ((a.index.to_numpy() + .5)/nb, a["mean"].to_numpy(),
            np.nan_to_num(a["sem"].to_numpy()), d.uid.nunique())


def ticks_for(D, SESS, k, col, key, st):
    """Median clicks per session among the sessions that contribute to this panel."""
    subs = D[k].loc[(D[k][col] == key) & (D[k].state == st), "sess"].unique()
    if not len(subs): return 0
    v = [SESS[k].get((s_, st), np.nan) for s_ in subs]
    v = [x for x in v if np.isfinite(x)]
    return int(round(np.median(v))) if v else 0


def population(D, PN_ALL, NB, k, st):
    """Every responder as a row: its own response in Hz across the session.

    Rows are sorted by the neuron's MEAN response, never by its first bin - sorting on
    the first bin selects the neurons whose first bin was noisiest and manufactures a
    decline.
    """
    d = PN_ALL[k][PN_ALL[k].state == st]
    nb = NB[k].get(st)
    if nb is None or not len(d): return None
    M = d.pivot_table(index="uid", columns="bin", values="y").reindex(columns=range(nb))
    M = M.dropna(how="any")
    if len(M) < 5: return None
    V = M.to_numpy()
    o = np.argsort(-V.mean(1))
    fam = D[k].drop_duplicates("uid").set_index("uid").grp.astype(str).reindex(M.index).to_numpy()[o]
    return dict(V=V[o], fam=fam, uid=M.index.to_numpy()[o],
                delta=V[o][:, -1] - V[o][:, 0])


# ── shared drawing ──────────────────────────────────────────────────────────
def draw(ax, cc, col, grey=False, lw_solid=1.7, lw_grey=1.3, dots=True):
    if not cc: return []
    x, y, e, nu = cc
    ax.fill_between(x, y - e, y + e, color=col, alpha=.13 if grey else .17, lw=0, zorder=2)
    ax.plot(x, y, color=col, lw=lw_grey if grey else lw_solid, zorder=3 if grey else 4,
            solid_capstyle="round", ls=(0, (3.2, 1.6)) if grey else "-")
    if dots and not grey:
        ax.scatter(x, y, s=10, color=col, zorder=5, linewidth=0)
    return list(y - e) + list(y + e)


def finish(ax, lo, up, ny=4, fs=7.2):
    ax.set_xlim(-.03, 1.03); ax.set_ylim(lo, up)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["first", "last"])
    t = ax.get_xticklabels(); t[0].set_ha("left"); t[1].set_ha("right")
    ax.tick_params(labelsize=fs, length=2.4, pad=1.8, colors="#555555")
    ax.locator_params(axis="y", nbins=ny)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#BBBBBB")


# ═══ figure 1 · population + family averages ════════════════════════════════
def fig_population(D, PN_FAM, PN_ALL, NB, SESS):
    POP = {(k, st): population(D, PN_ALL, NB, k, st) for k in REG for st in STATES}
    # A2B_GAP is the clear space between the two panels, in mm. It is NOT decoration:
    # the model block under each panel-A row reaches about 0.80 of a row height below
    # its axes, which is ~19 mm here, and at the original 24 mm it landed on panel B's
    # 'Wake / NREM / REM' titles. Anything that adds a line under those rows has to
    # grow this with it.
    A_H, B_H, A2B_GAP = 86, len(FAM)*23, 42
    FIG_H = 18 + A_H + A2B_GAP + B_H + 10
    fig = plt.figure(figsize=(180/25.4, FIG_H/25.4)); mm = lambda v: v/FIG_H

    # ── A · population, forebrain and brainstem ─────────────────────────────
    gsS = fig.add_gridspec(len(DIV), 3, left=.262, right=.985, top=1 - mm(18),
                           bottom=1 - mm(18 + A_H), hspace=1.55, wspace=.17)
    rng_pop = np.random.default_rng(3)
    for r_, (dname, dset, dcol) in enumerate(DIV):
        axs, vals = [fig.add_subplot(gsS[r_, c]) for c in range(3)], []
        for c, st in enumerate(STATES):
            ax = axs[c]; ax.set_facecolor(SBG[st])
            _sc = _term("division", dname, st, "pos_c")
            _tr = _term("division", dname, st, "pos_c:regimefast")
            for k, col, ls in (("fast", dcol, "-"), ("reg", RCOL["reg"], (0, (3.2, 1.6)))):
                P_ = POP[(k, st)]
                if P_ is None: continue
                m_ = np.isin(P_["fam"], list(dset))
                if m_.sum() < 5: continue
                V = P_["V"][m_]
                x = (np.arange(V.shape[1]) + .5)/V.shape[1]
                bs = V[rng_pop.integers(0, len(V), (800, len(V)))].mean(1)
                lo_, up_ = np.percentile(bs, [2.5, 97.5], axis=0)
                ax.fill_between(x, lo_, up_, color=col, alpha=.20, lw=0, zorder=2)
                ax.plot(x, V.mean(0), color=col, lw=2.1, ls=ls,
                        zorder=4 if k == "fast" else 3, solid_capstyle="round",
                        label=RNAME[k].split("  ·")[0])
                d_ = P_["delta"][m_]
                # POINT ESTIMATE ONLY, no bracket. A bootstrap CI used to print here,
                # directly above the model line saying the same contrast was n.s. --
                # two intervals on one quantity, disagreeing, with nothing on the
                # panel to say which to believe. Resampling 99 neurons drawn from two
                # animals answers a question nobody should ask; its only honest
                # content is the mean. The one interval on this panel is the model's.
                # The ANIMAL count is deliberately NOT here (JS, 2026-11-11): it goes
                # in the legend instead. It still matters -- two animals per cell in
                # the train arm is why a large effect is n.s. -- so if the legend
                # ever loses it, put it back on the panel rather than nowhere.
                # Table S1 carries it per cell as `n animals (train)`.
                ax.text(.5, -.22 - .17*(k == "reg"),
                        f"{d_.mean():+.2f} Hz   n = {len(V):,} neurons",
                        transform=ax.transAxes, ha="center", va="top", fontsize=6.6,
                        color=col)
                vals += list(lo_) + list(up_)
            ax.axhline(0, color="#CCCCCC", lw=.7, zorder=1)
            # the model, under the two descriptive lines. "schedule" is pos_c -- the
            # slope under the submitted 14-17 s design, which is the paper's own
            # claim -- and "train" is the interaction, the positive control.
            # stacked, not one line: at 6.4 pt a single line is wider than the
            # panel and runs into its neighbour.
            if _sc is not None:
                ax.text(.5, -.57, "LMM \u0394/session", transform=ax.transAxes,
                        ha="center", va="top", fontsize=5.8, color="#777777")
                ax.text(.5, -.68,
                        f"schedule {_sc.estimate:+.2f}{_stars(_sc.q_fdr)}",
                        transform=ax.transAxes, ha="center", va="top",
                        fontsize=6.4, color="#333333")
                if _tr is not None:
                    ax.text(.5, -.80,
                            f"train {_tr.estimate:+.2f}{_stars(_tr.q_fdr)}",
                            transform=ax.transAxes, ha="center", va="top",
                            fontsize=6.4, color="#333333")
        lo_, up_ = (min(0, min(vals)), max(0, max(vals))) if vals else (0, 1)
        pad = .18*(up_ - lo_ or 1)
        for c, st in enumerate(STATES):
            ax = axs[c]; finish(ax, lo_ - pad, up_ + pad)
            if r_ == 0:
                ax.set_title(SNAME[st], fontsize=9.5, fontweight="bold", color=SCOL[st],
                             pad=6)
            if c > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("population mean\nevoked (Hz)", fontsize=7.4,
                              color="#555555", linespacing=1.3)
                ax.yaxis.set_label_coords(-.17, .5)
                ax.text(-.33, .64 if r_ == 0 else .5, dname, transform=ax.transAxes,
                        fontsize=10, fontweight="bold", color=dcol, ha="right",
                        va="center")
                if r_ == 0:
                    ax.text(-.33, .30, "cortex +\nhippocampus +\nthalamus",
                            transform=ax.transAxes, fontsize=6.4, color="#9A9A9A",
                            ha="right", va="center", linespacing=1.5)
            if c == 0 and r_ == 0:
                h_, l_ = ax.get_legend_handles_labels()
                fig.legend(handles=h_, labels=l_, frameon=False, fontsize=7.4, ncol=2,
                           loc="upper right", bbox_to_anchor=(.985, 1 - mm(3)),
                           handletextpad=.6, columnspacing=1.8, handlelength=2.2)

    # ── B · family averages ─────────────────────────────────────────────────
    TOPA = 1 - mm(18 + A_H + A2B_GAP)
    gsA = fig.add_gridspec(len(FAM), 3, left=.135, right=.985, top=TOPA,
                           bottom=TOPA - mm(B_H), hspace=.70, wspace=.16)
    for r_, g in enumerate(FAM):
        cells = {(k, st): curve(PN_FAM[k], g, "grp", st) for k in REG for st in STATES}
        axs, vals = [fig.add_subplot(gsA[r_, c]) for c in range(3)], []
        for c, st in enumerate(STATES):
            axs[c].set_facecolor(SBG[st])
            axs[c].axhline(0, color="#D5D5D5", lw=.7, zorder=1)
            vals += draw(axs[c], cells[("reg", st)], RCOL["reg"], grey=True)
            vals += draw(axs[c], cells[("fast", st)], FCOL[g])
        lo_, up_ = (min(0, min(vals)), max(0, max(vals))) if vals else (-1, 1)
        pad = PAD*(up_ - lo_ or 1)
        for c, st in enumerate(STATES):
            ax = axs[c]; finish(ax, lo_ - pad, up_ + pad)
            kf = ticks_for(D, SESS, "fast", "grp", g, st)
            kr = ticks_for(D, SESS, "reg", "grp", g, st)
            ax.text(.5, -.30, f"{kf} vs {kr} clicks", transform=ax.transAxes,
                    ha="center", va="top", fontsize=6.2, color="#999999")
            for k, col, dy in (("fast", FCOL[g], .97), ("reg", RCOL["reg"], .80)):
                cc = cells[(k, st)]
                if not cc: continue
                ax.text(.985, dy, f"{cc[1][0]:+.1f} → {cc[1][-1]:+.1f} Hz",
                        transform=ax.transAxes, ha="right", va="top", fontsize=6.4,
                        color=col, zorder=6,
                        bbox=dict(facecolor="white", alpha=.7, linewidth=0, pad=1.1))
            if r_ == 0:
                ax.set_title(SNAME[st], fontsize=9, fontweight="bold", color=SCOL[st],
                             pad=6)
            if c > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("evoked (Hz)", fontsize=7.4, color="#555555")
                ax.yaxis.set_label_coords(-.17, .5)
                ax.text(-.30, .5, g, transform=ax.transAxes, fontsize=9, rotation=90,
                        fontweight="bold", color=FCOL[g], ha="center", va="center")

    for y_, lab in ((1 - mm(3), "A"), (TOPA + mm(14), "B")):
        fig.text(.012, y_, lab, fontsize=12, fontweight="bold", ha="left", va="top")
    return fig, POP


# ═══ figure 2 · every structure + share of the first window lost ════════════
def fig_structures(D, PN_AREA):
    # structures present in both regimes, pooled, ordered by family then size
    u = {k: D[k].groupby(["grp", "area"], observed=True).uid.nunique() for k in REG}
    both = [(g, a) for (g, a) in u["fast"].index
            if u["fast"].loc[(g, a)] >= MIN_UNITS and (g, a) in u["reg"].index
            and u["reg"].loc[(g, a)] >= MIN_UNITS]
    AREAS = sorted(both, key=lambda t: (FAM.index(t[0]), -u["fast"].loc[t]))
    LEFT, RIGHT = ["cortex", "thalamus", "hippocampus"], ["brainstem", "cerebellum"]
    GAP = .34

    def slots(fams):
        out, hs, y = [], [], 0
        for i, g in enumerate(fams):
            mem = [t for t in AREAS if t[0] == g]
            for gg, a in mem: out.append((gg, a, y)); hs.append(1.); y += 1
            if i < len(fams) - 1 and mem: hs.append(GAP); y += 1
        return out, hs
    SL, HL = slots(LEFT); SR, HR = slots(RIGHT)
    while sum(HL) < sum(HR): HL.append(GAP)
    while sum(HR) < sum(HL): HR.append(GAP)

    # explicit mm-from-the-bottom layout: the bar band is 34 mm of AXES, not a 52 mm
    # band with 34 mm of air inside it, which is what left the gap between A and B
    # single panel: the 34 mm of bar axes and the space around them went with panel B
    A_H = sum(HL)*14.5
    FIG_H = 14 + A_H + 22
    fig = plt.figure(figsize=(180/25.4, FIG_H/25.4)); mm = lambda v: v/FIG_H

    # ── A · every structure, all recorded units ─────────────────────────────
    TOPB, BOTB = 1 - mm(14), 1 - mm(14 + A_H)
    gsB = {"L": fig.add_gridspec(len(HL), 3, height_ratios=HL, left=.145, right=.487,
                                 top=TOPB, bottom=BOTB, hspace=.52, wspace=.16),
           "R": fig.add_gridspec(len(HR), 3, height_ratios=HR, left=.645, right=.985,
                                 top=TOPB, bottom=BOTB, hspace=.52, wspace=.16)}
    for side, SS in (("L", SL), ("R", SR)):
        for g, a, r_ in SS:
            cells = {(k, st): curve(PN_AREA[k], a, "area", st)
                     for k in REG for st in STATES}
            axs, vals = [fig.add_subplot(gsB[side][r_, c]) for c in range(3)], []
            for c, st in enumerate(STATES):
                axs[c].set_facecolor(SBG[st])
                axs[c].axhline(0, color="#D5D5D5", lw=.7, zorder=1)
                vals += draw(axs[c], cells[("reg", st)], RCOL["reg"], grey=True,
                             lw_grey=1.2, dots=False)
                vals += draw(axs[c], cells[("fast", st)], FCOL[g], lw_solid=1.5,
                             dots=False)
            lo_, up_ = (min(0, min(vals)), max(0, max(vals))) if vals else (-1, 1)
            pad = PAD*(up_ - lo_ or 1)
            for c, st in enumerate(STATES):
                ax = axs[c]
                finish(ax, lo_ - pad, up_ + pad, ny=3, fs=6.3)
                ax.tick_params(length=2, pad=1.5)
                if r_ == 0:
                    ax.set_title(SNAME[st], fontsize=8.4, fontweight="bold",
                                 color=SCOL[st], pad=4)
                if c > 0:
                    ax.set_yticklabels([])
                else:
                    ax.text(-.36, .64, a, transform=ax.transAxes, fontsize=7.6,
                            fontweight="bold", color=FCOL[g], ha="right", va="center")
                    ax.text(-.36, .24,
                            f"{u['fast'].loc[(g, a)]} vs {u['reg'].loc[(g, a)]}",
                            transform=ax.transAxes, fontsize=5.8, color="#999999",
                            ha="right", va="center")
        for g in {t[0] for t in SS}:
            rs = [t[2] for t in SS if t[0] == g]
            a0 = fig.add_subplot(gsB[side][min(rs), 0])
            a1 = fig.add_subplot(gsB[side][max(rs), 0])
            p0, p1 = a0.get_position(), a1.get_position(); a0.remove(); a1.remove()
            x = p0.x0 - .098
            fig.add_artist(Line2D([x, x], [p1.y0, p0.y1], color=FCOL[g], lw=2.4,
                                  solid_capstyle="round"))
            fig.text(x - .012, (p1.y0 + p0.y1)/2, g, rotation=90, fontsize=7.6,
                     fontweight="bold", color=FCOL[g], ha="center", va="center")

    # PANEL B WAS CUT (JS, 2026-11-11). It showed the first-to-last change as a
    # percentage of each family's own first window, with bootstrap CIs over neurons.
    # Three things killed it, recorded so it is not rebuilt:
    #   * two of fifteen cells had NO train bar -- wake brainstem and NREM cortex fall
    #     below the 0.3 Hz floor a percentage needs -- so the panel showed gaps it could
    #     not explain, and cerebellum (+534% in wake) was omitted for stretching the axis;
    #   * REM cortex carried a CI of -3,066% to +1,868%, the metric saying do not use me;
    #   * after the LMM its bars came from a neuron-level bootstrap while its stars came
    #     from the model -- the same split this figure removed from panel A.
    # Its question -- does the train adapt MORE, proportionally -- is the model's
    # pos_c:regimefast term, which table S1 panel B reports for every family and state
    # with no floor exclusions.
    fig.legend(handles=[Line2D([], [], color="#333333", lw=1.8, label=RNAME["fast"]),
                        Line2D([], [], color=RCOL["reg"], lw=1.5, ls=(0, (3.2, 1.6)),
                               label=RNAME["reg"])],
               frameon=False, fontsize=8, ncol=2, loc="lower center",
               bbox_to_anchor=(.55, mm(2)), handletextpad=.6, columnspacing=2.2,
               handlelength=2.4)
    return fig


def save(fig, part):
    # S2a / S2b, not S2_population / S2_structures: the two are PARTS of one
    # supplementary figure, and the a/b suffix is how this repo already splits one
    # figure across two files (S10a/S10b, S17a/S17b).
    png = FIG_DIR / f"fig{FIG_NUM}{part}_click_adaptation.png"
    pdf = FIG_DIR / f"fig{FIG_NUM}{part}_click_adaptation.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png}\nSaved: {pdf}")


def main():
    print(_cfg.describe())
    print(f"\nwindows: baseline {BASE_W[0]:+.3f}..{BASE_W[1]:+.3f} s, "
          f"evoked {EVK_W[0]:+.3f}..{EVK_W[1]:+.3f} s\n"
          f"artifact: masked tree differs from raw only in {MASKED_SPAN_S[0]:.4f}.."
          f"{MASKED_SPAN_S[1]:.4f} s, entirely after both windows -> "
          f"raw and masked are bit-identical for this figure\n")
    for _n, _w in _PROV.items():
        print(f"  [{_w}] {_n}")
    print("\ncohort:")
    D, PN_FAM, PN_AREA, PN_ALL, NB, SESS = load()

    if PART in ("both", "population"):
        fig, POP = fig_population(D, PN_FAM, PN_ALL, NB, SESS)
        save(fig, "a")
        print("\npopulation change, first to last click (Hz, mean over neurons [95% CI])\n")
        rng_p = np.random.default_rng(3)
        for dname, dset, _ in DIV:
            print(f"--- {dname}")
            for st in STATES:
                line = f"  {SNAME[st]:5s}  "
                for k in REG:
                    P_ = POP[(k, st)]
                    d = (P_["delta"][np.isin(P_["fam"], list(dset))]
                         if P_ is not None else np.array([]))
                    if len(d) < 5:
                        line += f"{k:9s} —                        "; continue
                    b = d[rng_p.integers(0, len(d), (2000, len(d)))].mean(1)
                    line += (f"{k:9s} {d.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, "
                             f"{np.percentile(b, 97.5):+.2f}] n={len(d):<5d}  ")
                print(line)

    if PART in ("both", "structures"):
        fig = fig_structures(D, PN_AREA)
        save(fig, "b")


if __name__ == "__main__":
    main()
