"""Loaders and panel renderers for fig 5, EXTRACTED VERBATIM from cell 1 of
notebooks/revision_reply/15_mechanism_figure/mechanism_figure.ipynb on 2026-11-03.

Exec'd into the caller's globals(), not imported: the figure assembly reads the module
level names this leaves behind (SRC, NQ, MINCELL, C_N/C_R/C_W, COSCOLS/COSTIME...) the
same way the notebook cell did. Kept verbatim so a diff against the notebook is a
one-line check rather than a review.
"""
# %% Mechanism figure — NREM by OFF timing, REM by crowding, built symmetrically.
#
# LAYOUT  (3 rows x 4 cols; col 0 is left EMPTY for the hand-drawn ensemble schematics)
#   A  wake   | legend space
#   B  NREM   | C cosine vs OFF onset   D reach vs OFF onset    E arousal vs pre-stim SWA
#   F  REM    | G cosine vs crowding    H reach vs crowding     I arousal vs crowding
#
# The two evidence rows ask the SAME two questions of a different endogenous variable:
# does the ensemble still look like itself (cosine), and how far does the response get
# (reach). Reach is baseline-subtracted in BOTH rows so they are directly comparable --
# a raw-rate rule counts ongoing firing as a response and inverts the REM result.
#
# Any panel whose source is not built yet renders EMPTY with the missing path named, so the
# figure can be assembled now and filled in as products land.
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import matplotlib as mpl, matplotlib.pyplot as plt
from scipy import stats

if "REPO" not in globals():   # set already when this file is vendored into fig5_mechanism.py
    import os as _o
    from pathlib import Path as _P

    def _find_repo():
        """Repo root = the directory holding code/config.py. The checkout's name is irrelevant."""
        env = _o.environ.get("DISCO_REPO")
        if env:
            return _P(env).resolve()
        seeds = []
        _f = globals().get("__file__")
        if _f:
            seeds.append(_P(_f).resolve())
        seeds.append(_P.cwd().resolve())
        for seed in seeds:
            for cand in [seed, *seed.parents]:
                if (cand / "code" / "config.py").is_file():
                    return cand
        raise RuntimeError("Cannot locate the repo root: no code/config.py above this file or "
                           "the working directory. Set DISCO_REPO to your checkout.")

    REPO = str(_find_repo())
    MAN = str(_P(REPO).parent)      # manuscript/ -- holds the untracked revision/ tree
sys.path.insert(0, f"{REPO}/notebooks")
from nbpaths import R_STATS, PROCESSED, REVISION_OUT, ARTIFACT

CACHE = f"{REVISION_OUT}/rebuttal_cache"

# rebuttal_cache is MIXED: 21 products exist in the raw tree and only one
# (crowding_per_trial) has a masked build, so a flat f"{REVISION_OUT}/rebuttal_cache"
# resolves to a directory that is almost empty under DISCO_ARTIFACT=masked and every
# read fails with "missing reach_per_trial.parquet". _cache() takes the masked copy
# where one exists and falls back to raw where none does, and records which, so the
# provenance is visible rather than implied by the flag.
import os as _os_c
_CACHE_PROV = {}

def _cache(name):
    _m = f"{REVISION_OUT}/rebuttal_cache/{name}"
    _r = f"{MAN}/revision/outputs/rebuttal_cache/{name}"
    if _os_c.path.exists(_m):
        _CACHE_PROV[name] = "masked" if _m != _r else "raw"
        return _m
    _CACHE_PROV[name] = "raw (no masked build)"
    return _r

SRC = dict(
    off      = f"{R_STATS}/off_qf/off_lmm/inputs/off_truncation_aligned/per_trial.csv",
    cos_win  = f"{R_STATS}/off_lmm/inputs/cosine_hybrid_per_trial/per_trial_cosine.csv",
    cos_grid = f"{R_STATS}/off_lmm/inputs/cosine_hybrid_per_trial/time_grid.csv",
    cos_wake = f"{PROCESSED}/cosine_curves/per_trial_wtemplate/per_trial_cosine.csv",
    reach    = _cache("reach_per_trial.parquet"),
    crowd    = _cache("crowding_per_trial.parquet"),
    delta    = _cache("prestim_delta_windows.parquet"),
    remfr    = _cache("arousal_from_r_trials.parquet"),   # pre-stimulus population rate
)
USE_WAKE_TEMPLATE = True     # G: wake template if built, else fall back to within-state

def _cos_label():
    """Y label for the trajectory panels, reporting the source ACTUALLY loaded.

    load_C and load_G both fall back to within-state cosine when the wake-template
    product is missing, but the panels used to hardcode "cosine to wake template"
    either way -- so a masked run (where the template CSV had never been assembled
    from its shards) drew within-state data under a wake-template label, and the
    crowding grading looked absent. The label now follows the data.
    """
    return ("cosine to wake template" if (USE_WAKE_TEMPLATE and have("cos_wake")[0])
            else "cosine to own-state template")
NQ, MINCELL, MINAN = 5, 8, 5
# A 5-bin line needs more animals than a single point does: with 5 animals the arousal arm
# of D wandered 0.64/0.69/0.51/0.66/0.60, which is sampling noise drawn as a dose-response.
MINAN_LINE = 8
INK, GREY = "#1a1a1a", "#c9ced4"
C_N, C_R, C_W = "#3B6FA8", "#C1121F", "#6a6a6a"
C_AR = "#E67E22"      # arousal trials, same orange used in the arousal-PSTH figure

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom",
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.linewidth": .6, "figure.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False})

def have(k):
    p = SRC[k]
    return (os.path.exists(p), p)

# ── loaders: each returns (DataFrame with [subject, x, y], note) or (None, reason) ──────
COSCOLS, COSTIME = None, None
def _cos_table(which, curve=False):
    """curve=False -> scalar mean cosine 0-200 ms; curve=True -> the whole trajectory."""
    global COSCOLS, COSTIME
    ok, p = have(which)
    if not ok: return None, f"missing {os.path.basename(os.path.dirname(p))}/"
    tg = pd.read_csv(SRC["cos_grid"])
    allc = [f"cos_{i}" for i in tg.time_bin_idx]
    COSTIME = tg.time_s.values * 1e3
    COSCOLS = allc
    win = [f"cos_{i}" for i in tg[(tg.time_s >= 0) & (tg.time_s < 0.200)].time_bin_idx]
    c = pd.read_csv(p, usecols=["subject","experiment","state","stimulus","trial_time","region"] + allc)
    c["cos"] = c[win].mean(axis=1)
    agg = {cc: (cc, "mean") for cc in allc} if curve else {}
    t = (c.groupby(["subject","experiment","state","stimulus","trial_time"], observed=True)
           .agg(cos=("cos","mean"), nr=("region","nunique"), **agg).reset_index())
    t = t[t.nr >= 3]; t["sess"] = t.subject + "_" + t.experiment
    t["tt"] = t.trial_time.round(1)
    return t, None

def _off_onset(with_noff=False, states=("N",)):
    ok, p = have("off")
    if not ok: return None, "missing off_qf staging"
    o = pd.read_csv(p, usecols=["subject","experiment","stimulus","state","trial_time",
                                "has_truncating_off_5_200","first_off_onset_ms_5_200"])
    o = o[o.state.astype(str).isin(states)]
    g = (o.groupby(["subject","experiment","stimulus","state","trial_time"], observed=True)
           .agg(has=("has_truncating_off_5_200","max"),
                onset=("first_off_onset_ms_5_200","median")).reset_index())
    if not with_noff: g = g[g.has & g.onset.notna()]
    g["sess"] = g.subject + "_" + g.experiment; g["tt"] = g.trial_time.round(1)
    return g, None

OFF_BINS = [(0,50),(50,100),(100,150),(150,200),(200,400)]
def load_C():       # NREM cosine TRAJECTORY by OFF onset (+ wake and no-OFF references)
    # Same template as G, so the two evidence rows measure the SAME quantity: distance from
    # the WAKE ensemble. Scored within-state, C would ask "does NREM still look like NREM",
    # which is not the question the figure puts to REM.
    which = "cos_wake" if (USE_WAKE_TEMPLATE and have("cos_wake")[0]) else "cos_win"
    cos, e = _cos_table(which, curve=True)
    if cos is None: return None, e
    off, e2 = _off_onset(with_noff=True)
    if off is None: return None, e2
    off = off.drop(columns="state")
    n = cos[cos.state == "N"].merge(off[["sess","stimulus","tt","onset","has"]],
        on=["sess","stimulus","tt"], how="inner").drop_duplicates(["sess","stimulus","tt"])
    grp = {"wake": cos[cos.state == "W"], "no OFF": n[~n.has.astype(bool)]}
    for lo, hi in OFF_BINS:
        g = n[n.has.astype(bool) & (n.onset >= lo) & (n.onset < hi)]
        if len(g) >= 60: grp[f"OFF {lo}-{hi} ms"] = g
    return grp, ("WAKE template" if which == "cos_wake"
                 else "within-state cosine · NREM template")

def load_D():                                   # NREM reach vs OFF onset
    ok, p = have("reach")
    if not ok: return None, "missing reach_per_trial.parquet"
    r = pd.read_parquet(p)
    off, e = _off_onset()
    if off is None: return None, e
    r["state"] = r.state.astype(str)
    r = r[r.state == "N"].copy(); r["tt"] = r.trial_time.round(1)
    m = r.merge(off[["sess","state","stimulus","tt","onset"]],
                on=["sess","state","stimulus","tt"],
                how="inner").drop_duplicates(["sess","state","stimulus","tt"])
    return m.rename(columns={"onset":"x","p_bs":"y"}), f"n={len(m):,} NREM trials"

def load_E():                                   # NREM arousal vs pre-stimulus SWA
    ok, p = have("delta")
    if not ok: return None, "missing prestim_delta_windows.parquet"
    d = pd.read_parquet(p)
    if "abs_w4" not in d.columns: return None, "delta file lacks abs_w4 (4 s window)"
    return d.rename(columns={"abs_w4":"x","arousal":"y"}), f"n={len(d):,} NREM trials"

def load_G():       # REM cosine TRAJECTORY by crowding tercile (+ wake reference)
    ok, _ = have("crowd")
    if not ok: return None, "missing crowding_per_trial.parquet"
    which = "cos_wake" if (USE_WAKE_TEMPLATE and have("cos_wake")[0]) else "cos_win"
    cos, e = _cos_table(which, curve=True)
    if cos is None: return None, e + "\n(wake-template build running)"
    cr = pd.read_parquet(SRC["crowd"]); cr = cr[cr.state == "R"].copy()
    cr["tt"] = cr.trial_time.round(1)
    m = (cr.merge(cos[cos.state == "R"][["sess","stimulus","tt"] + COSCOLS],
         on=["sess","stimulus","tt"], how="inner").drop_duplicates(["sess","stimulus","tt"]))
    if len(m) < 150: return None, f"only {len(m)} REM trials joined"
    # An animal needs >=8 trials PER tercile for the bins to mean anything; animals thinner
    # than that were adding noise, not signal (they took the rank test from p=.005 to p=.049).
    # GATE CHANGED 2026-11-26 (JS): 3*MINCELL (24) -> 10, matching MIN_TR_R, the per-animal
    # minimum this figure already applies to its REM FILM rows. See fig5_mechanism.py's
    # MIN_TR_R_COSINE block for the full reasoning. This is the ONE line in this file that
    # is deliberately NOT verbatim against the notebook cell it was extracted from.
    m = m[m.groupby("subject").subject.transform("size") >= 10]
    m["ter"] = m.groupby("subject").frac50.transform(
        lambda x: pd.qcut(x, 3, labels=["low","mid","high"], duplicates="drop"))
    grp = {"wake": cos[cos.state == "W"]}
    for t in ["low","mid","high"]:
        g = m[m.ter == t]
        # terciles are cut WITHIN animal, so name the absolute crowding each bin covers
        if len(g) >= 60: grp[f"crowding {t} ({g.frac50.mean():.2f})"] = g
    lab = "WAKE template" if which == "cos_wake" else "within-state cosine · REM template"
    return grp, lab

def load_H():                                   # REM reach vs crowding
    ok, _ = have("reach");  ok2, _ = have("crowd")
    if not (ok and ok2): return None, "missing reach/crowding per-trial parquet"
    r = pd.read_parquet(SRC["reach"]); cr = pd.read_parquet(SRC["crowd"])
    r["state"] = r.state.astype(str); cr["state"] = cr.state.astype(str)
    r = r[r.state == "R"].copy(); cr = cr[cr.state == "R"].copy()
    r["tt"] = r.trial_time.round(1); cr["tt"] = cr.trial_time.round(1)
    m = cr.merge(r[["sess","state","stimulus","tt","p_bs"]],
                 on=["sess","state","stimulus","tt"],
                 how="inner").drop_duplicates(["sess","state","stimulus","tt"])
    return m.rename(columns={"frac50":"x","p_bs":"y"}), f"n={len(m):,} REM trials"

def load_I():                                   # REM arousal vs crowding
    ok, _ = have("crowd")
    if not ok: return None, "missing crowding_per_trial.parquet"
    cr = pd.read_parquet(SRC["crowd"])
    rem = cr[cr.state.astype(str).isin(["R","Arousal from R"])].copy()
    if "Arousal from R" not in set(rem.state.astype(str)):
        return None, ("crowding cache holds no 'Arousal from R' trials —\n"
                      "rebuild build_crowding_per_trial.py with the arousal states included")
    rem["y"] = (rem.state.astype(str) == "Arousal from R").astype(int)
    return rem.rename(columns={"frac50":"x"}), f"n={len(rem):,} REM trials"


def traj_panel(ax, grp, note, colour, title_tmpl):
    """Cosine trajectories. grp = {label: DataFrame with COSCOLS}. Mean +/- SEM ACROSS
    ANIMALS, so one animal with many trials cannot carry a line."""
    if grp is None:
        ax.text(.5, .5, "awaiting\n" + note, transform=ax.transAxes, ha="center", va="center",
                fontsize=7, color="#9aa1a8", linespacing=1.5)
        for sp in ax.spines.values(): sp.set_linestyle((0, (3, 3))); sp.set_color("#c9ced4")
        ax.set_xticks([]); ax.set_yticks([]); return None
    keys = [k for k in grp if k not in ("wake",)]
    shades = plt.cm.YlOrRd(np.linspace(.45, .88, max(1, len(keys)))) if colour == C_R \
             else plt.cm.Blues(np.linspace(.45, .92, max(1, len(keys))))
    out = {}
    for lab, col in [("wake", "#1a1a1a")] + list(zip(keys, shades)):
        d = grp.get(lab)
        if d is None or not len(d): continue
        per = d.groupby("subject")[COSCOLS].mean()      # animal first
        if len(per) < 3: continue
        mu, se = per.mean(0).values, per.sem(0).values
        ax.fill_between(COSTIME, mu - se, mu + se, color=col, alpha=.18, lw=0, zorder=2)
        ax.plot(COSTIME, mu, color=col, lw=1.6 if lab == "wake" else 1.3,
                ls="-" if lab != "wake" else (0, (4, 2)), zorder=4,
                label=f"{lab} ({len(d):,})")
        out[lab] = float(np.nanmean(mu[(COSTIME >= 0) & (COSTIME < 200)]))
    ax.axhline(0, color="#d8dce0", lw=.6, zorder=1)
    ax.axvline(0, color="#d8dce0", lw=.6, ls=(0, (2, 2)), zorder=1)
    ax.set_xlabel("time from template peak (ms)", fontsize=7)
    ax.set_ylabel("cosine similarity", fontsize=7)
    ax.tick_params(labelsize=6.8)
    ax.legend(fontsize=5.4, frameon=False, loc="upper right", handlelength=1.1,
              labelspacing=.25, borderpad=.1)
    ax.text(.02, .035, title_tmpl, transform=ax.transAxes, fontsize=5.8,
            color="#8c949c", va="bottom")
    return dict(n_an=len(per), band_means=out, note=note)

# Binary outcomes with few positives (REM: 100 arousals over 29 animals) leave most
# within-animal quintile cells at exactly zero, so a median across animals sits on 0 and the
# Q5-Q1 Wilcoxon reports the zero inflation rather than a null. The claim these panels make --
# the endogenous variable is LOWER on trials that aroused -- is therefore also tested directly
# and without binning, by comparing x between aroused and non-aroused trials within animal.
def _paired_x(d, minpos=3):
    rows = []
    for _, g in d.groupby("subject", observed=True):
        pos, neg = g.loc[g.y == 1, "x"], g.loc[g.y == 0, "x"]
        if len(pos) >= minpos and len(neg) >= minpos:
            rows.append((pos.median(), neg.median()))
    if len(rows) < MINAN: return None
    dif = np.array([a - b for a, b in rows])
    return dict(n_an=len(rows), dif=float(np.median(dif)), n_lower=int((dif < 0).sum()),
                p=float(stats.wilcoxon(dif).pvalue))

# ── one generic dose-response panel: per-animal lines + centre, within-animal quintiles ─
def dose_panel(ax, df, note, xlab, ylab, colour, binlabels=None, ylim=None,
               central="median", paired_x=False, xfmt=None, xround=None):
    if df is None:
        ax.text(.5, .5, "awaiting\n" + note, transform=ax.transAxes, ha="center", va="center",
                fontsize=7, color="#9aa1a8", linespacing=1.5)
        for s in ax.spines.values(): s.set_linestyle((0, (3, 3))); s.set_color("#c9ced4")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(xlab); ax.set_ylabel(ylab)
        return None
    d = df.dropna(subset=["x","y"]).copy()
    d["q"] = d.groupby("subject").x.transform(
        lambda s: pd.qcut(s, NQ, labels=range(1, NQ+1), duplicates="drop"))
    t = (d.groupby(["subject","q"], observed=True)
           .agg(mean=("y","mean"), size=("y","size"), xm=("x","mean")).reset_index())
    t = t[t["size"] >= MINCELL]
    piv = t.pivot(index="subject", columns="q", values="mean").dropna()
    pivx = t.pivot(index="subject", columns="q", values="xm").reindex(piv.index)
    if len(piv) < MINAN:
        return dose_panel(ax, None, f"only {len(piv)} animals\nwith complete bins",
                          xlab, ylab, colour)
    # One VERY FAINT line per animal: joining each animal's bins keeps the within-animal
    # trajectory legible (which is what the paired test measures) without the dot cloud
    # reading as clutter. Kept deliberately low-contrast so the mean stays the figure.
    x = np.arange(piv.shape[1])
    for _, r in piv.iterrows():
        ax.plot(x, r.values, color="#9aa1a8", lw=.45, alpha=.30,
                solid_capstyle="round", zorder=1)
    ctr = piv.mean() if central == "mean" else piv.median()
    sem = piv.std(ddof=1) / np.sqrt(len(piv))
    ax.fill_between(x, (ctr - sem).values, (ctr + sem).values,
                    color=colour, alpha=.22, lw=0, zorder=2)
    ax.plot(x, ctr.values, color=colour, lw=2.0, zorder=3, solid_capstyle="round")
    ax.scatter(x, ctr.values, s=26, color=colour, ec="white", lw=1.0, zorder=4)
    ax.set_xticks(x)
    if binlabels:                      lbl = binlabels
    elif xfmt:                         # bins are within-animal quantiles, so the ordinal 1-5
        _v = pivx.mean().values         # means nothing on its own -- label each tick with the
        if xround:                      # value it covers, rounded for display only
            _v = np.round(_v / xround) * xround
        lbl = [xfmt.format(v) for v in _v]
    else:
        lbl = [str(i) for i in range(1, NQ+1)]
    ax.set_xticklabels(lbl, fontsize=6.5)
    ax.set_xlim(-.4, len(x) - .6); ax.set_xlabel(xlab); ax.set_ylabel(ylab)
    if ylim: ax.set_ylim(*ylim)
    ax.tick_params(labelsize=6.8)
    dif = (piv[piv.columns[-1]] - piv[piv.columns[0]]).dropna()
    p = stats.wilcoxon(dif).pvalue if len(dif) >= MINAN else np.nan
    out = dict(n_an=len(piv), med=ctr.values, p=float(p), note=note,
               dif=float(dif.mean() if central == "mean" else dif.median()))
    if paired_x: out["paired"] = _paired_x(d)
    return out

# ── outcome-first panels: group trials by WHAT HAPPENED, show the predictor's distribution ─
# The quintile panels ask "at this dose, how often did the animal wake?". These ask it
# backwards -- "on the trials that woke it, what was the state?" -- which is the comparison the
# paired statistic actually tests, and shows distributions rather than five summary points.
# Absolute delta is centred WITHIN animal (per-animal medians span 3,110-85,288, a 27x range,
# so pooling raw power would display between-animal spread, not the effect). NOTE: absolute and
# RELATIVE delta disagree about arousal (abs lower when aroused p=.011; rel higher p=.008) --
# abs_w4 is kept because that is what this panel has always reported, but the choice is a real
# one and belongs in Methods. Crowding is a fraction and needs no centring.
def load_F_violin():
    ok, p = have("delta")
    if not ok: return None, "missing prestim_delta_windows.parquet"
    d = pd.read_parquet(p)
    # ratio to the animal's OWN median (log10), not a within-animal centring of both arms:
    # centring each arm separately pinned both violins to zero and made a real -14% shift
    # look like no difference at all.
    d["v"] = np.log10(d.abs_w4) - np.log10(d.groupby("subject").abs_w4.transform("median"))
    return (d.rename(columns={"arousal": "aroused"})[["subject","v","aroused"]],
            f"n={len(d):,} NREM trials")

CTX_AREAS = ["VISp","VISl","VISam","VISa","VISpm","SSp","MOp","MOs","ACA","RSP"]

def load_I_violin():
    """Pre-stimulus cortical population rate, exactly as 03_arousal/
    rem_occlusion_arousal_from_r.ipynb reports it: ONE value per unique stimulus
    (animal x trial_time), averaged over cortical areas and probes. Collapsing matters --
    the raw table holds a row per region per probe, which would count 75 arousals as 352."""
    ok, p = have("remfr")
    if not ok: return None, "missing arousal_from_r_trials.parquet"
    pop = pd.read_parquet(p)
    for c in ("sep","region","state"): pop[c] = pop[c].astype(str)
    pop["subject"] = pop.sep.str.split("_discoflow").str[0]
    ctx = pop[pop.region.isin(CTX_AREAS) & pop.state.isin(["R","Arousal from R"])]
    evt = (ctx.groupby(["subject","trial_time","state"], observed=True)
              .pre_pop.mean().reset_index())
    evt["aroused"] = (evt.state == "Arousal from R").astype(int)
    # RAW Hz, not z: a paired plot already removes the between-animal spread (1.7-9.0 Hz) by
    # pairing, and z against the stayed mean would pin every "stayed" point to exactly 0,
    # making that column carry no information at all.
    return (evt.rename(columns={"pre_pop": "v"})[["subject","v","aroused"]],
            f"n={int((evt.aroused==0).sum()):,} / {int(evt.aroused.sum())} stimuli")

def violin_panel(ax, df, note, ylab, colour, labels=("stayed asleep","aroused"), minpos=3,
                 ylim=None, agg="median"):
    if df is None:
        ax.text(.5, .5, "awaiting\n" + note, transform=ax.transAxes, ha="center",
                va="center", fontsize=7, color="#9aa1a8")
        for sp in ax.spines.values(): sp.set_linestyle((0,(3,3))); sp.set_color("#c9ced4")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_ylabel(ylab); return None
    d = df.dropna(subset=["v"])
    grp = [d.loc[d.aroused == k, "v"].values for k in (0, 1)]
    vp = ax.violinplot(grp, positions=[0, 1], widths=.78, showextrema=False)
    for body, cc in zip(vp["bodies"], [colour, C_AR]):
        body.set_facecolor(cc); body.set_alpha(.26); body.set_edgecolor(cc); body.set_lw(.8)
    for k, cc in zip((0, 1), [colour, C_AR]):
        v = grp[k]; q1, md, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([k, k], [q1, q3], color=cc, lw=1.6, solid_capstyle="round", zorder=4)
        ax.scatter([k], [md], s=26, color=cc, ec="white", lw=1.0, zorder=5)
    # how each animal is summarised BEFORE pairing -- mean reproduces the published
    # rem_occlusion test (10/15, p=.022); median gives 9/15, p=.064 on the same data.
    _a = (lambda v: v.mean()) if agg == "mean" else (lambda v: v.median())
    rows = [(_a(g.loc[g.aroused == 0, "v"]), _a(g.loc[g.aroused == 1, "v"]))
            for _, g in d.groupby("subject", observed=True)
            if (g.aroused == 1).sum() >= minpos and (g.aroused == 0).sum() >= minpos]
    out = dict(note=note, n_trials=len(d))
    if rows:
        A = np.array(rows)
        for a, b in A:
            ax.plot([0, 1], [a, b], color="#9aa1a8", lw=.5, alpha=.45, zorder=2)
        ax.scatter(np.zeros(len(A)), A[:, 0], s=7, color="#6a6a6a", alpha=.75, lw=0, zorder=3)
        ax.scatter(np.ones(len(A)),  A[:, 1], s=7, color="#6a6a6a", alpha=.75, lw=0, zorder=3)
        dif = A[:, 1] - A[:, 0]
        p = stats.wilcoxon(dif).pvalue if len(dif) >= MINAN else float("nan")
        out.update(n_an=len(A), dif=float(np.median(dif)),
                   n_lower=int((dif < 0).sum()), p=float(p))
        ax.text(.5, .98, f"{out['n_lower']}/{len(A)} animals, p={p:.3g}",
                transform=ax.transAxes, ha="center", va="top", fontsize=6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_xlim(-.6, 1.6); ax.set_ylabel(ylab, fontsize=7); ax.tick_params(labelsize=6.5)
    if ylim: ax.set_ylim(*ylim)
    return out


# ── paired estimation plot (Gardner-Altman): what the test actually tests ────────────────
# A violin of pooled trials hides these effects, because the effect is not a split between two
# distributions -- it is a small, CONSISTENT per-animal shift. Trial-level overlap is near
# total (pre-stim delta: AUROC .45, d=-.18), yet 15/21 animals move the same way. So plot the
# animals: one line per animal from its own "stayed" to its own "aroused" value, with the
# bootstrapped paired difference and its 95% CI on a floating axis beside it.
def paired_panel(ax, df, note, ylab, colour, labels=("stayed","aroused"), minpos=3,
                 agg="median", nboot=5000, seed=0, show_delta=False):
    if df is None:
        ax.text(.5, .5, "awaiting\n" + note, transform=ax.transAxes, ha="center",
                va="center", fontsize=7, color="#9aa1a8")
        for sp in ax.spines.values(): sp.set_linestyle((0,(3,3))); sp.set_color("#c9ced4")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_ylabel(ylab); return None
    d = df.dropna(subset=["v"])
    _a = (lambda v: v.mean()) if agg == "mean" else (lambda v: v.median())
    rows = [(_a(g.loc[g.aroused == 0, "v"]), _a(g.loc[g.aroused == 1, "v"]))
            for _, g in d.groupby("subject", observed=True)
            if (g.aroused == 1).sum() >= minpos and (g.aroused == 0).sum() >= minpos]
    if len(rows) < MINAN:
        return paired_panel(ax, None, f"only {len(rows)} paired animals", ylab, colour)
    A = np.array(rows); dif = A[:, 1] - A[:, 0]
    for (a, b), dn in zip(A, dif < 0):                      # colour each animal by direction
        ax.plot([0, 1], [a, b], color=(colour if dn else "#b9bec4"), lw=.8,
                alpha=(.75 if dn else .55), zorder=2, solid_capstyle="round")
    ax.scatter(np.zeros(len(A)), A[:, 0], s=13, color="#6a6a6a", ec="white", lw=.4, zorder=3)
    ax.scatter(np.ones(len(A)),  A[:, 1], s=13, color=C_AR,     ec="white", lw=.4, zorder=3)
    for k, v in ((0, A[:, 0]), (1, A[:, 1])):               # group mean as a short bar
        ax.plot([k - .17, k + .17], [v.mean()] * 2, color="#1a1a1a", lw=1.6, zorder=4)
    p = stats.wilcoxon(dif).pvalue
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_xlim(-.5, 1.5); ax.set_ylabel(ylab, fontsize=7); ax.tick_params(labelsize=6.5)
    ax.text(.5, 1.0, f"{int((dif<0).sum())}/{len(A)} animals, p={p:.3g}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=6.2)
    # CI is still computed (it belongs in the legend) but not drawn -- the paired lines are
    # the panel; a bootstrap violin beside them was extra furniture, not extra information.
    rng = np.random.default_rng(seed)
    bs = dif[rng.integers(0, len(dif), (nboot, len(dif)))].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    if show_delta:
        ins = ax.inset_axes([.80, 0, .20, 1], transform=ax.transAxes)
        ins.axhline(0, color="#c9ced4", lw=.6)
        ins.plot([0, 0], [lo, hi], color="#1a1a1a", lw=1.4, solid_capstyle="round")
        ins.scatter([0], [dif.mean()], s=16, color="#1a1a1a", zorder=5)
        ins.set_xlim(-.9, .9); ins.set_xticks([]); ins.tick_params(labelsize=5.6)
        ins.yaxis.tick_right(); ins.set_facecolor("none")
        for sp in ("top","left","bottom"): ins.spines[sp].set_visible(False)
    return dict(note=note, n_an=len(A), dif=float(dif.mean()), ci=(float(lo), float(hi)),
                n_lower=int((dif < 0).sum()), p=float(p))


# ── figure ──────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(9.2, 7.4), dpi=170)
gs = fig.add_gridspec(3, 4, width_ratios=[1.62, 1, 1, 1], height_ratios=[1, 1, 1],
                      wspace=.46, hspace=.40,
                      left=.045, right=.985, top=.95, bottom=.065)
# ── column 0: mechanistic ensemble schematics, dot counts taken from the REAL popclass
#    fractions (animal-averaged, bs1sd threshold) rather than invented. Early circle holds the
#    neurons active in 0-100 ms (early-only + persisters) on a bed of ongoers; late circle
#    holds persisters (joined to their early selves), newcomers, dropouts and the same ongoers.
POPCLASS = f"{R_STATS}/popclass/popclass_data.csv"
CLR = dict(early="#EC5F8A", pers="#5CC98E", new="#4DD0E1", ong="#F5A623", drop="#FFFFFF")

def _popclass_fracs():
    if not os.path.exists(POPCLASS): return None
    d = pd.read_csv(POPCLASS)
    d = d[d.metric.isin(["early_only_bs1sd","persister_bs1sd","newcomer_bs1sd","ongoer_bs1sd"])]
    a = (d.groupby(["metric","state","subject"]).value_mean.mean().reset_index()
           .groupby(["metric","state"]).value_mean.mean().unstack())
    KEY = {"early_only_bs1sd":"early", "persister_bs1sd":"pers",
           "newcomer_bs1sd":"new", "ongoer_bs1sd":"ong"}
    return {s: {KEY[k]: float(a.loc[k, s]) for k in a.index} for s in a.columns}

def _pack(n, rng, r=1.0, mind=.26, tries=400):
    """Rejection-sample n points inside a unit circle, roughly evenly spaced."""
    pts = []
    for _ in range(n):
        for _ in range(tries):
            v = rng.uniform(-1, 1, 2)
            if v[0]**2 + v[1]**2 > (r - .07)**2: continue
            if all((v[0]-p[0])**2 + (v[1]-p[1])**2 > mind**2 for p in pts): pts.append(v); break
        else:
            pts.append(v)
    return np.array(pts) if pts else np.zeros((0, 2))

def schematic_panel(ax, state, title, edge, fr, nresp=20, legend=False):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for s in ax.spines.values(): s.set_visible(False)
    if fr is None:
        ax.text(.5, .5, title + "\nensemble schematic", transform=ax.transAxes, ha="center",
                va="center", fontsize=7.5, color="#9aa1a8"); return None
    f = fr[state]
    tot = f["early"] + f["pers"] + f["new"]
    n_eo, n_pe, n_nw = (max(1, int(round(nresp * f[k] / tot))) for k in ("early","pers","new"))
    n_og = max(1, int(round(nresp * f["ong"] / max(1e-6, 1 - f["ong"]))))
    rng = np.random.default_rng(7)
    CX, R = (-1.12, 1.12), 1.0
    for cx in CX:
        ax.add_patch(mpl.patches.Circle((cx, 0), R, fc="#fafafa", ec=edge, lw=1.1, zorder=1))
    # persister lanes: same y left and right, so the join is horizontal
    ys = np.linspace(-.66, .66, n_pe) + rng.uniform(-.07, .07, n_pe)
    for y in ys:
        hw = np.sqrt(max(R**2 - y**2, .01)) - .12
        x1, x2 = CX[0] + rng.uniform(-.55, .88) * hw, CX[1] - rng.uniform(-.55, .88) * hw
        ax.plot([x1, x2], [y, y], color=CLR["pers"], lw=.7, alpha=.55, zorder=2)
        for x in (x1, x2):
            ax.scatter(x, y, s=15, color=CLR["pers"], ec="white", lw=.4, zorder=4)
    def strew(cx, spec):
        pts = _pack(sum(c for c, _ in spec), rng)
        i = 0
        for c, col in spec:
            for _ in range(c):
                if i >= len(pts): break
                x, y = pts[i]; i += 1
                ax.scatter(cx + x * (R - .14), y * (R - .14), s=15, color=col, zorder=4,
                           ec="#9aa1a8" if col == "#FFFFFF" else "white", lw=.45)
    strew(CX[0], [(n_eo, CLR["early"]), (n_og, CLR["ong"])])
    strew(CX[1], [(n_nw, CLR["new"]), (n_eo, CLR["drop"]), (n_og, CLR["ong"])])
    ax.text(CX[0], -1.03, "early\n0-100 ms", ha="center", va="top", fontsize=5.8, color="#555")
    ax.text(CX[1], -1.03, "late\n100-400 ms", ha="center", va="top", fontsize=5.8, color="#555")
    ax.text(0, 1.03, title, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=edge)
    # frame hugs the circles: aspect="equal" means every unit of padding here is white space
    # circle diameter = 2 / y-range * row height, so every unit of vertical padding here is
    # paid for in circle size. Keep it as tight as the two title lines and labels allow.
    ax.set_xlim(-2.20, 2.20); ax.set_ylim(-1.30, 1.52)
    return dict(early=n_eo, pers=n_pe, new=n_nw, ong=n_og)

def class_legend(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.set_anchor("N")
    items = [("early-only responder","early"), ("persisting responder","pers"),
             ("newcomer","new"), ("ongoer","ong"), ("dropout","drop")]
    xs = [.02, .265, .51, .655, .80]
    y = .93
    for (lab, k), x in zip(items, xs):
        ax.scatter(x, y, s=40, color=CLR[k], ec="#9aa1a8" if k == "drop" else "white", lw=.6)
        ax.text(x + .028, y, lab, fontsize=7.6, va="center", ha="left", color="#2b2b2b")


FR = _popclass_fracs()
schem = {}
for r, (st, lab, edge) in enumerate([("W","A · wake","#1a1a1a"), ("N","B · NREM",C_N),
                                     ("R","F · REM",C_R)]):
    axs = fig.add_subplot(gs[r, 0])

    schem[st] = schematic_panel(axs, st, lab, edge, FR)
if FR is not None:
    class_legend(fig.add_subplot(gs[0, 1:]))

res = {}
specs = [
    (1, 1, "C", load_C, "", "", C_N, None, {}),
    (1, 2, "D", load_D, "OFF onset (ms)", "cortical reach", C_N, None,
     dict(xfmt="{:.0f}", xround=10)),
    (1, 3, "E", load_E, "pre-stimulus SWA (quintile)", "P(arousal)", C_N, None,
     dict(central="mean", paired_x=True)),
    (2, 1, "G", load_G, "", "", C_R, None, {}),
    (2, 2, "H", load_H, "fraction of neurons crowded", "cortical reach", C_R, None,
     dict(xfmt="{:.2f}")),
    (2, 3, "I", load_I, "fraction of neurons crowded", "P(arousal)", C_R, None,
     dict(central="mean", paired_x=True, xfmt="{:.2f}")),
]
for r, c, L, loader, xl, yl, col, ylim, kw in specs:
    ax = fig.add_subplot(gs[r, c])
    try:    df, note = loader()
    except Exception as ex: df, note = None, f"{type(ex).__name__}: {str(ex)[:40]}"
    if L in ("C", "G"):
        res[L] = traj_panel(ax, df, note, col, note if df is not None else "")
    else:
        res[L] = dose_panel(ax, df, note, xl, yl, col, ylim=ylim, **kw)
    p = ax.get_position()
    fig.text(p.x0 - .038, p.y1 + .018, L, fontsize=11, fontweight="bold", va="bottom", color=INK)
plt.show()

print(f"ARTIFACT={ARTIFACT}\n")
print(f"{'panel':>6} {'status':>9} {'animals':>8} {'last-first':>11} {'p':>10}   note")
for L in "CDEGHI":
    r = res.get(L)
    if r is None: print(f"{L:>6} {'EMPTY':>9}")
    elif "band_means" in r:
        bm = "  ".join(f"{k}={v:+.3f}" for k, v in r["band_means"].items())
        print(f"{L:>6} {'traj':>9} {r['n_an']:>8}   {r['note']}\n{'':>17}{bm}")
    else:
        print(f"{L:>6} {'dose':>9} {r['n_an']:>8} {r['dif']:>+11.3f} {r['p']:>10.3g}   {r['note']}")
        q = r.get("paired")
        if q:
            print(f"{'':>6} {'paired':>9} {q['n_an']:>8} {q['dif']:>+11.3f} {q['p']:>10.3g}   "
                  f"x lower on aroused trials in {q['n_lower']}/{q['n_an']} animals (unbinned)")
if FR is not None:
    print("\nschematic dot counts (from popclass_data.csv, animal-averaged, bs1sd):")
    print(f"  {'state':>5} {'early-only':>11} {'persisting':>11} {'newcomer':>9} {'ongoer':>7}")
    for st in ("W","N","R"):
        f, n = FR[st], schem[st]
        print(f"  {st:>5} {n['early']:>5} ({f['early']:.3f}) {n['pers']:>4} ({f['pers']:.3f}) "
              f"{n['new']:>3} ({f['new']:.3f}) {n['ong']:>2} ({f['ong']:.3f})")

print("\nsources:")
for k in SRC:
    ok, p = have(k)
    print(f"  {'OK ' if ok else '-- '} {k:9s} {p.replace(MAN+'/','')}")
