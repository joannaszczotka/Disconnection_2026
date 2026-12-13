"""Allen dorsal-cortex film helpers for fig 5 panel B, EXTRACTED on 2026-11-03 from
notebooks/revision_reply/02_percolation_off/allen_brain_percolation.ipynb.

Four source cells, concatenated in dependency order and sliced short of the lines that
DRAW: the paths cell (OT / RT / PARC), the film cell (_film_data, _film_panel),
and the two data cells (_active_now for the NREM OFF strata, _active_rem for the REM
crowding bins). The source cells end by rendering demo figures; those lines are gone.

Two edits to the originals, both noted inline where they occur:
  * the paths cell's rcParams.update is dropped -- it set font.size 9.5 and dpi 120 for
    that notebook's full-page films and would leak into anything drawn afterwards;
  * the film cell's trailing _flash_film() demo call is dropped.

Exec'd into the caller's globals(), like the other _fig5 parts.
"""
import pandas as pd, numpy as np, json, os, warnings, time; warnings.filterwarnings("ignore")
import matplotlib as mpl, matplotlib.pyplot as plt
# rcParams line dropped on extraction: it set font.size 9.5 / dpi 120 for the
# source notebook's full-page films, which would leak into this figure.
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
REV = f"{MAN}/revision/outputs"
import sys as _sys; _sys.path.insert(0, f"{REPO}/code"); import config as _cfg
# OT was hardcoded to the RAW r_stats tree. OFF DETECTION is unwindowed, so the
# 200-220 ms artifact changes n_offs_total on 4.6% of trials and the stratum on
# ~1.2% -- the rendered timecourses are unaffected (causal half-Gaussian kernel,
# so bins before 195 ms are provably identical), but the ROW each trial lands in
# is not. Resolve through config (2026-10-28).
# off_qf, not off_lmm (2026-12-02). The stratum rule needs `ongoing_at_stim`, which only
# the quantile_fixed build carries; it is also the file fig5_mechanism.py panel B reads,
# and the point of the change is that both end up on ONE rule. Same trials, same keys.
OT=str(_cfg.R_STATS / "off_qf" / "off_lmm" / "inputs" / "off_truncation_aligned" / "per_trial.csv")
RT=f"{REV}/all_animals_responder_tc.parquet"; PARC=f"{REV}/dorsal_parcellation.npz"
SC={"noOFF":"#1a1a1a","atOnset":"#7048e8","eG":"#C7382D","lG":"#E0855A"}
SL={"noOFF":"no OFF","atOnset":"global OFF at onset","eG":"early global","lG":"late global"}
MODC={"flash":"#C7382D","click":"#2E8B8B","puff":"#B8860B"}; SEED={"flash":"VISp","click":"SSp","puff":"SSp"}
SYS={"VISp":"#C7382D","VISpm":"#C7382D","VISam":"#C7382D","VISa":"#C7382D","VISl":"#C7382D","VISrl":"#C7382D","VISal":"#C7382D",
 "SSp":"#2E8B8B","SSs":"#2E8B8B","AUD":"#2E8B8B","MOp":"#B8860B","MOs":"#B8860B","ACA":"#6C5CE0","RSP":"#6C5CE0","PL":"#6C5CE0","ORB":"#8a8a8a"}
print(f"paths set | {_cfg.describe().splitlines()[0]}\n  OT={OT}")

# ===== Flash percolation film — dense time, smooth colour =====
# Same 9 areas, same staged strata and per-stratum baseline as Fig S23, flash only.
# Two display changes:
#   * TIME: a frame every 10 ms (S22 jumps 30/50/70/100/140 and skips the onset sequence)
#   * COLOUR: each area's value is spread with a Gaussian (SMOOTH_UM) by normalised
#     convolution over the RECORDED areas only, so neighbouring recorded areas blend into
#     each other instead of meeting at a hard edge. Unrecorded cortex stays grey and gets
#     nothing. The data are still one value per area: the gradient is a display choice,
#     set SMOOTH_UM = 0 for the flat fills.
import json as _jf, sys as _sf
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap as _LSC
for _n, _c in {"ember":   ["#0d0202", "#4a0a0c", "#9e1a1a", "#e0402a", "#ff8c66", "#ffe1d1"],
               "glacier": ["#03071a", "#0b2a5c", "#1d5fae", "#4b9be0", "#a9d4ff", "#eef7ff"]}.items():
    if _n not in mpl.colormaps: mpl.colormaps.register(_LSC.from_list(_n, _c, N=256))

if "RT" not in globals():   # cold kernel: run the path/config cell from disk
    _nbf = _jf.load(open(f"{REPO}/notebooks/revision_reply/02_percolation_off/allen_brain_percolation.ipynb"))
    exec("".join(_nbf["cells"][1]["source"]), globals())

STIM_F    = "flash"
TS_F      = list(range(40, 161, 10))   # ms
SMOOTH_UM = 300                        # display blur between recorded areas; 0 = flat fills
BRAIN_WF  = 0.78                       # inches per brain
CMAP_F    = "magma"                    # also: ember, glacier, Reds, Purples (compared below)
ROWS_F    = [("atOnset", "OFF at onset"), ("w50_130", "early OFF"),
             ("w130_200", "late OFF"), ("noOFF", "no OFF"), ("wake", "wake")]

def _film_data(metric="hz"):
    """Strata + per-area timecourses for STIM_F; cached so re-rendering is instant.
    metric "hz": responders' mean evoked rate (s/n).  metric "active": % of responders
    active in the bin (nact/n), minus its own pre-stimulus level -> extra % recruited."""
    _key = (STIM_F, metric)
    if _key in globals().get("_FILM_CACHE", {}):
        return globals()["_FILM_CACHE"][_key]
    _sf.path.insert(0, f"{REPO}/code"); import config as _c
    Z = np.load(PARC, allow_pickle=True)
    L = Z["labels"]; ci = {int(k): v for k, v in _jf.loads(str(Z["codes"])).items()}
    code_ = {v: k for k, v in ci.items()}; res = float(Z["res"]) if "res" in Z else 25.0
    E = np.zeros(L.shape, bool)
    E[:-1] |= L[:-1] != L[1:]; E[1:] |= L[:-1] != L[1:]
    E[:, :-1] |= L[:, :-1] != L[:, 1:]; E[:, 1:] |= L[:, :-1] != L[:, 1:]
    E &= L > 0

    # ---- staged strata (as S22), cohort-filtered ----
    OWIN = [(50, 130), (130, 200)]
    ot = _c.select_cohort_by(pd.read_csv(OT), "subject", "experiment")
    N = ot[(ot.state == "N") & (ot.stimulus == STIM_F)].copy()
    N["sess"] = N.subject_expt_probe.str.rsplit("_", n=1).str[0]
    # koff counts REGIONS with an OFF, not probe x region rows. Detection runs on a
    # probe's POOLED population, so every region on that probe carries the same flag;
    # summing rows weighted a trial by how broadly its probes happened to sample and
    # pushed cvg above 1.0 (max 1.67) while it was still gated against 0.6 as if it
    # were a fraction. Regions over regions, one vote per region. Same fix as
    # fig5_mechanism.py (62f6837); this rule is meant to match it.
    # npre, 2026-12-02. It used to come from all_animals_off_periods.parquet -- the
    # REGION detector, a pre-2026-09-02 vintage that still carries Rambo -- while koff
    # came from the PROBE detector, so one stratum rule was assembled from two unrelated
    # OFF definitions. `ongoing_at_stim` answers the same question from the same file as
    # koff, and sharpens it: the old npre counted regions whose first OFF began before
    # 50 ms, the new one counts regions with an OFF already UNDERWAY at the stimulus.
    # noOFF tightens with it -- a trial with no truncating OFF but an OFF ongoing at the
    # stimulus is not a no-OFF trial -- and onmed now takes each region's own first
    # onset before the median, so the probe x region row weighting is gone from it too.
    # off_lmm and off_qf key identically here -- same 6,735 NREM trials at ns>=3 over
    # flash+click+puff, both post-stimulus-time-fix -- so nothing moves at the merge.
    # MEASURED 2026-12-02, the whole change together: 1,765 of those trials (26.2%)
    # change stratum.
    #     noOFF     3,174 -> 1,996  (-37.1%)
    #     atOnset     246 ->   845  (+243%)
    #     w50_130     599 ->   584
    #     w130_200    632 ->   531
    #     o (undrawn) 2,084 -> 2,779
    # Almost all of it is the noOFF boundary: 789 trials leave noOFF for the undrawn
    # bucket because one region's OFF was ongoing at the stimulus though none truncated
    # the response, and 433 leave for atOnset. The no-OFF row is the reference every
    # other row is read against, so it loses a third of its trials; nothing enters it
    # that was not there before, bar 44 returning from atOnset.
    N["has"] = N.has_truncating_off_5_200.astype(bool)
    N["ong"] = N.ongoing_at_stim.astype(bool)
    _K = ["sess", "stimulus", "trial_time"]
    g = pd.concat([
        N.groupby(_K).region.nunique().rename("ns"),
        N[N.has].groupby(_K).region.nunique().rename("koff"),
        N[N.ong].groupby(_K).region.nunique().rename("npre"),
        N.groupby(_K + ["region"]).first_off_onset_ms_5_200.min()
          .groupby(_K).median().rename("onmed"),
    ], axis=1).reset_index()
    g[["koff", "npre"]] = g[["koff", "npre"]].fillna(0)
    g = g[g.ns >= 3].copy()
    g["cvg"], g["pre_cov"] = g.koff/g.ns, g.npre/g.ns
    g["tt"] = g.trial_time.round(2)
    def _s(pc, npre, cv, koff, on):
        if pc >= 0.6 and npre >= 3: return "atOnset"
        if cv == 0 and npre == 0:   return "noOFF"
        if cv >= 0.6 and koff >= 3:
            for a, b in OWIN:
                if a <= on < b: return f"w{a}_{b}"
        return "o"
    g["st"] = [_s(*v) for v in zip(g.pre_cov, g.npre, g.cvg, g.koff, g.onmed)]
    R = pd.read_parquet(RT); R = R[R.stimulus == STIM_F].copy()
    R["rate"] = R.s/R.n if metric == "hz" else 100*R.nact/R.n; R["tt"] = R.trial_time.round(2)
    R = R.merge(g[["sess", "stimulus", "tt", "st"]], on=["sess", "stimulus", "tt"], how="inner")
    W = pd.read_parquet(WRT)        # via _tc(), so it matches RT's vintage
    W = W[W.stimulus == STIM_F].copy(); W["rate"] = W.sr/W.nr if metric == "hz" else 100*W.nactr/W.nr

    ROWS = [("wake", ""), ("noOFF", ""), ("atOnset", ""), ("w50_130", ""), ("w130_200", "")]
    tg = np.sort(R.bin_time.unique()); pb = (tg >= -0.2) & (tg < 0)
    AR = [a for a in code_ if a in R.region_base.unique()]
    def tc(a, s):
        d = W[W.region_base == a] if s == "wake" else R[(R.region_base == a) & (R.st == s)]
        if d.empty: return None
        v = d.groupby("bin_time").rate.mean().reindex(tg).values
        return v - np.nanmean(v[pb])
    TC = {(a, s): tc(a, s) for a in AR for s, _ in ROWS}
    vmax = float(np.nanpercentile([np.nanmax(TC[(a, s)]) for a in AR for s in ("wake", "noOFF")
                                   if TC[(a, s)] is not None], 85))
    D = dict(stim=STIM_F, L=L, code_=code_, res=res, E=E, g=g, tg=tg, AR=AR, TC=TC, vmax=vmax,
             label="responders' evoked firing (Hz)" if metric == "hz"
                   else "responders active above baseline (%)")
    globals().setdefault("_FILM_CACHE", {})[_key] = D
    return D

def _film_panel(fig, spec, D, cmap, gamma=1.0, vmin=0.0, rows=None, ts=None, colors=None):
    """Draw one film block (rows x time brains, row labels, ms titles) into SubplotSpec `spec`.
    Returns the colour norm, for a colourbar drawn by the caller.
    colors: {row key: label colour}, for rows other than the NREM strata (e.g. REM)."""
    ROWS = rows or ROWS_F; ts = ts or TS_F; cmap = plt.get_cmap(cmap)
    L, code_, res, E, tg, AR, TC, vmax = (D[k] for k in
        ("L", "code_", "res", "E", "tg", "AR", "TC", "vmax"))
    # ---- rendering: normalised convolution over recorded areas ----
    ctx = L > 0; sig = SMOOTH_UM/res
    def brain(vals):
        val = np.zeros(L.shape); m = np.zeros(L.shape)
        for a, v in vals.items():
            if np.isfinite(v): k = L == code_[a]; val[k] = max(v, 0); m[k] = 1
        if sig > 0:
            num = gaussian_filter(val*m, sig); den = gaussian_filter(m, sig)
            val = np.where(den > 1e-3, num/np.maximum(den, 1e-3), 0)
        rgba = np.zeros((*L.shape, 4)); rgba[ctx] = [.90, .91, .92, 1.]
        on = m > 0; rgba[on] = cmap(np.clip((val[on] - vmin)/(vmax - vmin), 0, 1)**gamma)
        rgba[E] = rgba[E]*0.55 + np.array([1, 1, 1, 1])*0.45   # faint area outlines
        return rgba
    def snap(a, s, t):
        v = TC.get((a, s)); return v[int(np.argmin(np.abs(tg - t/1000)))] if v is not None else np.nan
    SC = {"wake": "#111111", "noOFF": "#1a1a1a", "atOnset": "#7048e8",
          "w50_130": "#C7382D", "w130_200": "#E0855A", **(colors or {})}
    gs = spec.subgridspec(len(ROWS), len(ts), wspace=.03, hspace=.05)
    for r, (sk, sl) in enumerate(ROWS):
        for c, t in enumerate(ts):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(brain({a: snap(a, sk, t) for a in AR}), interpolation="bilinear")
            ax.set_axis_off()
            if r == 0: ax.set_title(f"{t}", fontsize=8.5, fontweight="bold", pad=3)
            if c == 0:
                ax.text(-.08, .5, sl.replace(" ", "\n", 1) if len(sl) > 7 else sl,
                        transform=ax.transAxes, va="center", ha="right", fontsize=8.5,
                        fontweight="bold", color=SC[sk], linespacing=1.1)
    return mpl.colors.PowerNorm(gamma, vmin, vmax)

def _film_colorbar(fig, rect, cmap, norm, label, gamma=1.0, vmin=0.0):
    cax = fig.add_axes(rect)
    fig.colorbar(plt.cm.ScalarMappable(cmap=plt.get_cmap(cmap), norm=norm), cax=cax,
                 extend="min" if vmin > 0 else "neither",
                 orientation="horizontal").set_label(label, fontsize=7.5)
    if gamma != 1:   # PowerNorm bunches ticks at the low end; space them evenly along the bar
        cax.set_xticks(np.unique(np.round(vmin + np.linspace(0, 1, 5)**(1/gamma)*(norm.vmax - vmin))))
    cax.tick_params(labelsize=6.5)
    return cax

def _flash_film(cmap=None, rows=None, stats=True, metric="hz", data=None, gamma=1.0, vmin=0.0,
                letter=None, title=None, title_color="#111111"):
    """data: a dict shaped like _film_data()'s, to render precomputed values instead.
    gamma > 1 keeps low values dark (colour = (value/cap)**gamma; the colourbar is warped to match).
    vmin: colour floor -- everything at or below it gets the bottom colour of the scale.
    letter/title: optional panel letter and stimulus name, top left."""
    D = data or _film_data(metric); cmap = cmap or CMAP_F; ROWS = rows or ROWS_F
    L, g, AR, vmax = D["L"], D["g"], D["AR"], D["vmax"]
    bh = BRAIN_WF*L.shape[0]/L.shape[1]
    fig = plt.figure(figsize=(len(TS_F)*BRAIN_WF + 1.3, len(ROWS)*bh + 1.0), dpi=150)
    outer = fig.add_gridspec(1, 1, left=.085, right=.995, top=.93, bottom=.16)
    norm = _film_panel(fig, outer[0], D, cmap, gamma, vmin, ROWS)
    fig.text(.995, .965, "ms", ha="right", fontsize=8.5, fontweight="bold")
    if letter: fig.text(.005, .995, letter, ha="left", va="top", fontsize=14, fontweight="bold")
    if title: fig.text(.035 if letter else .005, .99, title, ha="left", va="top", fontsize=10.5,
                       fontweight="bold", color=title_color)
    _film_colorbar(fig, [.42, .075, .18, .022], cmap, norm, D["label"], gamma, vmin)
    plt.show()
    if not stats: return
    nt = g[g.st != "o"].st.value_counts()
    print(f"flash | {metric} | colour cap {vmax:.2f} | smoothing {SMOOTH_UM} um | areas {AR}")
    print("NREM flash trials per stratum:", nt.to_dict())

# the source cell drew a demo film here; dropped on extraction.


# ===== Flash film: % of neurons active NOW, above a shared baseline =====
# Same per-trial "active" rule and source as the cell above (active_timecourse.parquet),
# but a snapshot instead of a running total:
#   * value = % of the area's units above threshold IN THAT 5 ms BIN, pooled over the row's
#     trials, minus a baseline: the area's pre-stimulus (-200..0 ms) level in the same state.
#   * the baseline is SHARED: wake rows use wake's own; every NREM row uses the no-OFF NREM
#     trials' pre-stimulus level (UP state, ~3% of units). No row is corrected with its own
#     pre-stimulus period, which for OFF-at-onset trials is not neutral.
#   * a snapshot does not accumulate spontaneous crossings, so there is no drift to remove;
#     values below baseline (suppression) are clipped to 0 on the map and printed below.
#   * colour is gamma-compressed (GAMMA_I) so weak recruitment stays dark
import json as _ji, sys as _si
import numpy as np, pandas as pd

GAMMA_I = 2.0   # colour = (value/cap)**GAMMA_I: 5 pp of a ~9 pp cap renders at ~30% brightness; 1.0 = linear
ACT_PATH_I = f"{REV}/artifact_masked/active_timecourse.parquet"

if "_flash_film" not in globals():   # cold kernel: define the film cell without drawing it
    _nbi = _ji.load(open(f"{REPO}/notebooks/revision_reply/02_percolation_off/allen_brain_percolation.ipynb"))
    _FILM_NO_DRAW = True
    exec("".join(next(c for c in _nbi["cells"] if "def _flash_film" in "".join(c["source"]))["source"]), globals())
    _FILM_NO_DRAW = False

def _active_now():
    _key = ("active_now", STIM_F)
    if _key in globals().get("_FILM_CACHE", {}):
        return globals()["_FILM_CACHE"][_key]
    _si.path.insert(0, f"{REPO}/code"); import config as _c
    base = _film_data("hz")
    A = pd.read_parquet(ACT_PATH_I, filters=[("stimulus", "==", STIM_F)],
                        columns=["probe", "state", "region_base", "trial_time", "bin_time", "n_all", "n_above"])
    A = _c.select_cohort(A, "probe")
    A["sess"] = A.probe.astype(str).str.rsplit("_", n=1).str[0]
    A["tt"] = A.trial_time.round(2); A["bin_time"] = A.bin_time.astype(float).round(4)
    N = A[A.state == "N"].merge(base["g"][["sess", "tt", "st"]], on=["sess", "tt"], how="inner")
    A = pd.concat([N, A[A.state == "W"].assign(st="wake")], ignore_index=True)
    S = A.groupby(["region_base", "st", "bin_time"], observed=True)[["n_all", "n_above"]].sum()
    S["pct"] = 100*S.n_above/S.n_all
    pre = S[S.index.get_level_values("bin_time") < 0].groupby(level=[0, 1]).pct.mean()
    tg = np.round(np.arange(0.0025, 0.4, 0.005), 4)
    TC, BL = {}, {}
    for (a, s), d in S.groupby(level=[0, 1], observed=True):
        ref = "wake" if s == "wake" else "noOFF"
        if (a, ref) not in pre.index: continue
        BL[(a, s)] = pre[(a, ref)]
        TC[(a, s)] = d.droplevel([0, 1]).pct.reindex(tg).values - BL[(a, s)]
    AR = [a for a in base["AR"] if (a, "noOFF") in TC]
    vmax = float(np.nanpercentile([np.nanmax(TC[(a, s)]) for a in AR for s in ("wake", "noOFF")
                                   if (a, s) in TC], 85))
    D = dict(base, tg=tg, AR=AR, TC=TC, vmax=vmax, BL=BL,
             label="neurons active above 1 SD, above baseline (%)")
    globals().setdefault("_FILM_CACHE", {})[_key] = D
    return D



# ===== REM snapshot film by CROWDING: flash / click / puff, one composite =====
# Figure 14's measure and rendering, for REM. Rows are pre-stimulus crowding bins instead of
# OFF strata:
#   * crowding = frac50 from rebuttal_cache/crowding_per_trial.parquet (build_crowding_per_trial.py):
#     the fraction of the trial's neurons whose own -200..0 ms rate already sits >= halfway up
#     their WAKE evoked excursion (w_base + 0.5*(w_peak - w_base)), same stimulus
#   * terciles are cut WITHIN animal, pooling stimuli, on animals with >= 10 REM trials
#     (MIN_TR_R; Fig 5's REM cosine panel uses 24, which drops 3 more animals)
#   * value = % of the area's units above threshold (mean + 1 SD of the trial's own -1..0 s
#     baseline; REM has no UP-state selection) in each 5 ms bin, minus that ROW'S OWN
#     -200..0 ms level. Unlike Figure 14, the baseline is per row, not shared: crowding is
#     DEFINED by pre-stimulus firing, so crowded trials already sit higher before the
#     stimulus (VISp 8% vs 5% of units). Against a shared REM baseline that tonic offset reads
#     as recruitment -- +2 pp at 40 ms, and a flat +3 pp for click at every lag. The REM
#     pre-stimulus window holds no transient (the reason Figure 14 avoided own baselines was
#     the OFF sitting inside it at onset), so the row's own level is the right reference.
#   * colour: magma, GAMMA_I, one cap shared across the three stimuli
import json as _jr, inspect as _inr, sys as _sr
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt

_NBR = f"{REPO}/notebooks/revision_reply/02_percolation_off/allen_brain_percolation.ipynb"
if "_film_panel" not in globals() or "colors" not in _inr.signature(_film_panel).parameters:
    # cold kernel, or a kernel that ran the film cell before it took `colors`
    _cr = _jr.load(open(_NBR))["cells"]
    _FILM_NO_DRAW = True
    exec("".join(next(c for c in _cr if "def _flash_film" in "".join(c["source"]))["source"]), globals())
    _FILM_NO_DRAW = False
GAMMA_I = globals().get("GAMMA_I", 2.0)

_ADIR_R = f"{REV}/artifact_masked/"
CROWD_R = _ADIR_R + "rebuttal_cache/crowding_per_trial.parquet"
MIN_TR_R = 10                       # REM trials per animal (Fig 5 uses 24 = 3 x MINCELL)
_STIMS_R = [("A", "flash", "FLASH", "active_timecourse.parquet"),
            ("B", "click", "CLICK", "active_timecourse_click-puff.parquet"),
            ("C", "puff",  "PUFF",  "active_timecourse_click-puff.parquet")]
ROWS_R = [("Rhi", "high crowding"), ("Rmid", "mid crowding"), ("Rlo", "low crowding"),
          ("wake", "wake")]
_RCOL = {"Rhi": "#C1121F", "Rmid": "#D9646B", "Rlo": "#E8A3A6"}

def _rem_crowd_bins():
    """REM trials -> crowding tercile (within animal, stimuli pooled)."""
    cr = pd.read_parquet(CROWD_R, columns=["sess", "subject", "state", "stimulus", "trial_time", "frac50"])
    cr = cr[(cr.state.astype(str) == "R") & cr.stimulus.isin([s for _, s, _, _ in _STIMS_R])].copy()
    cr["tt"] = cr.trial_time.round(2)
    cr = cr.dropna(subset=["frac50"]).drop_duplicates(["sess", "stimulus", "tt"])
    cr = cr[cr.groupby("subject").subject.transform("size") >= MIN_TR_R]
    cr["st"] = cr.groupby("subject").frac50.transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=["Rlo", "Rmid", "Rhi"])).astype(str)
    return cr

def _active_rem(stim, path):
    _key = ("active_rem_crowd", stim)
    if _key in globals().get("_FILM_CACHE", {}):
        return globals()["_FILM_CACHE"][_key]
    _sr.path.insert(0, f"{REPO}/code"); import config as _c
    base = _film_data("hz")                       # parcellation + recorded-area list
    A = pd.read_parquet(path, filters=[("stimulus", "==", stim), ("state", "in", ["W", "R"])],
                        columns=["probe", "state", "region_base", "trial_time", "bin_time", "n_all", "n_above"])
    A = _c.select_cohort(A, "probe")
    A["sess"] = A.probe.astype(str).str.rsplit("_", n=1).str[0]
    A["tt"] = A.trial_time.round(2); A["bin_time"] = A.bin_time.astype(float).round(4)
    A["state"] = A.state.astype(str)
    cb = _rem_crowd_bins(); cb = cb[cb.stimulus == stim]
    R = A[A.state == "R"].merge(cb[["sess", "tt", "st", "frac50", "subject"]], on=["sess", "tt"], how="inner")
    A = pd.concat([R, A[A.state == "W"].assign(st="wake")], ignore_index=True)
    S = A.groupby(["region_base", "st", "bin_time"], observed=True)[["n_all", "n_above"]].sum()
    S["pct"] = 100*S.n_above/S.n_all
    pre = S[S.index.get_level_values("bin_time") < 0].groupby(level=[0, 1]).pct.mean()
    tg = np.round(np.arange(0.0025, 0.4, 0.005), 4)
    TC, BL = {}, {}
    for (a, s), d in S.groupby(level=[0, 1], observed=True):
        ref = pre.get((a, s))                  # the row's own pre-stimulus level
        if ref is None or not np.isfinite(ref): continue
        BL[(a, s)] = ref
        TC[(a, s)] = d.droplevel([0, 1]).pct.reindex(tg).values - ref
    AR = [a for a in base["AR"] if (a, "Rlo") in TC]
    vmax = float(np.nanpercentile([np.nanmax(TC[(a, s)]) for a in AR for s in ("wake", "Rlo")
                                   if (a, s) in TC], 85))
    tri = R.drop_duplicates(["sess", "tt"])
    D = dict(base, tg=tg, AR=AR, TC=TC, vmax=vmax, BL=BL, PRE=pre,
             ntr=tri.st.value_counts().to_dict(), nan=int(tri.subject.nunique()),
             frac=tri.groupby("st").frac50.mean().to_dict(),
             label="neurons active above 1 SD, above pre-stimulus (%)")
    globals().setdefault("_FILM_CACHE", {})[_key] = D
    return D
