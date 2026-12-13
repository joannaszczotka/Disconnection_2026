"""
Fig S23 - cortical spread of the sensory-evoked response across OFF-period strata.

One composite, three film blocks on the Allen dorsal cortical surface:

    A  FLASH      B  CLICK      C  PUFF

Rows are wake and four NREM strata defined on the per-trial OFF detections: no OFF,
an OFF already underway at stimulus onset, and early- and late-global OFFs (an OFF in
>=60% of regions with median onset 50-130 and 130-200 ms). Columns are time after the
stimulus. Colour is the percentage of an area's responders active above 1 SD in each
5 ms bin, minus one shared pre-stimulus baseline per state - wake against its own,
every NREM stratum against the no-OFF stratum - so a value reads as extra recruitment
rather than as absolute activity. The colour cap is shared across the three stimuli so
the blocks compare directly, and colour is gamma-compressed (GAMMA) so weak
recruitment stays dark rather than washing out the strong rows.

Values below baseline (suppression) clip to 0 on the map and are printed instead.

Harvested 2026-10-31 from notebooks/revision_reply/02_percolation_off/
allen_brain_percolation.ipynb, cells 1 (paths), 26 (film machinery), 36 (the
active-now measure) and 38 (the three-stimulus composite). Changes on the way in:
paths resolve through config instead of the notebook's hardcoded bootstrap and its
cold-kernel exec-the-notebook trick, the per-cell draw calls are dropped so importing
this module renders nothing, and the figure is saved rather than only shown. The
analysis is unchanged.

Cohort: DISCO_COHORT via config.select_cohort, applied on `probe`. Run with
DISCO_COHORT=standard.
Artifact: inputs resolve under config.REVISION_OUT, so DISCO_ARTIFACT selects the
raw or masked tree. OFF DETECTION is unwindowed, so the 200-220 ms artifact moves
~1.2% of trials between strata; the rendered timecourses are unaffected because the
smoothing kernel is causal and bins before 195 ms are provably identical.

Inputs:
  <revision>/active_timecourse.parquet             code/preprocessing/build_active_timecourse.py
  <revision>/active_timecourse_click-puff.parquet  code/preprocessing/build_active_timecourse.py
  <revision>/dorsal_parcellation.npz               NO PRODUCER (pure anatomy; ships as-is)
  <revision>/all_animals_responder_tc.parquet      VESTIGIAL, see below
  <revision>/all_animals_wake_resp_tc.parquet      VESTIGIAL, see below

WHAT ACTUALLY DRAWS THE PANEL. Every plotted value comes from active_timecourse.parquet.
_active_now() calls _film_data() but returns dict(base, ..., TC=TC, ...), which OVERWRITES
base["TC"] -- so the timecourse built from the two all_animals_*_tc files is computed and
then discarded. They survive only in the legacy tc() path, which the published composite
replaced. Verified 2026-11-02 by rendering the figure from the recovered producer's output
instead (DISCO_S22_TC=new): the two PNGs are byte-identical, same md5.

The consequence is worth stating plainly, because the provenance audit got it wrong:
this figure is NOT blocked by the two 30 MB orphan timecourses. Nor, since 2026-12-02, by
all_animals_off_periods.parquet: the strata used to take `npre` from that producerless
500 KB file and everything else from the per-trial table, and now take both from the
per-trial table. Every input this figure reads has a producer.
  data/r_stats/off_qf/off_lmm/inputs/off_truncation_aligned/per_trial.csv
                                                   (code/preprocessing/build_off_strata.py)

Outputs:
  figures/<artifact>/figS23_cortical_spread_off_strata.{png,pdf}
"""
import os
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import config as _cfg
from config import R_STATS, FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)
_c = _cfg                      # the notebook cells refer to the module as _c

MAN = str(_P(__file__).resolve().parents[3])
# off_qf, not off_lmm (2026-12-02). The stratum rule needs `ongoing_at_stim`, which only
# the quantile_fixed build carries; it is also the file fig5_mechanism.py panel B reads,
# and the point of the change is that both end up on ONE rule. Same trials, same keys.
OT  = str(R_STATS / "off_qf" / "off_lmm" / "inputs" / "off_truncation_aligned" / "per_trial.csv")

# This figure is unavoidably MIXED across the artifact axis, and saying so is better
# than hiding it. The active-now timecourses exist ONLY under artifact_masked/ -- they
# were built after the mask and never backfilled to raw. The OFF periods, the responder
# timecourses and the parcellation exist ONLY in the raw tree: the first two have no
# producer to rebuild them with (see code/qc/audit_data_provenance.py) and the third is
# pure anatomy, a label image that no stimulus artifact can touch. _art() therefore
# resolves each input where it actually is and prints what it chose, so a reader of the
# log knows which half came from where instead of inferring it from DISCO_ARTIFACT.
_PROV = {}

def _art(name):
    cand = _cfg.REVISION_OUT / name
    if cand.exists():
        _PROV[name] = "masked" if _cfg.REVISION_OUT != _cfg.SHARED_REVISION_OUT else "raw"
        return str(cand)
    _PROV[name] = "raw (no masked build)"
    return str(_cfg.SHARED_REVISION_OUT / name)

REV  = str(_cfg.REVISION_OUT)

# DISCO_S22_TC selects which responder-timecourse product feeds the NREM and wake rows.
#   "old" (default)  the August all_animals_* files, which is what the published panel
#                     used. They have NO producer of their own; the one that made them
#                     was lost.
#   "new"             code/preprocessing/build_responder_timecourse.py, the recovered
#                     producer. It reproduces the old files EXACTLY on the sessions whose
#                     trial times have not moved, but it is a newer vintage: 38 of 42
#                     sessions shifted 1.6-37 ms under the 2026-09-02 stimulus-time
#                     correction, and an `extended` build covers 50 sessions, not 42.
# The switch exists so the two can be rendered side by side before either is adopted.
_TC_SRC = os.environ.get("DISCO_S22_TC", "new").strip().lower()
if _TC_SRC not in ("old", "new"):
    raise SystemExit(f"DISCO_S22_TC must be old|new, got {_TC_SRC!r}")
_TCDIR = _P(_cfg.REVISION_OUT) / "responder_timecourse"

def _tc(state):
    """Path to the responder timecourse for 'N' or 'W', per DISCO_S22_TC."""
    if _TC_SRC == "old":
        return _art("all_animals_responder_tc.parquet" if state == "N"
                    else "all_animals_wake_resp_tc.parquet")
    name = ("responder_timecourse_nrem.parquet" if state == "N"
            else "responder_timecourse_wake.parquet")
    # Same fallback _art() uses: prefer the artifact-specific tree, else the shared raw
    # one. The old all_animals_* files exist ONLY in the raw tree, so a masked render has
    # always read them from there; the new product must resolve the same way or the two
    # are not comparable.
    for d in (_P(_cfg.REVISION_OUT) / "responder_timecourse",
              _P(_cfg.SHARED_REVISION_OUT) / "responder_timecourse"):
        if (d / name).exists():
            return str(d / name)
    raise SystemExit(f"DISCO_S22_TC=new but {name} is in neither tree -- run "
                     f"code/preprocessing/build_responder_timecourse.py first")

RT   = _tc("N")
PARC = _art("dorsal_parcellation.npz")

# ============================================================================
# film machinery (notebook cell 26)
# ============================================================================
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
# the notebook named this loop variable _c, which shadows the config alias of the same
# name once both live in one module; renamed on harvest, nothing else changed
for _cmap_name, _cmap_cols in {
        "ember":   ["#0d0202", "#4a0a0c", "#9e1a1a", "#e0402a", "#ff8c66", "#ffe1d1"],
        "glacier": ["#03071a", "#0b2a5c", "#1d5fae", "#4b9be0", "#a9d4ff", "#eef7ff"]}.items():
    if _cmap_name not in mpl.colormaps:
        mpl.colormaps.register(_LSC.from_list(_cmap_name, _cmap_cols, N=256))

STIM_F    = "flash"
TS_F      = list(range(40, 161, 10))   # ms
SMOOTH_UM = 300                        # display blur between recorded areas; 0 = flat fills
BRAIN_WF  = 0.78                       # inches per brain
CMAP_F    = "magma"                    # also: ember, glacier, Reds, Purples (compared below)
ROWS_F    = [("atOnset", "OFF at onset"), ("w50_130", "early OFF"),
             ("w130_200", "late OFF"), ("noOFF", "no OFF"), ("wake", "wake")]

# ── the OFF-onset BIN RULE of each stratum, drawn as a grey rule under its brains ────────
# Transcribed from _film_data's classifier below, so the figure states the window a trial
# had to fall in to join a row instead of leaving the reader to infer it from the label:
#     atOnset   pre_cov >= .6 and npre >= 3, where npre counts regions with an OFF
#               already UNDERWAY at the stimulus (ongoing_at_stim). Its window therefore
#               ends at 0 ms and lies entirely before the first frame at 40 ms, so there
#               is no bar to draw: it was dropped from ONSET_RULE on 2026-12-02, when
#               npre moved onto the same detector as koff. Until then npre counted
#               regions whose first OFF began before 50 ms and the bar ran to 50.
#     w50_130   50 <= onmed < 130    } tested only after atOnset has had its chance, so the
#     w130_200  130 <= onmed < 200   } three windows tile without overlapping at 50.
# atOnset, noOFF and wake have no drawable onset window and get no bar.
#   TS_F stops at 160 ms, so the late-OFF rule runs past the last frame. The bar extends at
# most HALF A FRAME STEP beyond the outermost frame centres -- further would point at a
# frame position that does not exist -- and an end stopped that way is marked with a
# chevron, so a bar that ends at the film edge is never read as the RULE ending there.
ONSET_RULE = {"w50_130": (50.0, 130.0), "w130_200": (130.0, 200.0)}
RULE_COL   = "#9a9a9a"
RULE_FS    = 6.2

def _film_data(metric="hz"):
    """Strata + per-area timecourses for STIM_F; cached so re-rendering is instant.
    metric "hz": responders' mean evoked rate (s/n).  metric "active": % of responders
    active in the bin (nact/n), minus its own pre-stimulus level -> extra % recruited."""
    _key = (STIM_F, metric)
    if _key in globals().get("_FILM_CACHE", {}):
        return globals()["_FILM_CACHE"][_key]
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
    W = pd.read_parquet(_tc("W"))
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

def _film_panel(fig, spec, D, cmap, gamma=1.0, vmin=0.0, rows=None, ts=None):
    """Draw one film block (rows x time brains, row labels, ms titles) into SubplotSpec `spec`.
    Returns the colour norm, for a colourbar drawn by the caller."""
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
          "w50_130": "#C7382D", "w130_200": "#E0855A"}
    # hspace .05 -> .30: at .05 the inter-row gap is ~0.003 of figure height and the
    # bin-rule labels under each stratum cannot be drawn at a legible size (the guard
    # in _draw_rule_bars omitted them outright). .30 gives ~0.013, which fits ~5.5 pt.
    gs = spec.subgridspec(len(ROWS), len(ts), wspace=.03, hspace=.30)
    _axrow = {}
    for r, (sk, sl) in enumerate(ROWS):
        for c, t in enumerate(ts):
            ax = fig.add_subplot(gs[r, c])
            _axrow.setdefault(sk, []).append(ax)
            ax.imshow(brain({a: snap(a, sk, t) for a in AR}), interpolation="bilinear")
            ax.set_axis_off()
            if r == 0: ax.set_title(f"{t}", fontsize=8.5, fontweight="bold", pad=3)
            if c == 0:
                ax.text(-.08, .5, sl.replace(" ", "\n", 1) if len(sl) > 7 else sl,
                        transform=ax.transAxes, va="center", ha="right", fontsize=8.5,
                        fontweight="bold", color=SC[sk], linespacing=1.1)
    _draw_rule_bars(fig, _axrow, ts)
    return mpl.colors.PowerNorm(gamma, vmin, vmax)

def _draw_rule_bars(fig, axrow, ts):
    """A faint grey rule under each stratum's brains, spanning its OFF-onset bin rule.

    Placed by a linear fit of frame time -> axes centre in FIGURE coordinates, so it
    extrapolates honestly past the outermost frames instead of clamping silently. Labels sit
    BELOW the bar, centred on each end: beside the ends they collide either with the bar
    itself or with the colourbar strip, and the bar occupies the whole span between its own
    labels, so there is no free horizontal space by construction.

    THE VERTICAL PLACEMENT IS MEASURED, NOT A CONSTANT. This film packs its rows at
    hspace=.05, perhaps a fifth of the gap the fig-5 version has, and a fixed offset that
    cleared the row there landed the bar and its labels on top of the NEXT row's brains
    here. So each bar is positioned inside the gap between its own row and the one below --
    found from the other rows' extents rather than from the row index, since the drawn set
    can change -- and the type is scaled to that gap. If the gap is too small for even the
    minimum size the bar is drawn without labels and the fact is printed, rather than
    writing numbers over the brains.
    """
    tsf = np.asarray(ts, float)
    step = (tsf[1] - tsf[0]) if tsf.size > 1 else 10.0
    ext = {k: (min(p.y0 for p in (a.get_position() for a in v)),
               max(p.y1 for p in (a.get_position() for a in v)))
           for k, v in axrow.items() if v}
    fig_h = fig.get_size_inches()[1]
    for key, (e0, e1) in ONSET_RULE.items():
        axs = axrow.get(key)
        if not axs:
            continue
        pos = [a.get_position() for a in axs]
        m, b = np.polyfit(tsf, np.array([(p.x0 + p.x1)/2 for p in pos]), 1)
        lo, hi = m*(tsf[0] - step/2) + b, m*(tsf[-1] + step/2) + b
        x0 = lo if e0 is None else m*e0 + b
        x1 = hi if e1 is None else m*e1 + b
        c0, c1 = (e0 is None) or (x0 < lo), (e1 is None) or (x1 > hi)
        x0, x1 = max(x0, lo), min(x1, hi)

        y0 = ext[key][0]
        below = [t for _k, (_b, t) in ext.items() if _k != key and t < y0]
        gap = (y0 - max(below)) if below else .012      # bottom row: free space underneath
        yb = y0 - .30*gap
        ln = mpl.lines.Line2D([x0, x1], [yb, yb], color=RULE_COL, lw=1.3, zorder=8,
                              solid_capstyle="butt")
        ln.set_transform(fig.transFigure); fig.add_artist(ln)

        fs = min(RULE_FS, .42*gap*72*fig_h)             # text height <= 42% of the gap
        if fs < 3.6:
            print(f"  !! {key}: gap {gap:.4f} too small for a legible rule label "
                  f"(would be {fs:.1f} pt) -- bar drawn, numbers omitted")
            continue
        for xe, ve, cl, side in ((x0, e0, c0, "left"), (x1, e1, c1, "right")):
            tx = "" if ve is None else f"{ve:.0f}"
            if cl:
                tx = ("\u2039" + tx) if side == "left" else (tx + "\u203a")
            fig.text(xe, yb - .12*gap, tx, ha="center", va="top",
                     fontsize=fs, color="#777777", zorder=9)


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


# ============================================================================
# the active-now measure (notebook cell 36)
# ============================================================================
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
ACT_PATH_I = _art("active_timecourse.parquet")

def _active_now():
    _key = ("active_now", STIM_F)
    if _key in globals().get("_FILM_CACHE", {}):
        return globals()["_FILM_CACHE"][_key]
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


# ============================================================================
# the three-stimulus composite (notebook cell 38)
# ============================================================================
# ===== Snapshot film (Figure 13) for FLASH / CLICK / PUFF: one composite, magma, shared scale =====
# Same measure as Figure 13: % of the area's units above threshold in each 5 ms bin, minus
# one shared pre-stimulus baseline per state (wake: wake's own; NREM: no-OFF NREM trials).
# OFF strata are built per stimulus by the film cell. The colour cap is shared across the
# three stimuli so they compare directly.
import json as _j3, matplotlib as mpl, matplotlib.pyplot as plt, numpy as np

_ADIR = ""          # _art() returns a full path
_STIMS3 = [("A", "flash", "FLASH", "active_timecourse.parquet"),
           ("B", "click", "CLICK", "active_timecourse_click-puff.parquet"),
           ("C", "puff",  "PUFF",  "active_timecourse_click-puff.parquet")]
print("  " + _cfg.describe().splitlines()[0])
for _k, _v in _PROV.items():
    print(f"  [{_v:22s}] {_k}")

_mag = mpl.colormaps["magma"]
_TCOL = {"flash": _mag(.30), "click": _mag(.55), "puff": _mag(.75)}

_STIM_SAVE, _PATH_SAVE = STIM_F, ACT_PATH_I
_D3 = {}
try:
    for _, stim, _, f in _STIMS3:
        STIM_F, ACT_PATH_I = stim, _art(f)
        _D3[stim] = _active_now()
finally:
    STIM_F, ACT_PATH_I = _STIM_SAVE, _PATH_SAVE
_VMAX3 = max(d["vmax"] for d in _D3.values())

# one composite: three film blocks stacked, one shared colourbar
_L3 = _D3["flash"]["L"]; _bh = BRAIN_WF*_L3.shape[0]/_L3.shape[1]
_blk = len(ROWS_F)*_bh                         # inches of brains per block
_W = len(TS_F)*BRAIN_WF + 1.3; _H = 3*_blk + 3*.45 + .9
fig = plt.figure(figsize=(_W, _H), dpi=150)
_top, _bot, _gap = 1 - .40/_H, .80/_H, .45/_H
_outer = fig.add_gridspec(3, 1, left=.085, right=.995, top=_top, bottom=_bot, hspace=.55/_blk)
for k, (letter, stim, title, _) in enumerate(_STIMS3):
    norm = _film_panel(fig, _outer[k], dict(_D3[stim], vmax=_VMAX3), "magma", GAMMA_I)
    _bb = _outer[k].get_position(fig)
    fig.text(.005, _bb.y1 + .30/_H, letter, ha="left", va="top", fontsize=14, fontweight="bold")
    fig.text(.035, _bb.y1 + .28/_H, title, ha="left", va="top", fontsize=10.5,
             fontweight="bold", color=_TCOL[stim])
    fig.text(.995, _bb.y1 + .28/_H, "ms", ha="right", va="top", fontsize=8.5, fontweight="bold")
_film_colorbar(fig, [.42, .30/_H, .18, .10/_H], "magma", norm, _D3["flash"]["label"], GAMMA_I)
_SUF = "" if _TC_SRC == "old" else "_newtc"
png = FIG_DIR / f"figS23_cortical_spread_off_strata{_SUF}.png"
pdf = FIG_DIR / f"figS23_cortical_spread_off_strata{_SUF}.pdf"
fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
print(f"\nSaved: {png}\nSaved: {pdf}")

print(f"shared colour cap {_VMAX3:.1f} pp (own caps: "
      + ", ".join(f"{s} {_D3[s]['vmax']:.1f}" for _, s, _, _ in _STIMS3) + ")")
_T3 = [40, 70, 100, 130, 160]
for _, stim, title, _ in _STIMS3:
    D = _D3[stim]; vals = []
    for sk in ("noOFF", "wake"):
        v = D["TC"].get(("VISp", sk))
        if v is not None:
            vals.append(f"{sk} " + " ".join(f"{v[int(np.argmin(np.abs(D['tg'] - t/1000)))]:+.1f}" for t in _T3))
    print(f"  {title:5s} VISp at {_T3} ms:  " + " | ".join(vals))
