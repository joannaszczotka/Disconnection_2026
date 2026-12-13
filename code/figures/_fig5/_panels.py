"""Assembly helpers for fig 5, EXTRACTED from cell 5 of mechanism_figure.ipynb
(2026-11-03). Everything BEFORE the figure itself: _dose_centred, _tidy,
_simplify_legend, _strip_notes, _placeholder, _neuron_table, panel_D, panel_E,
_load_G_tier, and the panel A import block.

The figure assembly that followed is NOT here -- it lives in fig5_mechanism.py, as the
flattened result of the notebook's v2/v3/FINAL/v4 patch chain rather than as another
link in it.

panel_D and panel_E draw the two rows dropped in v3 (ceiling ladder, preferential
inhibition). They are kept because restoring either is then a two-line change.
"""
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

import pathlib as _pl
_EI_ROOT=next(p for p in [_pl.Path(REPO), _pl.Path.cwd(), *_pl.Path.cwd().parents]
               if (p/"data"/"processed").is_dir())
# %% FIG 5 v2 — re-layout after PI comments ════════════════════════════════════════
#   1. conceptual summary (was A-C, top) moves to the BOTTOM and shrinks to a strip;
#   2. the NREM cosine legend goes INSIDE its axes, upper right (it sat on the traces);
#   3. REM stops mirroring NREM. Two rows: one excluding the alternatives the paragraph
#      argues against (saturation, preferential inhibition), one for the consequences of
#      crowding -- now with cortex AND brainstem cosine side by side.
#   d' vs crowding was dropped: it is fig S23E and says the same thing as F/G in another
#   currency.
#
# rows (12-col grid, so row widths can differ):
#   A B C      NREM, OFF-period timing
#   D E        REM, alternatives excluded
#   F G H I    REM, crowding and its consequences  (F cortex, G brainstem)
#   J K L      conceptual summary, half height
import os as _os, json as _json, glob as _glob, re, numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec

CM = 1/2.54
NRC, REC, CNC, INK, GREY = "#3B6FA8", "#C1121F", "#6B6B6B", "#1a1a1a", "#8a9098"
EXC_C, INH_C = "#C7382D", "#2E8B8B"

def _ensure_helpers():
    """cell 1 builds every loader and panel helper; run it on a cold kernel."""
    if "load_C" in globals() and "dose_panel" in globals(): return
    import nbformat
    _nb = nbformat.read(f"{REPO}/notebooks/revision_reply/15_mechanism_figure/"
                        "mechanism_figure.ipynb", as_version=4)
    _rc = dict(plt.rcParams); _show = plt.show; plt.show = lambda *a, **k: None
    try:
        exec(compile((_HERE / "_loaders.py").read_text(), "loaders", "exec"), globals())
    finally:
        plt.show = _show; plt.rcParams.update(_rc); plt.close("all")
_ensure_helpers()

def _pack(n, rng, r=1.0, mind=.26, tries=400):
    """Cell 1's packer, with its give-up path fixed.

    There, when `tries` rejection samples all fail the minimum-spacing test, the for/else
    appends `v` -- the last draw from the square [-1,1]^2, which is usually the sample that
    was just rejected FOR BEING OUTSIDE the circle. At nresp=44 that rarely fired; at 62 it
    fires often, which is why dropouts appeared outside the ring. Here spacing is relaxed
    instead, and the last resort is still a point inside the circle.
    """
    pts, lim = [], (r - .07)**2
    for _ in range(n):
        placed, m = False, mind
        for _relax in range(6):
            for _ in range(tries):
                v = rng.uniform(-1, 1, 2)
                if v[0]**2 + v[1]**2 > lim: continue
                if all((v[0]-p[0])**2 + (v[1]-p[1])**2 > m**2 for p in pts):
                    pts.append(v); placed = True; break
            if placed: break
            m *= .75
        if not placed:
            while True:
                v = rng.uniform(-1, 1, 2)
                if v[0]**2 + v[1]**2 <= lim: pts.append(v); break
    return np.array(pts) if pts else np.zeros((0, 2))

REVx = f"{MAN}/revision/outputs"
DISx = REPO
if "PROCESSED" not in globals():   # standalone; set when vendored into fig5_mechanism.py
    import sys as _sp; _sp.path.insert(0, f"{REPO}/code")
    from config import PROCESSED
BS_COS = f"{PROCESSED}/cosine_hybrid_per_trial_wtemplate_brainstem/per_trial_cosine.csv"
BS_READY = _os.path.exists(BS_COS)

def _wake_reach():
    """per-animal mean wake cortical reach, for the intact-ceiling line in B and H.
    Same product the sleep panels use (reach_per_trial), state W: 10,666 trials."""
    if "_WKR" in globals(): return globals()["_WKR"]
    r = pd.read_parquet(SRC["reach"])
    w = r[r.state.astype(str) == "W"]
    g = w.groupby(w.sess.astype(str).str.split("_").str[0]).p_bs.mean()
    globals()["_WKR"] = g
    return g

def _dose_centred(ax, d, xlab, ylab, col, nq=5, rnd=10, fmt="{:.0f}", edges=None):
    """Reach panels, centred WITHIN animal -- the quantity the LMM actually tests.

    The models are reach ~ predictor + (1|subject) + (1|session): random intercepts
    absorb each animal's baseline reach, so the fixed effect is the WITHIN-animal slope.
    Plotting raw reach instead showed that slope on top of a between-animal sd of ~0.12,
    which is as large as the effect, so 30-odd faint lines read as noise and the panel
    looked unconvincing despite p = 1e-65 (OFF onset) and p = 2e-8 (crowding).
    Centring each animal on its own mean removes exactly what the random intercept
    removes. The grand mean is printed so the absolute level is not lost.
    """
    d = d.dropna(subset=["x", "y"]).copy()
    # aggregate per ANIMAL, not per session. `sess` is subject_experiment and 12 animals
    # contribute two sessions (day1 and the _RT day), so grouping on sess counted them
    # twice: 34 "animals" for 22 real ones, and it flattered H (26/32 -> 16/22).
    # The LMM reports n_subjects = 22, which is what this now matches.
    d["subject"] = d.sess.astype(str).str.split("_").str[0]
    # Binning. Default is within-animal quantiles (the sample the LMM is fitted on);
    # only the TICK LABELS are rounded.
    #
    # `edges` switches to FIXED bins, which is what B uses so the axis reaches the early
    # OFF onsets. Quantile bins hide them: the detector window is 5-200 ms, so onsets run
    # 52.5-197.5, but only 10% of trials start before 90 ms and a quintile cannot resolve
    # them -- the lowest bin MEAN is 90, which is why the panel appeared to begin there.
    # Fixed edges were avoided originally because partly-populated bins drop whole animals
    # via the dropna below (that is real for H: 16/22 -> 10/20). Measured for B, it is
    # not: edges [50,80,110,140,170,200] keep 27 of 28 animals, with 459 trials in the
    # first bin. So B takes fixed edges and H stays on quantiles.
    if edges is not None:
        d = d[(d.x >= edges[0]) & (d.x < edges[-1])].copy()
        d["q"] = pd.cut(d.x, bins=edges, right=False, labels=False)
    else:
        d["q"] = d.groupby("subject").x.transform(
            lambda v: pd.qcut(v.rank(method="first"), nq, labels=False))
    piv = d.pivot_table(index="subject", columns="q", values="y",
                        aggfunc="mean").dropna()
    xmid = d.groupby("q").x.median().reindex(piv.columns)
    if edges is not None:
        # Label fixed bins by their LEFT EDGE, so the axis reads 50, 80, 110, ... and the
        # panel visibly starts where the detector does. Each point is the mean over
        # trials in [edge, next edge); bins are 30 ms wide. The within-bin median (70 for
        # the first bin) and the midpoint (65) both read as if the panel began later than
        # it does. Nothing can sit at exactly 50: the OFF window is 5-200 ms on a 5 ms
        # grid, so the earliest onset that exists is 52.5 ms.
        xmid = pd.Series(edges[:-1], index=range(len(edges) - 1)).reindex(piv.columns)
        rnd = 1
    cen = piv.sub(piv.mean(axis=1), axis=0)
    xs = np.arange(cen.shape[1])
    # per-animal lines removed: 22 centred traces crossing each other read as noise
    # and buried the mean. Spread is the IQR ribbon; consistency is the n/N count.
    q1, q3 = cen.quantile(.25), cen.quantile(.75)
    ax.fill_between(xs, q1.values, q3.values, color=col, alpha=.11, lw=0, zorder=2)
    m, se = cen.mean(), cen.sem()
    ax.fill_between(xs, m - se, m + se, color=col, alpha=.22, lw=0, zorder=4)
    ax.plot(xs, m.values, color=col, lw=1.9, zorder=5)
    ax.scatter(xs, m.values, s=15, color=col, ec="white", lw=.7, zorder=6)
    ax.axhline(0, color="#9aa0a6", lw=.6, ls=(0, (3, 2)), zorder=1)
    # wake, expressed in the same within-animal units: each animal's wake reach minus its
    # own sleep-state mean, then averaged. Shows how far the best bin gets toward intact.
    wk_stat = None
    try:
        wk = (_wake_reach().reindex(piv.index) - piv.mean(axis=1)).dropna()
        if len(wk) >= 5:
            wm, wse = float(wk.mean()), float(wk.sem())
            # band = SEM across animals, matching the data curve's band. Without it the
            # dashed line reads as an exact value rather than an estimate.
            ax.axhspan(wm - wse, wm + wse, color="#1a1a1a", alpha=.07, lw=0, zorder=2)
            ax.axhline(wm, color="#1a1a1a", lw=1.0, ls=(0, (5, 2)), zorder=3)
            ax.text(xs[-1], wm, "wake", fontsize=5.8, color="#1a1a1a",
                    va="bottom", ha="right", fontweight="bold")
            wk_stat = dict(mean=round(wm, 3), sem=round(wse, 3), n=int(len(wk)))
    except Exception:
        pass
    swing = m.iloc[-1] - m.iloc[0]
    nsame = int((np.sign(cen.iloc[:, -1] - cen.iloc[:, 0]) == np.sign(swing)).sum())
    # labels built FROM the surviving columns, so locator and label counts cannot
    # disagree -- that mismatch is what made B raise and fall back to a placeholder
    ax.set_xticks(xs)
    ax.set_xticklabels([fmt.format(round(v/rnd)*rnd) for v in xmid.values],
                       fontsize=5.8)
    # zoom to the mean trend; two extreme animals must not set the scale
    rlo = float(np.nanpercentile(cen.values, 4)); rhi = float(np.nanpercentile(cen.values, 96))
    pad = .16*(rhi - rlo)
    ax.set_ylim(min(rlo, float((m - se).min()) - pad),
                max(rhi, float((m + se).max()) + pad))
    ax.margins(x=.06)
    ax.set_xlabel(xlab, fontsize=6.6)
    ax.set_ylabel(ylab, fontsize=6.6)
    _frame(ax)
    return dict(swing=float(swing), animals=f"{nsame}/{len(cen)}", wake=wk_stat)

def _strip_notes(ax, keep=()):
    """traj_panel/dose_panel leave faint grey captions inside the axes. They are
    unreadable at this size and sit on top of the data, so drop them."""
    for t in list(ax.texts):
        s_ = t.get_text()
        if s_ in keep: continue
        col = t.get_color()
        if isinstance(col, str) and col.lower() in ("#9a9a9a", "#8a9098", "#aaa", "grey", "gray"):
            t.remove()
        elif s_.startswith(("cosine to", "grand ", "mean ")):
            t.remove()

def _simplify_legend(ax, loc="upper right", ncol=1):
    """strip parenthesised numbers from inherited labels, keeping the condition name."""
    h, l = ax.get_legend_handles_labels()
    lg = ax.get_legend()
    if lg is not None: lg.remove()
    if not h: return
    lab = [re.sub(r"\s*\([^)]*\)", "", x).strip() for x in l]
    ax.legend(h, lab, fontsize=4.9, frameon=False, ncol=ncol, loc=loc,
              handlelength=1.1, labelspacing=.26, borderpad=.15, handletextpad=.5)

def _sig_stars(ax):
    """Replace paired_panel's "15/21 animals, p=0.008" caption with a bracket + stars.

    paired_panel writes that caption as a TEXT ARTIST above the axes, not via set_title,
    so an earlier attempt to strip it with ax.set_title() was a silent no-op -- check both.
    """
    p = None
    t = ax.get_title()
    m = re.search(r"p\s*=\s*([0-9.eE+-]+)", t or "")
    if m: p = float(m.group(1))
    ax.set_title("")
    for a in list(ax.texts):                       # the caption may be an artist instead
        s_ = a.get_text()
        if "animals" in s_ or re.search(r"p\s*=\s*[0-9.]", s_):
            mm = re.search(r"p\s*=\s*([0-9.eE+-]+)", s_)
            if mm and p is None: p = float(mm.group(1))
            a.remove()
    if p is None: return None
    star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."
    xt = list(ax.get_xticks()); x0, x1 = (xt[0], xt[-1]) if len(xt) >= 2 else (0, 1)
    y0, y1 = ax.get_ylim(); yr = y1 - y0
    yb = y1 - .06*yr
    ax.plot([x0, x0, x1, x1], [yb - .025*yr, yb, yb, yb - .025*yr],
            color="#1a1a1a", lw=.9, clip_on=False, zorder=9)
    ax.text((x0 + x1)/2, yb + .012*yr, star, ha="center", va="bottom",
            fontsize=8.5 if star != "n.s." else 6.0, fontweight="bold",
            color="#1a1a1a", zorder=9)
    ax.set_ylim(y0, y1 + .10*yr)
    return star

def _tidy(ax, xs=6.4, ys=6.0, ts=5.8):
    """dose_panel/paired_panel/traj_panel set their own type sizes, tuned for a 3-panel
    row. At 4 panels per row they overflow into the neighbour, so clamp them here."""
    ax.xaxis.label.set_size(xs); ax.yaxis.label.set_size(ys)
    ax.yaxis.labelpad = 1.5; ax.xaxis.labelpad = 1.5
    ax.tick_params(labelsize=ts, length=2, width=.6)
    for t in ax.get_xticklabels() + ax.get_yticklabels(): t.set_fontsize(ts)
    if ax.get_title(): ax.set_title(ax.get_title(), fontsize=6.4)

def _frame(ax):
    for s in ax.spines.values(): s.set_color("#c8ccd0"); s.set_linewidth(.7)
    ax.tick_params(labelsize=6, length=2, width=.6)

def _placeholder(ax, title, note, col):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("#fbfcfd")
    for s in ax.spines.values():
        s.set_color(col); s.set_linewidth(.8); s.set_linestyle((0, (3, 2)))
    ax.text(.5, .60, title, transform=ax.transAxes, ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=col, linespacing=1.35)
    ax.text(.5, .25, note, transform=ax.transAxes, ha="center", va="center",
            fontsize=5.2, color=GREY, style="italic", linespacing=1.3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

# ── shared per-neuron table: occupancy vs own ceiling, with E/I ────────────────────
def _neuron_table():
    """per_neuron_state + 2 s ceiling + E/I (FSI for cortex, Lozano CCG for brainstem).
    Same construction as rem_dprime.ipynb so the numbers match fig S23."""
    if "_NTAB" in globals(): return globals()["_NTAB"]
    CEIL = "maxfr_2000ms_p999"
    tab = pd.read_parquet(f"{REVx}/rem_ceiling/per_neuron_state.parquet")
    s = pd.read_csv(f"{REVx}/max_fr_lookup.csv")
    l = pd.read_csv(f"{REVx}/max_fr_lookup_long.csv")
    mx = s.merge(l.drop(columns=[c for c in ["n_spikes", "mean_fr"] if c in l.columns]),
                 on=["subject_expt_probe", "cluster_ids"], how="outer")
    D = tab.merge(mx[["subject_expt_probe", "cluster_ids", CEIL]],
                  on=["subject_expt_probe", "cluster_ids"], how="left")
    D = D.rename(columns={CEIL: "ceiling"})
    D = D[(D.ceiling > 1) & (D.baseline > 0.05)].copy()
    D["occ"] = 100*D.baseline/D.ceiling
    fsi = _json.load(open(f"{DISx}/data/processed/fsi_clusters.json"))
    FSI = {k: set(int(x) for x in v) for k, v in fsi.items()}
    LOZ = {}
    for f in [f"{_EI_ROOT}/data/processed/ei_labels_ccg.parquet"]:
        # read_PARQUET: the path ends .parquet and pd.read_csv on it fails with
        # UnicodeDecodeError at byte 7 (the "PAR1" magic), which is what blanked
        # panels D and E on any cold kernel.
        _L = pd.read_parquet(f); _L = _L[_L.ei.isin(["excitatory", "inhibitory"])]
        LOZ.update({(r.sep, int(r.source)): ("inh" if r.ei == "inhibitory" else "exc")
                    for r in _L.itertuples()})
    import sys as _s; _s.path.insert(0, f"{MAN}/revision")
    from regions import CORTEX_SET as CX, BRAINSTEM_SET as BS
    def _ei(sep, cid, reg):
        if reg in CX: return "inh" if int(cid) in FSI.get(sep, set()) else "exc"
        return LOZ.get((sep, int(cid)))
    D["ei"] = [_ei(a, b, c) for a, b, c in
               zip(D.subject_expt_probe, D.cluster_ids, D.region_base)]
    D["tier"] = np.where(D.region_base.isin(CX), "cortex",
                         np.where(D.region_base.isin(BS), "brainstem", "other"))
    globals()["_NTAB"] = D
    return D

# ── D: headroom as the ceiling ladder (the d′ composite's panel A style) ─────────
# Every typed neuron ranked by its OWN demonstrated ceiling, with W / N / R pre-stimulus
# rates against it. The argument is the GAP between the REM trace and the filled ceiling.
# No E/I split here: the split is fig S23A's job, and two half-width sub-axes with their
# own titles crowded the row without changing the message.
def panel_D(ax):
    L = _neuron_table()
    piv = (L.pivot_table(index=["subject_expt_probe", "cluster_ids"],
                         columns="state", values="occ").reset_index())
    cei = (L.groupby(["subject_expt_probe", "cluster_ids"], as_index=False).ceiling.first())
    piv = piv.merge(cei, on=["subject_expt_probe", "cluster_ids"])
    Ls = piv.dropna(subset=["W", "N", "R", "ceiling"]).sort_values("ceiling").reset_index(drop=True)
    x = np.arange(len(Ls)); win = max(5, len(Ls)//40)
    ax.fill_between(x, 0, Ls.ceiling, color="#e9edf1", lw=0,
                    label="demonstrated ceiling")
    ax.plot(x, Ls.ceiling, color="#9aa7b4", lw=.7)
    for st, col, lab in (("W", "#1a1a1a", "wake"), ("N", NRC, "NREM"), ("R", REC, "REM")):
        v = (Ls.ceiling*Ls[st]/100).values
        sm = pd.Series(v).rolling(win, center=True, min_periods=max(1, win//8)).mean()
        ax.plot(x, sm.values, color=col, lw=1.2, label=lab)
    ax.set_xlim(0, len(Ls)); ax.set_ylim(0, float(np.percentile(Ls.ceiling, 99)))
    ax.set_xlabel("neuron, ranked by its own ceiling", fontsize=6.4)
    ax.set_ylabel("firing rate (Hz)", fontsize=6.4)
    ax.legend(fontsize=6.4, frameon=False, loc="upper left", handlelength=1.4,
              labelspacing=.34, borderpad=.2, handletextpad=.6)
    _frame(ax)
    return dict(n=int(len(Ls)), rempct=round(float(Ls.R.median()), 1),
                wpct=round(float(Ls.W.median()), 1))

# ── E: preferential inhibitory recruitment is not the explanation ────────────────
# ONE claim, pooled: if reduced brainstem responsiveness in REM were caused by inhibitory
# neurons being driven harder, the inhibitory distribution would sit to the RIGHT of the
# excitatory one. It sits to the left. Per-nucleus breakdown is fig S24 -- the main figure
# only needs the summary, and 12 labelled rows were unreadable at this size.
def panel_E(ax):
    from scipy.stats import mannwhitneyu, gaussian_kde
    D = _neuron_table()
    bs = D[(D.tier == "brainstem") & D.ei.notna() & D.state.isin(["W", "R"])]
    n = (bs.groupby(["subject_expt_probe", "cluster_ids", "ei", "state"],
                    as_index=False).baseline.mean())
    p = n.pivot_table(index=["subject_expt_probe", "cluster_ids", "ei"],
                      columns="state", values="baseline").dropna().reset_index()
    p = p[(p.W > .05) & (p.R > .05)].copy()
    p["lr"] = np.log2(p.R/p.W)
    LO, HI = -3.2, 3.2
    xs = np.linspace(LO, HI, 320)
    out = {}
    for ei, col, sgn, nm in (("exc", EXC_C, +1, "excitatory"),
                             ("inh", INH_C, -1, "inhibitory")):
        v = p.loc[p.ei == ei, "lr"].dropna().values
        v = v[(v > LO) & (v < HI)]
        if len(v) < 20: continue
        d = gaussian_kde(v, bw_method=.30)(xs); d /= d.max()
        ax.fill_between(xs, 0, sgn*d, color=col, alpha=.88, lw=0, zorder=3)
        ax.plot(xs, sgn*d, color="white", lw=.7, zorder=4)
        med = float(np.median(v)); out[ei] = (round(med, 3), int(len(v)))
        ax.plot([med]*2, [0, sgn*.95], color=INK, lw=1.3, zorder=6)
        ax.text(med + .12, sgn*.60, f"{med:+.2f}", fontsize=6.0, color=INK,
                fontweight="bold", ha="left", va="center", zorder=7)
        ax.text(LO + .12, sgn*.86, nm, fontsize=5.8, color=col,
                fontweight="bold", ha="left",
                va="center", zorder=7)
    ax.axvline(0, color="#5a6570", lw=1.0, ls=(0, (3, 2)), zorder=5)
    ax.text(0, 1.10, "wake", fontsize=5.2, color="#5a6570",
            ha="center", va="bottom")
    pe = p.loc[p.ei == "exc", "lr"]; pi = p.loc[p.ei == "inh", "lr"]
    p_more = mannwhitneyu(pi, pe, alternative="greater").pvalue
    p_less = mannwhitneyu(pe, pi, alternative="greater").pvalue
    ax.set_xlim(LO, HI); ax.set_ylim(-1.18, 1.18); ax.set_yticks([])
    ax.set_xlabel("pre-stimulus firing,  log$_2$(REM / wake)", fontsize=6.6)
    ax.text(.985, .975, "BRAINSTEM", transform=ax.transAxes, ha="right", va="top",
            fontsize=6.2, fontweight="bold", color=REC)
    ax.text(.985, .885, f"p={p_less:.0e}", transform=ax.transAxes, ha="right",
            va="top", fontsize=5.6, color=INK, fontweight="bold")
    _frame(ax)
    out["p_less"] = float(p_less); out["p_more"] = float(p_more)
    return out


def _load_G_tier(path):
    """load_G, but scored on a different cosine product (same grid, same processing)."""
    # swap the source only. _cos_table reassigns COSCOLS/COSTIME on every call, and
    # blanking them here is what raised KeyError: 'Column not found: None'.
    keep = SRC["cos_wake"]
    try:
        SRC["cos_wake"] = path
        return load_G()
    finally:
        SRC["cos_wake"] = keep


# ── panel A (heatmaps + ridges) comes from 04_rem_crowding ────────────────────
# Imported, not copied: fig5_panelA_pub takes fig/subplot_spec and renders in place,
# the same contract figS19a/b use for the S18 composite. A copy here would drift from
# the version in rem_panelC_orderings.ipynb the first time either changed.
# COST: it needs PC, which needs the psth_cache build (~3 min on a cold kernel).
_PA = f"{REPO}/notebooks/revision_reply/04_rem_crowding"
if "ensure_perneuron" not in globals():
    exec(open(f"{_PA}/_shared_builds.py").read(), globals())
ensure_perneuron(); ensure_raw()
if "ensure_panelC" not in globals():
    exec(open(f"{_PA}/_panelC_orderings.py").read(), globals())
ensure_panelC()
