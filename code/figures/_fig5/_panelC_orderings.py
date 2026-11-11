"""Panel C of the REM figure, with the row ORDERING as a parameter.

EXTRACTED 2026-10-29 from `rem_dprime.ipynb` cell 46 (`# @PANEL_C`). The drawing is
unchanged -- same selection, same per-neuron normalisation, same colormap, same
figure size -- so this reproduces that panel byte-for-byte when called with
order="crowding". The only thing lifted out is `_o`, the row order.

Exec'd into globals() the same way `_shared_builds.py` is, and for the same reason:
it builds on the matrices that file leaves in the caller's namespace (Wm, RAWm,
times, pre, band).

    if "ensure_panelC" not in globals():
        exec(open(".../_panelC_orderings.py").read(), globals())
    ensure_panelC(); draw_panelC("latency")

DIFFERENCE FROM cell 46, deliberate, two of them:

  1. COHORT. `psth_cache.parquet` is the 31-animal superset and `_shared_builds.py`
     applies no cohort filter, so cell 46 draws whatever is in the cache. Here the
     neuron index is passed through `config.select_cohort` (keyed on the `probe`
     index level), so the panel follows DISCO_COHORT like every other figure.

  2. DEAD CODE DROPPED. Cell 46 carries a copy of panel A's ceiling/ladder build and
     loads `empirical_dprime_full.parquet` for an AUROC strip; neither is drawn by
     panel C -- the d'/AUROC strips moved to row E. Not reproduced.
"""
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import uniform_filter1d

# VENDORED 2026-11-03 into code/figures/_fig5/ so fig5_mechanism.py needs nothing from
# notebooks/. The only edit to the original is this path: it was an absolute literal
# pointing at the repo's code/ directory, which is now two levels up from this file.
import os as _os_pc
_PC_CFG_PATH = _os_pc.path.join(
    _os_pc.path.dirname(_os_pc.path.dirname(_os_pc.path.dirname(_os_pc.path.abspath(__file__)))),
    "code")

# colour key, matching the rest of the REM figure
_PC_EXC, _PC_INH, _PC_WK = "#3B6EA5", "#C7382D", "#3A3A3A"


def _pc_cohort_mask(index):
    """Keep the neurons whose `probe` index level is in DISCO_COHORT."""
    import sys as _s
    if _PC_CFG_PATH not in _s.path:
        _s.path.insert(0, _PC_CFG_PATH)
    import cohort as _co
    probes = index.get_level_values("probe").astype(str)
    return np.array([_co.in_cohort(p) for p in probes]), _co.COHORT


# cell 46's tier rule, kept verbatim. regions.py carries no thalamus set, so the
# thalamic nuclei stay an explicit literal here as they are there.
_PC_TH = {"PO","MD","VPM","VPL","LD","LP","LGd","LGv","VAL","VM","PF","CL","CM","PCN",
          "PVT","RT","MGv","MGm","MGd","MH","LH"}
_PC_SUBDIV = r"^(SC(dg|dw|ig|iw|op|sg|zo)|IC[cde])$"


def _pc_tiers(index):
    """region_base + tier per neuron, looked up from per_neuron_state by (probe, cluster).

    Imported BY PATH from the repo's canonical regions.py rather than through
    sys.path: cell 46 inserts `revision/` and relies on `regions` resolving to the
    shim there, which only works if nothing else has already bound that name.
    """
    import importlib.util as _ilu, re as _re
    _spec = _ilu.spec_from_file_location("_pc_regions", f"{_PC_CFG_PATH}/regions.py")
    _m = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_m)
    _CX, _BS = _m.CORTEX_SET, _m.BRAINSTEM_SET

    reg = (pd.read_parquet(PNS, columns=["subject_expt_probe", "cluster_ids", "region_base"])
             .drop_duplicates(["subject_expt_probe", "cluster_ids"])
             .set_index(["subject_expt_probe", "cluster_ids"])["region_base"])
    k = pd.MultiIndex.from_arrays([index.get_level_values("probe"),
                                   index.get_level_values("cluster_ids")])
    r = reg.reindex(k).to_numpy()

    def _tier(x):
        if x in _CX: return "cortex"
        if x in _PC_TH: return "thalamus"
        if x in _BS or _re.match(_PC_SUBDIV, str(x)): return "brainstem"
        return "other"

    return r, np.array([_tier(x) for x in r])


def build_panelC(stimulus=None):
    """One row per neuron: the selection, the normalised matrices and both sort keys.

    Selection, verbatim from cell 46 when `stimulus` is None: a neuron appears once,
    under the stimulus that drove its largest baseline-subtracted wake peak in
    0-200 ms. Normalisation is by that neuron's own ABSOLUTE wake peak (not
    baseline-subtracted), which is why the resting level reads as a fraction well
    below 1 rather than as 0.

    `stimulus="flash"|"click"|"puff"` instead keeps every wake-responder row for THAT
    stimulus. That is a different population, not a subset of the pooled one: the
    pooled panel shows each neuron under its best stimulus, so a neuron that responds
    to all three appears once there and three times across the three per-stimulus
    panels. Row counts therefore do not add up to the pooled n, and should not.
    """
    _bW = Wm.loc[:, pre].mean(axis=1)
    _pk = (Wm.sub(_bW, axis=0)).loc[:, band].max(axis=1)
    if stimulus is None:
        _sel = _pk.groupby(level=["probe", "cluster_ids"]).idxmax().values
    else:
        _lvl = list(Wm.index.names).index("stimulus")
        _sel = [k for k in Wm.index if k[_lvl] == stimulus]
        if not _sel:
            raise ValueError(f"stimulus={stimulus!r} matched no rows; have "
                             f"{sorted(set(Wm.index.get_level_values('stimulus')))}")
    _absPk = Wm.loc[:, band].max(axis=1)

    keepN = [k for k in _sel if k in set(RAWm["W"].index)]
    RN = {k: v.loc[keepN] for k, v in RAWm.items()}

    # cohort filter -- the one thing cell 46 does not do
    msk, cohort_name = _pc_cohort_mask(RN["W"].index)
    n0 = len(RN["W"])
    RN = {k: v[msk] for k, v in RN.items()}
    print(f"cohort {cohort_name}: {n0:,} -> {len(RN['W']):,} neurons "
          f"({n0 - len(RN['W']):,} dropped)")

    RAW = {k: np.asarray(RN[k].values, float) for k in ["W", "N", "R"]}
    ix = RN["W"].index
    den_peak = _absPk.reindex(ix).to_numpy()[:, None]                    # ABSOLUTE wake peak
    base_w   = _bW.reindex(ix).to_numpy()[:, None]                       # wake baseline
    den_exc  = _pk.reindex(ix).to_numpy()[:, None]                       # wake EXCURSION
    FRc = {k: v / den_peak for k, v in RAW.items()}                      # default scale

    # ── sort key 1 · crowding = REM resting level, as a fraction of own wake peak ──
    crowd = np.nanmean(FRc["R"][:, pre], axis=1)

    # ── sort key 2 · latency = time of the wake peak, 0-250 ms ────────────────────
    # measured on the same smoothed trace the heatmap draws, so a row's bright band
    # and its latency cannot disagree; baseline-subtracted, because the peak of the
    # RAW trace in a high-baseline neuron is not where its response is.
    lw = (times >= 0) & (times < 0.25)
    _w = uniform_filter1d(np.asarray(RN["W"].values, float), 5, axis=1, mode="nearest")
    _w = _w - np.nanmean(_w[:, pre], axis=1, keepdims=True)
    _wl = np.where(np.isfinite(_w[:, lw]), _w[:, lw], -np.inf)
    lat_ms = np.where(np.isfinite(_wl).any(axis=1),
                      times[lw][np.argmax(_wl, axis=1)] * 1000, np.nan)

    region, tier = _pc_tiers(RN["W"].index)
    _tc = pd.Series(tier).value_counts().to_dict()
    print("  tiers:", {k: int(v) for k, v in _tc.items()})

    return dict(RN=RN, FRc=FRc, RAW=RAW, den_peak=den_peak, den_exc=den_exc,
                base_w=base_w, crowd=crowd, lat_ms=lat_ms, n=len(RN["W"]),
                region=region, tier=tier)


# every key a drawing call may reach for; a PC built by an older version of this
# file is missing some of them, and a stale one must rebuild rather than KeyError
# halfway through a figure.
_PC_KEYS = {"RN", "FRc", "RAW", "den_peak", "den_exc", "base_w",
            "crowd", "lat_ms", "n", "region", "tier"}


_PC_CACHE = {}


def ensure_panelC(force=False, stimulus=None):
    """Build (or reuse) PC. `stimulus` selects a per-stimulus population; the result
    is cached per stimulus so switching back and forth costs nothing."""
    global PC
    key = stimulus
    cached = _PC_CACHE.get(key)
    stale = cached is None or not _PC_KEYS <= set(cached)
    if force or stale:
        _PC_CACHE[key] = build_panelC(stimulus=stimulus)
    PC = _PC_CACHE[key]
    return PC


# Every row has to be put on a common scale or the panel is a map of which neurons
# fire fast, not of what the states do to them. WHICH scale is a scientific choice,
# so the options are named, documented and switchable rather than implicit.
NORMS = {
    # key: (label, default CMAX)
    #
    # wake_peak -- FR / max(FR_wake). Denominator is ABSOLUTE, so a neuron's resting
    #   level is part of its own scale and REM's raised baseline stays visible as
    #   brightness. This is what makes the crowding panel show crowding. Cost: a row's
    #   CONTRAST depends on its baseline:peak ratio, so a high-baseline neuron reads as
    #   uniformly bright whether or not it responds.
    "wake_peak": ("fraction of own absolute wake peak", 1.15),
    #
    # wake_excursion -- (FR - baseline_wake) / (peak_wake - baseline_wake). 1.0 means
    #   "one full wake response above wake baseline". This is the manuscript's crowding
    #   index C on the same axis as the response, so REM resting level and REM response
    #   are directly comparable: a row whose REM pre-stimulus band sits near 1.0 has its
    #   own response excursion already used up by intrinsic firing.
    "wake_excursion": ("wake-evoked excursions above wake baseline", 1.5),
    #
    # z -- (FR - mean_pre) / sd_pre, per state, against that state's OWN pre-stimulus.
    #   Equalises the noise floor by construction, so brightness is DETECTABILITY rather
    #   than rate. It deliberately removes crowding (the baseline is subtracted in every
    #   state), which makes it the complement to the two above, not a replacement.
    "z": ("z vs own pre-stimulus (per state)", 8.0),
    #
    # own_excursion -- (FR - that STATE's own baseline) / (wake peak - wake baseline).
    #   Numerator is state-specific, denominator is fixed at the wake excursion, so the
    #   colour means ONE thing -- evoked response magnitude -- and 1.0 is "a full
    #   wake-sized response". Zero is that state's own resting level, so it does NOT
    #   smuggle in crowding: a state that simply fires more or less overall sits at zero
    #   either way, and only a genuine departure from its own baseline shows.
    #   This is the quantity `_shared_builds` already reports as "RESPONSE peak retained
    #   (own-baseline removed): NREM 134%  REM 38%", so a panel on this scale and the
    #   numbers quoted in the text are finally the same measurement.
    "own_excursion": ("evoked response (own baseline), in wake-response units", 1.5),
    #
    # raw_hz -- firing rate in Hz, no normalisation, no reference state at all. The
    #   elevated REM baseline is visible as literally what it is. CMAX is taken from
    #   the data (p95) because the population spans ~0.05 to >100 Hz and a fixed
    #   ceiling would either clip most rows or black out all of them.
    #   COST, and it is severe: row brightness is dominated by each neuron's ABSOLUTE
    #   rate, so the panel mostly shows which neurons fire fast. The evoked modulation
    #   (wake 6.6 -> 11.1 Hz) is ~14% of a 0-32 Hz scale, so the latency diagonal
    #   largely disappears. Honest, but it answers "who fires fast", not "who responds".
    "raw_hz": ("firing rate (Hz)", None),
    #
    # own_peak -- (FR - own baseline) / (own peak - own baseline), PER STATE. Every row
    #   peaks at exactly 1.0 in every state, so amplitude is removed by construction and
    #   the only thing left in the picture is SHAPE: how long the response stays high.
    #   A response that is cut short reads as a narrow bright band next to wake's wide
    #   one, which amplitude-preserving scales cannot show -- there, a short strong
    #   response and a long weak one look equally bright.
    "own_peak": ("response time course (fraction of own peak, per state)", 1.0),
    #
    # diff_wake -- (state - its own baseline) MINUS (wake - wake baseline), in wake-
    #   excursion units. Zero means "same response as wake at this moment". Negative
    #   means the response is missing relative to wake AT THAT TIME, which is what an
    #   interrupted response looks like: ~0 early, then negative once the OFF period
    #   bites. Wake's own panel is identically zero, which is the reference, not a bug.
    "diff_wake": ("response minus wake response (wake-excursion units)", 1.0),
}


def _pc_matrices(norm):
    """The three state matrices on the requested scale."""
    if norm not in NORMS:
        raise KeyError(f"norm must be one of {sorted(NORMS)}, got {norm!r}")
    if norm == "wake_peak":
        return {k: v / PC["den_peak"] for k, v in PC["RAW"].items()}
    if norm == "wake_excursion":
        return {k: (v - PC["base_w"]) / PC["den_exc"] for k, v in PC["RAW"].items()}
    if norm == "raw_hz":
        return {k: v.copy() for k, v in PC["RAW"].items()}
    if norm == "own_peak":
        out = {}
        for k, v in PC["RAW"].items():
            b = np.nanmean(v[:, pre], axis=1, keepdims=True)
            pk = np.nanmax(v[:, band], axis=1, keepdims=True) - b
            out[k] = (v - b) / np.where(pk > 0, pk, np.nan)
        return out
    if norm == "diff_wake":
        W = PC["RAW"]["W"]
        wsub = W - np.nanmean(W[:, pre], axis=1, keepdims=True)
        return {k: ((v - np.nanmean(v[:, pre], axis=1, keepdims=True)) - wsub) / PC["den_exc"]
                for k, v in PC["RAW"].items()}
    if norm == "own_excursion":
        return {k: (v - np.nanmean(v[:, pre], axis=1, keepdims=True)) / PC["den_exc"]
                for k, v in PC["RAW"].items()}
    out = {}
    for k, v in PC["RAW"].items():
        mu = np.nanmean(v[:, pre], axis=1, keepdims=True)
        sd = np.nanstd(v[:, pre], axis=1, keepdims=True)
        out[k] = (v - mu) / np.where(sd > 0, sd, np.nan)
    return out


# "region" is not a scalar sort like the others -- it is a grouping, handled as a
# special case in draw_panelC. Listed here so the key validates and so the y-axis
# label and title read correctly.
ORDERS = {
    "region":   (None, None, "neurons (n={n:,}), grouped by region",
                 "C \u00b7 wake responders, grouped by region"),
    # key: (sort array name, ascending?, y-axis label, panel title)
    "latency":  ("lat_ms", True,  "neurons (n={n:,}), fastest wake response at top",
                 "C · wake responders, ranked by wake response latency"),
    "crowding": ("crowd",  False, "neurons (n={n:,}), most crowded in REM at top",
                 "C · wake responders, ranked by REM crowding"),
}


def draw_panelC(order="crowding", tier=None, tier_blocks=None, crowd_blocks=None,
                xmax_ms=None, norm="wake_peak", CMAX=None, diverging=False,
                CMIN=None, baseline_strip=False, strip_vmax=None,
                title=None, log=False, vmin=None, seed=0, region_last=(),
                block_lines=True, figsize=(19.1, 6.49)):
    """Panel C with `order` choosing the row order.

    `tier` restricts the rows to one anatomical tier ("cortex" / "thalamus" /
    "brainstem"). The normalisation is per-neuron, so a tier subset is a straight
    row selection -- no quantity is recomputed and no row changes value. The
    `median resting` annotation IS recomputed, on the subset, because a number
    printed on a brainstem-only panel that described all 20k neurons would be
    read as the brainstem's.

    `tier_blocks` instead keeps several tiers and stacks them in the order given,
    sorting by `order` WITHIN each block. The blocks are drawn at their true
    sizes -- one row is one neuron throughout -- so cortex takes most of the
    height and brainstem is a narrow band. That is the honest picture; equalising
    the blocks would make the latency gradients look comparable when the samples
    behind them differ by an order of magnitude. Neurons outside the named blocks
    are dropped, with their regions reported.

    `crowd_blocks=N` cuts the neurons into N equal-count crowding bins, most crowded
    at the top, and sorts by `order` within each. It exists to answer "where did the
    late responders go in the crowding panel": they did not go anywhere, they were
    scattered, and a heatmap only shows what the sort makes contiguous. Blocking on
    crowding and sorting by latency inside each block restores the diagonal N times
    over, so whether late neurons pile up in the crowded bins can be read off the
    figure instead of inferred from a correlation.

    `tier`, `tier_blocks` and `crowd_blocks` are mutually exclusive.

    `xmax_ms` trims the right edge of the time axis. The rows are not re-cut -- the
    image still holds every bin -- so this only changes what is on screen, and a
    response after the cut is hidden rather than removed. At 200 ms the whole
    0-200 ms band the selection was made on is shown and the 195 ms stimulus-offset
    mask sits at the very edge.

    `norm` picks the per-row scale -- see NORMS above; `CMAX` defaults to that
    scale's own ceiling. The row ORDER is computed from `wake_peak` in every case,
    so changing the scale re-colours the panel without re-ranking it.

    `diverging=True` centres the colour map on ZERO -- on the `wake_excursion`
    scale, on each neuron's own wake baseline -- and gives the two directions
    different colours: blue below, red above, neutral at baseline. A sequential
    map cannot do this. It clips everything negative to one end, so firing pushed
    BELOW baseline (an OFF period truncating a response) renders identically to
    "nothing happened", which is exactly the comparison the figure needs to make.
    With it, truncation is a blue band after the response and crowding is a field
    that is already warm before the stimulus. `CMIN` sets the blue end (default
    0.6*CMAX, since responses run larger than suppressions).

    `baseline_strip=True` adds a narrow strip beside each state's heatmap showing
    that state's OWN resting level minus the wake baseline, in the same wake-response
    units. It exists because no single zero point can carry both phenotypes: an
    own-baseline colour map shows the evoked response honestly but puts every state
    at zero at rest, which erases REM's elevated baseline -- the crowding. Two
    variables, two channels, no conflation. Wake's strip is blank by definition,
    since wake is the reference.

    `log=True` (raw_hz only) puts the colour on a LOG scale. Firing rates are
    log-distributed over two orders of magnitude, and on a linear scale the typical
    neuron sits in the bottom sixth of the range where the colour map barely moves --
    so REM's +31% baseline elevation (6.6 -> 8.6 Hz at the population mean) renders as
    almost no colour change, and for the many slower neurons as none at all. On a log
    scale a given FRACTIONAL increase looks the same at every rate, which is the
    comparison the crowding claim is actually about.

    `order="region"` imposes no ranking at all: within each block the REGIONS are
    shuffled and the neurons inside each region are shuffled. Region identity then
    shows as horizontal texture rather than as a gradient someone chose, and nothing
    in the picture is an artifact of the sort key. `seed` makes it reproducible, and
    the region sequence is printed so a given figure can be traced back.

    Returns (fig, row_order).
    """
    if sum(x is not None for x in (tier, tier_blocks, crowd_blocks)) > 1:
        raise ValueError("pass only one of tier / tier_blocks / crowd_blocks")
    ensure_panelC()
    if order not in ORDERS:
        raise KeyError(f"order must be one of {sorted(ORDERS)}, got {order!r}")
    kname, asc, ylab, title = ORDERS[order]

    sub = np.ones(PC["n"], bool)
    blocks = blk_lab = None
    if crowd_blocks is not None:
        c = np.asarray(PC["crowd"], float)
        sub = np.isfinite(c)
        if sub.sum() < crowd_blocks:
            raise ValueError(f"{sub.sum()} neurons cannot fill {crowd_blocks} bins")
        # equal-COUNT bins, so every block is the same height and the comparison
        # between them is about the latency pattern, not about how many rows it has
        q = pd.qcut(pd.Series(c[sub]).rank(method="first"), crowd_blocks, labels=False)
        _ed = pd.Series(c[sub]).groupby(q.values).agg(["min", "max"])
        blocks = [f"C{crowd_blocks - i}" for i in range(crowd_blocks)]   # crowded first
        blk_lab = np.array([f"C{crowd_blocks - int(x)}" for x in q.values])
        title = title.replace("ranked by REM crowding", "crowding bins, latency within")
        title = title.replace("ranked by wake response latency",
                              "crowding bins, latency within")
        print(f"crowd_blocks={crowd_blocks}: equal-count bins of REM crowding, "
              f"most crowded first | bin crowding range "
              f"{_ed['min'].min():.3f} to {_ed['max'].max():.3f}")
    if tier_blocks is not None:
        tb = list(tier_blocks)
        have = sorted(set(PC["tier"]))
        miss = [t for t in tb if t not in have]
        if miss:
            raise ValueError(f"tier(s) {miss} not present; have {have}")
        sub = np.isin(PC["tier"], tb)
        _out = PC["tier"][~sub]
        if _out.size:
            _rg = pd.Series(PC["region"][~sub]).value_counts()
            print(f"tier_blocks={tb}: dropped {_out.size:,} neurons outside the blocks "
                  f"({', '.join(f'{r} {n}' for r, n in _rg.head(8).items())}"
                  f"{', ...' if len(_rg) > 8 else ''})")
        blocks = tb
        blk_lab = PC["tier"][sub]
        title = title.replace("wake responders",
                              f"wake responders, {' / '.join(tb)}")
    if tier is not None:
        sub = PC["tier"] == tier
        if not sub.any():
            raise ValueError(f"no neurons in tier {tier!r}; "
                             f"have {sorted(set(PC['tier']))}")
        title = title.replace("wake responders", f"{tier} wake responders")
        print(f"tier={tier}: {sub.sum():,} of {PC['n']:,} neurons")
    _lab_cb, _cmax_d = NORMS[norm]
    if CMAX is None and _cmax_d is None:          # raw_hz: scale from the data
        _fin = np.concatenate([v[np.isfinite(v)] for v in _pc_matrices(norm).values()])
        _cmax_d = float(np.nanpercentile(_fin, 95))
        print(f"  raw scale 0-{_cmax_d:.1f} Hz (p95; p99 = "
              f"{np.nanpercentile(_fin, 99):.1f} Hz would saturate)")
    CMAX = _cmax_d if CMAX is None else CMAX
    if log and norm != "raw_hz":
        raise ValueError("log=True is for raw_hz; the ratio scales already have a "
                         "meaningful linear zero")
    if diverging and norm == "raw_hz":
        raise ValueError("diverging needs a meaningful zero; raw_hz has none "
                         "(0 Hz is silence, not 'no change')")
    if diverging:
        from matplotlib.colors import TwoSlopeNorm
        CMIN = 0.6 * CMAX if CMIN is None else CMIN
        _cnorm = TwoSlopeNorm(vmin=-CMIN, vcenter=0.0, vmax=CMAX)
        _cmap, _lo, _hi = "RdBu_r", -CMIN, CMAX
        # the guide lines sat on a dark map; on a diverging one the midtones are
        # pale, so white rules and white block names become invisible
        _ink = "#222222"
        _lab_cb += "  (blue = below baseline)"
    elif log:
        from matplotlib.colors import LogNorm
        _fin2 = np.concatenate([v[np.isfinite(v) & (v > 0)]
                                for v in _pc_matrices(norm).values()])
        _vlo = float(vmin if vmin is not None else np.nanpercentile(_fin2, 2))
        _vlo = max(_vlo, 0.05)          # LogNorm cannot take 0; silent cells floor here
        _cnorm = LogNorm(vmin=_vlo, vmax=CMAX)
        _cmap, _lo, _hi, _ink = "magma", _vlo, CMAX, "w"
        print(f"  log colour scale {_vlo:.2f} - {CMAX:.1f} Hz")
    else:
        _cnorm, _cmap, _lo, _hi, _ink = None, "magma", 0, CMAX, "w"
    FRc = {k: v[sub] for k, v in _pc_matrices(norm).items()}
    v = (np.zeros(int(sub.sum())) if kname is None
         else np.asarray(PC[kname], float)[sub])
    # NaNs sort to the bottom either way, so a neuron with no usable key never lands
    # at the top of the panel and gets read as the strongest case of whatever it is.
    if order == "region":
        # shuffle regions, then shuffle within each region; rank-encode as a sort key
        # so the existing block machinery below needs no special case
        # `region_last` pins named regions to the END of the order. The block
        # machinery sorts WITHIN each tier, so they land at the bottom of whichever
        # tier block they belong to; everything else stays shuffled.
        rng = np.random.default_rng(seed)
        reg = PC["region"][sub]
        uniq = list(pd.unique(pd.Series(reg).dropna()))
        _last = [r for r in region_last if r in set(uniq)]
        _free = [r for r in uniq if r not in set(_last)]
        rank = {r: i for i, r in enumerate(list(rng.permutation(_free)) + _last)}
        key = np.array([rank.get(r, len(rank)) for r in reg], float)
        key = key * (len(key) + 1.0) + rng.permutation(len(key))
        print(f"  region order (seed={seed}): "
              + ", ".join(str(r) for r in sorted(rank, key=rank.get)[:12])
              + (f", ... ({len(rank)} regions)" if len(rank) > 12 else "")
              + (f" | PINNED LAST: {_last}" if _last else ""))
        if region_last and not _last:
            raise ValueError(f"region_last={tuple(region_last)} matched no region "
                             f"in this selection -- nothing would be pinned")
    else:
        key = np.where(np.isnan(v), np.inf if asc else -np.inf, v)
        key = key if asc else -key
    if blocks is None:
        o = np.argsort(key, kind="stable")
        bounds = []
    else:
        # sort WITHIN each block, then stack the blocks in the order given
        o, bounds, sizes = [], [], []
        for b in blocks:
            w = np.flatnonzero(blk_lab == b)
            o.append(w[np.argsort(key[w], kind="stable")])
            sizes.append(len(w))
            bounds.append(int(np.sum(sizes)))
        o = np.concatenate(o)
        bounds = bounds[:-1]          # no rule under the last block
        print("  blocks: " + "  ".join(f"{b} n={n:,}" for b, n in zip(blocks, sizes)))
    NN = len(o)

    if order != "region":
        lo, hi = np.nanpercentile(v, [5, 95])
        unit = "ms" if order == "latency" else "frac. of wake peak"
        print(f"order={order}: {np.nanmin(v):.3g} -> {np.nanmax(v):.3g} {unit} "
              f"(p5 {lo:.3g}, median {np.nanmedian(v):.3g}, p95 {hi:.3g})")

    fig = plt.figure(figsize=figsize); fig.patch.set_facecolor("white")
    # The header strip and the x-axis strip are TEXT, so they need a fixed number of
    # inches, not a fixed fraction. Cell 46's literal 0.816 / 0.079 were measured on a
    # 6.49 in figure; keeping them as fractions means every inch added to make the rows
    # readable also inflates the blank band above the panel by 18% of it.
    H = float(figsize[1])
    _TOP_IN, _BOT_IN = 1.19, 0.51          # == 0.184 * 6.49 and 0.079 * 6.49
    # col 4 is an empty spacer so the two colourbar labels cannot overprint
    wr = [1, 1, 1, 0.055] + ([0.085, 0.055] if baseline_strip else [])
    Cg = fig.add_gridspec(1, len(wr), width_ratios=wr, wspace=0.075,
                          left=.062, right=.945 if not baseline_strip else .925,
                          top=1 - _TOP_IN / H, bottom=_BOT_IN / H)

    if baseline_strip:
        # own resting level minus the WAKE baseline, in the same wake-response units
        _bs = {k: ((np.nanmean(PC["RAW"][k][:, pre], axis=1, keepdims=True)
                    - PC["base_w"]) / PC["den_exc"])[sub].ravel()
               for k in ["W", "N", "R"]}
        # p90, NOT p98: this distribution has a heavy tail (crowding runs to ~26 while
        # the median is 0.06), so a high percentile spends the whole colour range on a
        # handful of neurons and renders the typical case as blank.
        _allb = np.abs(np.concatenate(list(_bs.values())))
        _bv = float(strip_vmax if strip_vmax is not None
                    else np.nanpercentile(_allb[np.isfinite(_allb)], 90))
        print("  tonic level vs wake baseline (median): " +
              "  ".join(f"{k} {np.nanmedian(v):+.3f}" for k, v in _bs.items()))
    a0 = None; _rest_med = {}
    for jx, (k, lab, c_) in enumerate([("W", "WAKE", _PC_WK), ("N", "NREM", _PC_EXC),
                                       ("R", "REM", _PC_INH)]):
        if baseline_strip:
            _sg = Cg[0, jx].subgridspec(1, 2, width_ratios=[0.085, 1], wspace=0.03)
            _slot, _mslot = _sg[0, 0], _sg[0, 1]
        else:
            _slot = _mslot = Cg[0, jx]
        ax = fig.add_subplot(_mslot, sharey=a0) if a0 is not None else fig.add_subplot(_mslot)
        if a0 is None:
            a0 = ax
        if baseline_strip:
            # BrBG: deliberately unlike magma and RdBu_r, so the strip reads as a
            # DIFFERENT variable rather than more of the heatmap
            axs = fig.add_subplot(_slot, sharey=ax)
            ims = axs.imshow(_bs[k][o][:, None], aspect="auto", cmap="BrBG_r",
                             extent=[0, 1, NN, 0], vmin=-_bv, vmax=_bv)
            axs.set_xticks([])
            if jx == 0:
                axs.set_ylabel(("neurons (n={n:,}), {o}-ordered within tier"
                                if blocks is not None else ylab)
                               .format(n=NN, o=order), fontsize=13.5)
            else:
                axs.tick_params(labelleft=False)
            axs.set_title("rest", fontsize=8, pad=5, color="#666")
            ax.tick_params(labelleft=False)
        _img = np.clip(uniform_filter1d(FRc[k][o], 5, axis=1, mode="nearest"), _lo, _hi)
        _kw = (dict(norm=_cnorm) if _cnorm is not None else dict(vmin=_lo, vmax=_hi))
        im = ax.imshow(_img, aspect="auto", cmap=_cmap,
                       extent=[times[0] * 1000, times[-1] * 1000, NN, 0], **_kw)
        ax.axvline(0, color=_ink, ls=":", lw=1.0)
        if xmax_ms is not None:
            ax.set_xlim(times[0] * 1000, xmax_ms)
        ax.set_title(lab, fontsize=14, fontweight="bold", pad=5, color=c_)
        ax.set_xlabel("time from stimulus (ms)", fontsize=13.5)
        # 'median resting' used to be printed in the top-right of each panel. Removed
        # 2026-10-29 -- it sat on the data and, normalised by the ABSOLUTE wake peak,
        # read as a near-zero number that invited the wrong reading. Still reported,
        # to stdout, so the quantity is not lost.
        _rest_med[k] = float(np.nanmedian(np.nanmean(FRc[k][:, pre], axis=1)))
        if jx == 0 and not baseline_strip:
            _yl = ((f"neurons (n={NN:,}), regions shuffled within tier"
                    if order == "region" else
                    f"neurons (n={NN:,}), {order}-ordered within tier")
                   if blocks is not None and crowd_blocks is None else
                   (f"neurons (n={NN:,}), crowding bins (C{crowd_blocks} = most "
                    f"crowded), latency within" if crowd_blocks is not None
                    else ylab.format(n=NN)))
            ax.set_ylabel(_yl, fontsize=13.5)
        elif not baseline_strip:
            ax.tick_params(labelleft=False)
        if blocks is not None and block_lines:
            for y_ in bounds:
                ax.axhline(y_, color=_ink, lw=1.6, alpha=.9)
    if blocks is not None:
        # names inside the leftmost panel: a left-margin label would collide with
        # the y-axis title, and the blocks are too uneven for a shared legend.
        edges = [0] + bounds + [NN]
        for b, y0, y1 in zip(blocks, edges[:-1], edges[1:]):
            _lab = b.upper() if crowd_blocks is None else b
            a0.text(0.011, 1 - (y0 + y1) / 2 / NN,
                    f"{_lab}  n={y1 - y0:,}" if crowd_blocks is None else _lab,
                    transform=a0.transAxes, rotation=90, ha="left", va="center",
                    fontsize=12 if crowd_blocks is None else 9,
                    fontweight="bold", color=_ink)
    print(f"  median resting [{norm}]: " +
          "  ".join(f"{k} {v:.2f}" for k, v in _rest_med.items()))
    if baseline_strip:
        cb2 = fig.colorbar(ims, cax=fig.add_subplot(Cg[0, 5]))
        cb2.set_label("rest - wake", fontsize=11, labelpad=2)
        cb2.ax.tick_params(labelsize=9)
    cb = fig.colorbar(im, cax=fig.add_subplot(Cg[0, 3]))
    cb.set_label("response (wake units)" if baseline_strip else _lab_cb,
                 fontsize=13 if baseline_strip else 15, labelpad=2)
    cb.ax.tick_params(labelsize=13, length=5, width=1.1)
    cb.outline.set_linewidth(0.8)

    if title is not None:
        title = title if "\u00b7" in title else f"C \u00b7 {title}"
    elif norm != "wake_peak":
        title += f"  [{norm}]"
    _let, _rest = (title.split("·", 1) + [""])[:2]
    fig.text(0.004, 1 - 0.032 / H, _let.strip(), fontsize=42, fontweight="bold",
             color="#111", ha="left", va="top")
    fig.text(0.050, 1 - 0.078 / H, _rest.strip(), fontsize=19, fontweight="bold",
             color="#111", ha="left", va="top")
    return fig, o


# ═══════════════════════════════════════════════════════════════════════════════
# HERO FIGURE — the three phenotypes as one composite
# ═══════════════════════════════════════════════════════════════════════════════
# Structure is deliberate and conventional: A shows the data at scale, B reduces it
# to population traces with an honest error bar, C states the mechanism as two
# numbers per state. Increasing abstraction, decreasing n, each panel answerable
# from the one above it.
#
# UNITS ARE Hz THROUGHOUT, which matters. `_shared_builds` reports "RESPONSE peak
# retained: NREM 134%" -- a mean of per-neuron RATIOS, which is dominated by neurons
# with a small wake excursion sitting in the denominator. In Hz the population means
# are wake +4.55, NREM +4.02, REM +1.64, i.e. NREM is 88% of wake, not 134%. The two
# disagree because one averages ratios and the other averages rates; the Hz version
# is the one a reader can check against the axis, so it is what the figure shows.
#
# ERROR BARS ARE ACROSS ANIMALS, not neurons. Neurons within an animal are not
# independent samples of "what REM does to cortex", and an SEM over 5,551 neurons
# would be invisible and meaningless.

_HERO_SC   = {"W": "#3A3A3A", "N": "#3B6EA5", "R": "#C7382D"}
_HERO_NAME = {"W": "Wake", "N": "NREM", "R": "REM"}
_HERO_MK   = {"cortex": "o", "thalamus": "s", "brainstem": "^"}


def _hero_stats(tiers, min_neurons=20):
    """Per animal x tier x state: population trace, evoked peak and background, in Hz."""
    probe = PC["RN"]["W"].index.get_level_values("probe").to_numpy()
    animal = np.array([str(p).split("_")[0] for p in probe])
    tier = PC["tier"]
    base = {k: np.nanmean(v[:, pre], axis=1) for k, v in PC["RAW"].items()}
    sub = {k: v - base[k][:, None] for k, v in PC["RAW"].items()}

    rows = []
    for t in tiers:
        for k in ["W", "N", "R"]:
            for a in np.unique(animal):
                m = (tier == t) & (animal == a)
                if m.sum() < min_neurons:
                    continue
                tr = np.nanmean(sub[k][m], axis=0)
                rows.append(dict(tier=t, state=k, animal=a, n=int(m.sum()), trace=tr,
                                 signal=float(np.nanmax(tr[band])),
                                 background=float(np.nanmean(base[k][m]))))
    return pd.DataFrame(rows), sub, base


def fig_hero(tiers=("cortex", "thalamus", "brainstem"), xmax_ms=260,
             panelA_norm="wake_peak", CMAX=None, figsize=(11.0, 11.0), seed=0):
    """Panel A uses `panelA_norm`; B and C are always in Hz.

    A defaults to `wake_peak` -- each row divided by its OWN absolute wake peak. Raw
    Hz looked honest but carried the between-neuron rate spread into the picture, so
    cortex rendered dark and brainstem bright in EVERY state including wake's
    pre-stimulus field; the tier contrast a reader sees was mostly firing rate, not
    state. Dividing by each neuron's own wake peak removes that without subtracting
    anything, so REM's elevated baseline still shows as a brighter field -- which is
    the crowding this panel is for.

    B and C stay in Hz deliberately: they are population means and scalars, where a
    reader can check the number against the axis.
    """
    ensure_panelC()
    tiers = list(tiers)
    _labA, _cmaxA = NORMS[panelA_norm]
    CMAX = (_cmaxA if _cmaxA is not None else 15) if CMAX is None else CMAX
    A = _pc_matrices(panelA_norm)
    S, sub, base = _hero_stats(tiers)
    nA = S.animal.nunique()
    print(f"hero: {PC['n']:,} neurons | {nA} animals | "
          + " ".join(f"{t} {int((PC['tier']==t).sum()):,}" for t in tiers))

    # row order: latency within tier, the clearest view of the wake cascade
    key = np.where(np.isnan(PC["lat_ms"]), np.inf, PC["lat_ms"])
    o, bounds, sizes = [], [], []
    for t in tiers:
        w = np.flatnonzero(PC["tier"] == t)
        o.append(w[np.argsort(key[w], kind="stable")]); sizes.append(len(w))
        bounds.append(int(np.sum(sizes)))
    o = np.concatenate(o); NN = len(o); bounds = bounds[:-1]

    fig = plt.figure(figsize=figsize); fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(3, 1, height_ratios=[3.05, 1.15, 1.30], hspace=0.44,
                          left=.078, right=.955, top=.945, bottom=.055)

    # ── A · the data at scale ────────────────────────────────────────────────
    gA = gs[0].subgridspec(1, 4, width_ratios=[1, 1, 1, 0.035], wspace=0.07)
    a0 = None
    for j, k in enumerate(["W", "N", "R"]):
        ax = fig.add_subplot(gA[0, j], sharey=a0) if a0 is not None else fig.add_subplot(gA[0, j])
        if a0 is None:
            a0 = ax
        im = ax.imshow(np.clip(uniform_filter1d(A[k][o], 5, axis=1, mode="nearest"),
                               0, CMAX), aspect="auto", cmap="magma", vmin=0, vmax=CMAX,
                       extent=[times[0]*1000, times[-1]*1000, NN, 0])
        ax.axvline(0, color="w", ls=":", lw=0.9)
        ax.set_xlim(times[0]*1000, xmax_ms)
        ax.set_title(_HERO_NAME[k], fontsize=12, fontweight="bold",
                     color=_HERO_SC[k], pad=4)
        ax.set_xlabel("time from stimulus (ms)", fontsize=9)
        ax.tick_params(labelsize=8)
        for y_ in bounds:
            ax.axhline(y_, color="w", lw=1.3)
        if j == 0:
            ax.set_ylabel(f"neurons (n = {NN:,}), by response latency", fontsize=9.5)
            edges = [0] + bounds + [NN]
            for t, y0, y1 in zip(tiers, edges[:-1], edges[1:]):
                ax.text(0.012, 1 - (y0 + y1) / 2 / NN, t.upper(), transform=ax.transAxes,
                        rotation=90, ha="left", va="center", fontsize=9,
                        fontweight="bold", color="w")
        else:
            ax.tick_params(labelleft=False)
    cb = fig.colorbar(im, cax=fig.add_subplot(gA[0, 3]))
    cb.set_label("fraction of own wake peak" if panelA_norm == "wake_peak" else _labA,
                 fontsize=9)
    cb.ax.tick_params(labelsize=8)

    # ── B · population traces, mean +/- SEM across animals ───────────────────
    gB = gs[1].subgridspec(1, len(tiers), wspace=0.16)
    t_ms = times * 1000
    b0 = None
    for j, t in enumerate(tiers):
        ax = fig.add_subplot(gB[0, j], sharey=b0) if b0 is not None else fig.add_subplot(gB[0, j])
        if b0 is None:
            b0 = ax
        for k in ["W", "N", "R"]:
            d = S[(S.tier == t) & (S.state == k)]
            if not len(d):
                continue
            M = np.vstack(d.trace.to_numpy())
            mu = np.nanmean(M, axis=0)
            se = np.nanstd(M, axis=0, ddof=1) / np.sqrt(len(M))
            ax.fill_between(t_ms, mu - se, mu + se, color=_HERO_SC[k], alpha=.18, lw=0)
            ax.plot(t_ms, mu, color=_HERO_SC[k], lw=1.6,
                    label=f"{_HERO_NAME[k]}" if j == 0 else None)
        ax.axhline(0, color="#999", lw=.6, zorder=0)
        ax.axvline(0, color="#999", ls=":", lw=.8, zorder=0)
        ax.set_xlim(times[0]*1000, xmax_ms)
        ax.set_title(t, fontsize=10, fontweight="bold", pad=3)
        ax.set_xlabel("time from stimulus (ms)", fontsize=9)
        ax.tick_params(labelsize=8)
        if j == 0:
            ax.set_ylabel("evoked rate\n(Hz above own baseline)", fontsize=9.5)
            ax.legend(frameon=False, fontsize=8.5, loc="upper right", handlelength=1.4)
        else:
            ax.tick_params(labelleft=False)

    # ── C · the mechanism: signal against background ─────────────────────────
    gC = gs[2].subgridspec(1, 2, width_ratios=[1.25, 1], wspace=0.28)

    axc = fig.add_subplot(gC[0, 0])
    _hi = max(S.background.max(), S.signal.max()) * 1.12
    for r_ in (1.0, 0.5, 0.25):                      # iso signal-to-background lines
        axc.plot([0, _hi], [0, r_ * _hi], color="#cfcfcf", lw=.7, zorder=0)
        axc.text(_hi * .985, r_ * _hi * .985, f"{r_:g}", fontsize=7, color="#9a9a9a",
                 ha="right", va="bottom", zorder=0)
    for k in ["W", "N", "R"]:
        for t in tiers:
            d = S[(S.state == k) & (S.tier == t)]
            axc.scatter(d.background, d.signal, s=17, marker=_HERO_MK[t],
                        facecolor=_HERO_SC[k], edgecolor="white", linewidth=.4,
                        alpha=.85, zorder=3)
    axc.set_xlabel("background rate (Hz, pre-stimulus)", fontsize=9.5)
    axc.set_ylabel("signal (Hz, evoked peak)", fontsize=9.5)
    axc.set_xlim(0, _hi); axc.set_ylim(0, _hi * .62)
    axc.tick_params(labelsize=8)
    axc.legend(handles=[Line2D([], [], marker=_HERO_MK[t], ls="", color="#555",
                               markersize=5, label=t) for t in tiers],
               frameon=False, fontsize=8, loc="upper left", handletextpad=.3)

    axr = fig.add_subplot(gC[0, 1])
    S["ratio"] = S.signal / S.background
    for i, t in enumerate(tiers):
        for jj, k in enumerate(["W", "N", "R"]):
            d = S[(S.tier == t) & (S.state == k)]
            x = i + (jj - 1) * 0.26
            axr.scatter(np.full(len(d), x) + np.random.default_rng(seed).normal(0, .028, len(d)),
                        d.ratio, s=11, color=_HERO_SC[k], alpha=.5, lw=0, zorder=2)
            m_, s_ = d.ratio.mean(), d.ratio.std(ddof=1) / np.sqrt(max(len(d), 1))
            axr.errorbar(x, m_, yerr=s_, color=_HERO_SC[k], marker="_", markersize=15,
                         lw=1.6, capsize=2.5, zorder=3)
    axr.set_xticks(range(len(tiers)))
    axr.set_xticklabels(tiers, fontsize=9)
    axr.set_ylabel("signal-to-background", fontsize=9.5)
    axr.tick_params(labelsize=8)
    axr.set_xlim(-.5, len(tiers) - .5)

    for ax_, lab in [(a0, "A"), (b0, "B"), (axc, "C")]:
        ax_.text(-0.085 if lab != "A" else -0.105, 1.06, lab, transform=ax_.transAxes,
                 fontsize=15, fontweight="bold", ha="left", va="bottom")

    print(S.groupby(["tier", "state"])[["signal", "background", "ratio"]]
           .mean().round(2).to_string())
    return fig, S


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 5 PANEL A — heatmap by tier + ridgeline summary beneath
# ═══════════════════════════════════════════════════════════════════════════════
# Built to drop into another figure's gridspec: pass `fig` and `subplot_spec` and it
# renders in place, exactly as figS19a/b do for the S18 composite. Called with
# neither, it makes its own figure so it can be judged on its own first.
#
# ROW ORDER IS RANDOM WITHIN REGION, not by latency. Latency ordering produces the
# diagonal, which is handsome but reads as the figure's subject -- and the subject
# here is what the STATES do, not when each neuron fired in wake. Regions are
# shuffled within tier and neurons shuffled within region, so nothing in the picture
# is a consequence of the sort.
#
# The ridgeline is the row-mean of the block directly above it, in the same units on
# the same x axis -- an abstraction of the image, not a separate computation that
# happens to sit nearby.

def fig5_panelA(fig=None, subplot_spec=None, tiers=("cortex", "thalamus", "brainstem"),
                norm="wake_peak", CMAX=1.15, xmax_ms=260, seed=0, order="region",
                max_rows=None, cmap=None, gamma=None, ridge_style="mean",
                ridge_ref="wake", figsize=(11.0, 8.5), letter="A", ridge_gap=None):
    """`order`: "region" (shuffled, no ranking) or "crowding" (REM crowding, descending).

    `max_rows` subsamples the heatmap rows, proportionally within each tier.

    WHY max_rows EXISTS. 16,519 rows rendered into ~500 pixels means every pixel is an
    average of ~33 neurons. Sorted by a response property those 33 are similar and the
    average keeps their structure; shuffled, they are unrelated and the average is a
    mid-tone -- random ordering destroys contrast mechanically, not aesthetically.
    Subsampling to ~1 neuron per pixel removes the aggregation instead of removing the
    randomness, so contrast returns with no ordering imposed.

    The RIDGELINE always uses every neuron, whatever the heatmap shows, so the summary
    is never a subsample.
    """
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    ensure_panelC()
    tiers = list(tiers)
    _lab, _cd = NORMS[norm]
    CMAX = (_cd if _cd is not None else 15) if CMAX is None else CMAX
    A = _pc_matrices(norm)

    # ── row order: regions shuffled within tier, neurons shuffled within region ──
    rng = np.random.default_rng(seed)
    _ntot = sum(int((PC["tier"] == t).sum()) for t in tiers)
    o, bounds, sizes = [], [], []
    for t in tiers:
        w = np.flatnonzero(PC["tier"] == t)
        if max_rows is not None and len(w) > 0:          # proportional subsample
            keep = max(1, int(round(max_rows * len(w) / _ntot)))
            if keep < len(w):
                w = np.sort(rng.choice(w, size=keep, replace=False))
        if order in ("crowding", "crowding_hz"):
            if order == "crowding_hz":
                # REM pre-stimulus rate in Hz. `crowd` divides by the wake peak, which
                # is ALSO the denominator of the wake_peak colour scale -- so sorting by
                # it partly sorts by 1/wake-peak and paints a gradient into the WAKE
                # panel that has nothing to do with REM. In Hz the key shares nothing
                # with what is plotted, so any gradient left is real.
                c = np.nanmean(PC["RAW"]["R"][:, pre], axis=1)[w]
            else:
                c = np.asarray(PC["crowd"], float)[w]
            k_ = -np.where(np.isnan(c), -np.inf, c)
        else:
            reg = PC["region"][w]
            uniq = list(pd.unique(pd.Series(reg).dropna()))
            # `region_last` pins named regions to the BOTTOM of their tier block.
            # The rest stay shuffled, so the panel keeps its "no ranking imposed"
            # property everywhere except for the regions you deliberately moved.
            _pin = [r for r in uniq if r in set(region_last)]
            _free = [r for r in uniq if r not in set(region_last)]
            _ordered = list(rng.permutation(_free)) + [r for r in region_last if r in _pin]
            rank = {r: i for i, r in enumerate(_ordered)}
            k_ = np.array([rank.get(r, len(rank)) for r in reg], float)
            k_ = k_ * (len(k_) + 1.0) + rng.permutation(len(k_))
        o.append(w[np.argsort(k_, kind="stable")]); sizes.append(len(w))
        bounds.append(int(np.sum(sizes)))
    o = np.concatenate(o); NN = len(o); bnd = bounds[:-1]
    print(f"panel A [{order}]: {NN:,} rows shown"
          + (f" (subsampled from {_ntot:,})" if max_rows else "")
          + " | " + "  ".join(f"{t} {n:,}" for t, n in zip(tiers, sizes)))

    own = fig is None
    if own:
        fig = plt.figure(figsize=figsize); fig.patch.set_facecolor("white")
    gs_kw = dict(height_ratios=[3.3, 1.15], width_ratios=[1, 1, 1, 0.03],
                 hspace=0.12, wspace=0.07)
    if subplot_spec is None:
        G = fig.add_gridspec(2, 4, left=.085, right=.945, top=.935, bottom=.085, **gs_kw)
    else:
        G = GridSpecFromSubplotSpec(2, 4, subplot_spec=subplot_spec, **gs_kw)

    t_ms = times * 1000
    STx = [("W", "Wake", _HERO_SC["W"]), ("N", "NREM", _HERO_SC["N"]),
           ("R", "REM", _HERO_SC["R"])]

    # ── heatmaps ────────────────────────────────────────────────────────────
    a0 = None
    for j, (k, lab, col) in enumerate(STx):
        ax = fig.add_subplot(G[0, j], sharey=a0) if a0 is not None else fig.add_subplot(G[0, j])
        if a0 is None:
            a0 = ax
        _dv = norm == "diff_wake"
        _img = uniform_filter1d(A[k][o], 5, axis=1, mode="nearest")
        _img = np.clip(_img, -CMAX if _dv else 0, CMAX)
        # cmap may be one name for all three panels, or {state: name} so each state
        # gets its own hue. LIMITS STAY SHARED either way -- per-state limits would
        # give every panel full contrast but make brightness incomparable between
        # states, which is the one comparison this figure exists to support.
        _cm = (("RdBu_r" if _dv else "magma") if cmap is None
               else (cmap[k] if isinstance(cmap, dict) else cmap))
        _vmin = -CMAX if _dv else 0
        _kw = {}
        if gamma is not None and not _dv:
            from matplotlib.colors import PowerNorm
            _kw["norm"] = PowerNorm(gamma=gamma, vmin=_vmin, vmax=CMAX)
        else:
            _kw.update(vmin=_vmin, vmax=CMAX)
        im = ax.imshow(_img, aspect="auto", cmap=_cm,
                       extent=[t_ms[0], t_ms[-1], NN, 0], **_kw)
        _light = isinstance(_cm, str) and _cm in {"Greys", "Blues", "Reds", "Purples",
                                                  "Greens", "Oranges", "YlGnBu", "RdPu"}
        _ink = "#333" if (_dv or _light) else "w"
        ax.axvline(0, color=_ink, ls=":", lw=0.9)
        ax.set_xlim(t_ms[0], xmax_ms)
        ax.set_xticklabels([])
        ax.set_title(lab, fontsize=12, fontweight="bold", color=col, pad=4)
        for y_ in bnd:
            ax.axhline(y_, color=_ink, lw=1.3)
        if j == 0:
            _sub = {"region": "regions shuffled within tier",
                    "crowding": "by REM crowding (frac. wake peak)",
                    "crowding_hz": "by REM pre-stimulus rate (Hz)"}.get(order, order)
            _nl = (f"neurons (n = {_ntot:,}; {NN:,} shown)" if max_rows
                   else f"neurons (n = {NN:,})")
            ax.set_ylabel(f"{_nl}\n{_sub}", fontsize=9.3)
            edges = [0] + bnd + [NN]
            for t, y0, y1 in zip(tiers, edges[:-1], edges[1:]):
                ax.text(0.013, 1 - (y0 + y1) / 2 / NN, t.upper(), transform=ax.transAxes,
                        rotation=90, ha="left", va="center", fontsize=8.5,
                        fontweight="bold", color=_ink)
        else:
            ax.tick_params(labelleft=False)
    cb = fig.colorbar(im, cax=fig.add_subplot(G[0, 3]))
    cb.set_label("fraction of own wake peak" if norm == "wake_peak" else _lab, fontsize=8.5)
    cb.ax.tick_params(labelsize=8)

    # ── ridgeline: the row-mean of each block above, stacked by tier ─────────
    if ridge_style == "fig5":
        # fig5_summary.py idiom: wake ridge as grey reference on every panel, the
        # state's ridge overlaid, interior shaded by peak-latency density, height
        # scaled by responder count.
        RD = _ridge_data(tiers, ref=ridge_ref)
        for k, _, _ in STx:
            print("  ridge " + k + ": " + "  ".join(
                f"{t} n_resp={RD[k][t]['n']:,} h={RD[k][t]['h']:.2f}" for t in tiers))
        xlim = (times[0] * 1000, xmax_ms)
        gap = 1.0
        b0 = None
        for j, (k, lab, col) in enumerate(STx):
            ax = fig.add_subplot(G[1, j], sharey=b0) if b0 is not None else fig.add_subplot(G[1, j])
            if b0 is None:
                b0 = ax
            for i, t in enumerate(tiers):
                y0 = (len(tiers) - 1 - i) * gap
                ax.axhline(y0, color="#d5d5d5", lw=.6, zorder=0)
                _draw_ridge(ax, RD["W"][t], y0, _RIDGE_SCHEME["W"], gap * .82, xlim, zbase=1)
                if k != "W":
                    _draw_ridge(ax, RD[k][t], y0, _RIDGE_SCHEME[k], gap * .82, xlim, zbase=10)
                if j == 0:
                    ax.text(xlim[0] + 4, y0 + gap * .62, t, fontsize=7.6,
                            color="#555", ha="left", va="center")
            ax.axvline(0, color="#bbb", ls="--", lw=.9, zorder=0)
            ax.set_xlim(*xlim)
            ax.set_ylim(-gap * .25 if ridge_ref == "wake" else -gap * .10,
                        len(tiers) * gap)
            ax.set_yticks([])
            ax.set_xlabel("time from stimulus (ms)", fontsize=9)
            ax.tick_params(labelsize=8)
            for sp in ("left", "right", "top"):
                ax.spines[sp].set_visible(False)
            if j == 0:
                ax.set_ylabel(("ridges vs wake baseline\n(wake amplitude = 1)"
                               if ridge_ref == "wake" else
                               "responder ridges\n(height = n responding)"),
                              fontsize=8.8)
        if letter:
            a0.text(-0.105, 1.04, letter, transform=a0.transAxes, fontsize=15,
                    fontweight="bold", ha="left", va="bottom")
        return fig, dict(heat=a0, ridge=b0, order=o, bounds=bnd, ridge_data=RD)

    MU = {k: {t: np.nanmean(A[k][PC["tier"] == t], axis=0) for t in tiers} for k, _, _ in STx}
    _hi = max(np.nanmax(v) for d in MU.values() for v in d.values())
    _lo = min(np.nanmin(v) for d in MU.values() for v in d.values())
    gap = ridge_gap if ridge_gap is not None else (_hi - _lo) * 1.15
    b0 = None
    for j, (k, lab, col) in enumerate(STx):
        ax = fig.add_subplot(G[1, j], sharey=b0) if b0 is not None else fig.add_subplot(G[1, j])
        if b0 is None:
            b0 = ax
        for i, t in enumerate(tiers):
            y0 = (len(tiers) - 1 - i) * gap
            mu = MU[k][t]
            ax.axhline(y0, color="#c9c9c9", lw=.6, zorder=1)
            ax.fill_between(t_ms, y0, y0 + mu - _lo, color=col, alpha=.30, lw=0, zorder=2)
            ax.plot(t_ms, y0 + mu - _lo, color=col, lw=1.5, zorder=3)
            if j == 0:
                ax.text(t_ms[0] + 4, y0 + gap * .52, t, fontsize=7.6, color="#555",
                        ha="left", va="center")
        ax.axvline(0, color="#bbb", ls="--", lw=.9, zorder=1)
        ax.set_xlim(t_ms[0], xmax_ms)
        ax.set_ylim(-gap * .12, len(tiers) * gap)
        ax.set_yticks([])
        ax.set_xlabel("time from stimulus (ms)", fontsize=9)
        ax.tick_params(labelsize=8)
        for sp in ("left", "right", "top"):
            ax.spines[sp].set_visible(False)
        if j == 0:
            ax.set_ylabel("population mean\n(per tier)", fontsize=8.8)

    if letter:
        a0.text(-0.105, 1.04, letter, transform=a0.transAxes, fontsize=15,
                fontweight="bold", ha="left", va="bottom")
    return fig, dict(heat=a0, ridge=b0, order=o, bounds=bnd)


# ═══════════════════════════════════════════════════════════════════════════════
# RIDGES IN THE fig5_summary.py IDIOM
# ═══════════════════════════════════════════════════════════════════════════════
# Matching code/figures/fig5_summary.py rather than approximating it:
#   * ridge y   = population mean, min-max normalised per state x tier, then scaled
#                 by h = n_responders / n_max. So ridge HEIGHT encodes how many
#                 neurons respond, not how hard they respond -- which is why REM's
#                 ridges are short there and should be short here.
#   * fill      = gouraud pcolormesh of the PEAK-LATENCY density along time,
#                 white -> mid -> dark, clipped to the ridge polygon. The ridge is
#                 shaded where peak latencies cluster.
#   * wake      = drawn first on EVERY panel in grey as the reference, with the
#                 state's own ridge overlaid at higher zorder so it occludes.
#
# DIFFERENCE FROM THAT FILE, stated because it changes what the heights mean:
# fig5_summary takes its latencies from df_responders' `exc_peak_s`, which carries a
# proper per-state responder test. PC has no per-state responder flag, so a neuron
# counts as responding here if its own-baseline-subtracted peak in 0-250 ms exceeds
# 2 SD of its own pre-stimulus. That is a reasonable stand-in, not the same test.

_RIDGE_SCHEME = {
    "W": dict(line="#1a1a1a", fill_mid="#bdbdbd", fill_dark="#2b2b2b"),
    "N": dict(line="#3B6EA5", fill_mid="#a8c8e6", fill_dark="#1b3f66"),
    "R": dict(line="#C7382D", fill_mid="#f0aba3", fill_dark="#7d1b14"),
}



def _span_bracket(fig, x_spine, x_serif, y0, y1, lw=1.0, color="#555"):
    """Plain square bracket spanning y0..y1: a spine with two short serifs.

    A curly brace reads as decorative; the square bracket is what journals use for
    "this label covers all of these". Figure coordinates, so one bracket spans
    several axes.
    """
    for xs, ys in (([x_spine, x_spine], [y0, y1]),      # spine
                   ([x_spine, x_serif], [y1, y1]),      # top serif
                   ([x_spine, x_serif], [y0, y0])):     # bottom serif
        fig.add_artist(plt.Line2D(xs, ys, color=color, lw=lw,
                                  transform=fig.transFigure, clip_on=False,
                                  solid_capstyle="butt"))


def _ridge_data(tiers, lat_hi=0.25, z_thr=2.0, ref="wake"):
    """Per state x tier: normalised mean trace, SEM (across animals), peak latencies.

    ref="own"  -- fig5_summary.py's convention: subtract each state's OWN baseline and
                  min-max rescale per state, then scale height by responder count.
                  Amplitude is discarded on purpose; height means "how many responded".
    ref="wake" -- reference every state to the WAKE baseline and scale all three by
                  WAKE's amplitude for that tier. Nothing is subtracted per state and
                  nothing is rescaled per state, so REM's ridge STARTS HIGH (its raised
                  baseline) and MOVES LITTLE (its lost response). Under "own" both of
                  those facts are normalised away: the baseline by the subtraction, the
                  small modulation by the per-state rescale, which inflates a wiggle to
                  the same height as wake's real response.
                  Height is not scaled by responder count here, because that would also
                  scale the baseline offset, which is a level and not an amplitude.
    """
    probe = PC["RN"]["W"].index.get_level_values("probe").to_numpy()
    animal = np.array([str(p).split("_")[0] for p in probe])
    latwin = (times >= 0) & (times < lat_hi)
    out, n_max = {}, 1
    _refbase = PC["base_w"] if ref == "wake" else None
    for k, v in PC["RAW"].items():
        b = np.nanmean(v[:, pre], axis=1, keepdims=True)
        sd = np.nanstd(v[:, pre], axis=1, keepdims=True)
        # responder detection always uses the state's OWN baseline -- that is what
        # "did this neuron respond in this state" means, regardless of how the ridge
        # is later referenced for display.
        det = uniform_filter1d(v - b, 5, axis=1, mode="nearest")
        sub = det if ref == "own" else uniform_filter1d(v - _refbase, 5, axis=1,
                                                        mode="nearest")
        pkv = np.nanmax(det[:, latwin], axis=1)
        pki = np.nanargmax(np.where(np.isfinite(det[:, latwin]), det[:, latwin], -np.inf),
                           axis=1)
        resp = pkv > (z_thr * sd.ravel())
        out[k] = {}
        for t in tiers:
            m = (PC["tier"] == t)
            lats = times[latwin][pki[m & resp]] * 1000
            # mean +/- SEM across ANIMALS, as in the hero figure
            A_ = [np.nanmean(sub[m & (animal == a)], axis=0)
                  for a in np.unique(animal) if (m & (animal == a)).sum() >= 20]
            M = np.vstack(A_) if A_ else np.zeros((1, sub.shape[1]))
            mu = np.nanmean(M, axis=0)
            se = (np.nanstd(M, axis=0, ddof=1) / np.sqrt(len(M))) if len(M) > 1 else mu * 0
            out[k][t] = dict(raw_mu=mu, raw_se=se, lats=lats, n=int(resp[m].sum()))
            n_max = max(n_max, out[k][t]["n"])

    for t in tiers:
        if ref == "wake":
            # ONE scale per tier, taken from wake, applied to all three states
            w = out["W"][t]["raw_mu"]
            lo, amp = np.nanmin(w), max(np.nanmax(w) - np.nanmin(w), 1e-9)
            for k in out:
                d = out[k][t]
                d["mu"] = (d["raw_mu"] - lo) / amp
                d["se"] = d["raw_se"] / amp
                d["h"] = 1.0
        else:
            for k in out:
                d = out[k][t]
                lo = np.nanmin(d["raw_mu"])
                amp = max(np.nanmax(d["raw_mu"]) - lo, 1e-9)
                d["mu"] = (d["raw_mu"] - lo) / amp
                d["se"] = d["raw_se"] / amp
                d["h"] = max(d["n"] / n_max, 0.05)
    return out


def _draw_ridge(ax, d, offset, scheme, vscale, xlim, zbase=1, n_fine=320, kde_sigma=6.0):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Polygon as _Poly
    from scipy.ndimage import gaussian_filter1d
    t_ms = times * 1000
    msk = (t_ms >= xlim[0]) & (t_ms <= xlim[1])
    y = d["mu"][msk] * d["h"] * vscale + offset
    se = d["se"][msk] * d["h"] * vscale
    tp = t_ms[msk]
    lats = d["lats"][(d["lats"] >= xlim[0]) & (d["lats"] <= xlim[1])]

    if len(lats) > 5 and y.max() > offset + 1e-3:
        cnt, _ = np.histogram(lats, bins=n_fine, range=xlim)
        dens = gaussian_filter1d(cnt.astype(float), sigma=kde_sigma)
        dens = dens / max(dens.max(), 1e-9)
        cmap = LinearSegmentedColormap.from_list(
            "rg", ["#ffffff", scheme["fill_mid"], scheme["fill_dark"]], N=256)
        tv = np.linspace(xlim[0], xlim[1], n_fine)
        T = np.vstack([tv, tv])
        Y = np.vstack([np.full(n_fine, offset), np.full(n_fine, y.max())])
        Z = np.vstack([dens, dens])
        mesh = ax.pcolormesh(T, Y, Z, cmap=cmap, vmin=0, vmax=1, shading="gouraud",
                             zorder=zbase, rasterized=True)
        yf = np.interp(tv, tp, y)
        poly = _Poly(list(zip(tv, np.full(n_fine, offset))) + list(zip(tv[::-1], yf[::-1])),
                     closed=True, transform=ax.transData)
        ax.add_patch(poly); poly.set_visible(False); mesh.set_clip_path(poly)
    else:
        ax.fill_between(tp, offset, y, color=scheme["fill_mid"], alpha=.30, lw=0, zorder=zbase)
    ax.fill_between(tp, y - se, y + se, color=scheme["line"], alpha=.12, lw=0, zorder=zbase+3)
    ax.plot(tp, y, lw=2.0, color=scheme["line"], solid_capstyle="round", zorder=zbase+4)
    return y.max() - offset


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLICATION RENDERER — panel A at journal size, with journal craft
# ═══════════════════════════════════════════════════════════════════════════════
# Separate from fig5_panelA on purpose: that one is the exploration surface and
# should stay flexible. This one makes the decisions.
#
# WHAT MAKES IT "SCIENCE STYLE", concretely:
#   size      figure is specified in MILLIMETRES at the column width it will print
#             at, so point sizes mean what they say. A 11-inch figure shrunk to
#             180 mm in the typesetter turns 9 pt type into 5 pt.
#   type      one family, four sizes, no bold except the panel letter and state
#             names. Journals read as calm because nothing competes.
#   ink       no frames, no gridlines, ticks outward and short, only the ticks a
#             reader needs (-200 / 0 / 200). Every line that is not data is noise.
#   labels    tier names OUTSIDE the data, in the margin, with their n beneath --
#             white text on the image is for slides, not for print.
#   colourbar horizontal, short, three ticks, sitting in the white space above the
#             panels instead of occupying a full column. Clipping is disclosed by
#             the top tick reading "≥".
#   stimulus  a filled triangle on the time axis rather than a line across the data.
#   scale     the ridges get a scale bar, not an axis.
#   vector    heatmaps rasterised at 600 dpi, everything else vector, so the PDF is
#             small and the text stays selectable and crisp.
#
# Deliberately NOT included: arrows or callouts naming the result. A figure states
# what is shown; the finding belongs in the caption and the text.

def fig5_panelA_pub(fig=None, subplot_spec=None, tiers=("cortex", "thalamus", "brainstem"),
                    order="crowding_hz", norm="wake_peak", CMAX=1.15, xmax_ms=260,
                    seed=0, width_mm=240, height_mm=178, letter="A",
                    annotate_medians=True, ridge_ref="fig5", tier_counts=True,
                    heat_xlabels=True, dpi=450):
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    import matplotlib as _mpl
    ensure_panelC()
    tiers = list(tiers)
    A = _pc_matrices(norm)
    MM = 1 / 25.4
    TRI_ = chr(0x25b2)
    FS = dict(letter=13.0, state=11.5, tick=9.5, label=10.5, tier=10.0, small=9.0)

    # ── row order ───────────────────────────────────────────────────────────
    rng = np.random.default_rng(seed)
    o, bounds, sizes = [], [], []
    for t in tiers:
        w = np.flatnonzero(PC["tier"] == t)
        if order == "crowding_hz":
            c = np.nanmean(PC["RAW"]["R"][:, pre], axis=1)[w]
            k_ = -np.where(np.isnan(c), -np.inf, c)
        elif order == "crowding":
            c = np.asarray(PC["crowd"], float)[w]
            k_ = -np.where(np.isnan(c), -np.inf, c)
        else:
            reg = PC["region"][w]
            rank = {r: i for i, r in enumerate(rng.permutation(pd.unique(pd.Series(reg).dropna())))}
            k_ = np.array([rank.get(r, len(rank)) for r in reg], float)
            k_ = k_ * (len(k_) + 1.0) + rng.permutation(len(k_))
        o.append(w[np.argsort(k_, kind="stable")]); sizes.append(len(w))
        bounds.append(int(np.sum(sizes)))
    o = np.concatenate(o); NN = len(o); bnd = bounds[:-1]
    RD = (_ridge_data_fig5(tiers) if ridge_ref == "fig5"
          else _ridge_data(tiers, ref=ridge_ref))

    rc = {"font.family": "sans-serif",
          "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
          "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
          "xtick.major.size": 2.0, "ytick.major.size": 2.0,
          "xtick.direction": "out", "ytick.direction": "out",
          "pdf.fonttype": 42, "ps.fonttype": 42,
          "axes.spines.top": False, "axes.spines.right": False}
    with _mpl.rc_context(rc):
        own = fig is None
        if own:
            fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
            fig.patch.set_facecolor("white")
        gkw = dict(height_ratios=[3.3, 1.00], hspace=0.34, wspace=0.055)
        if subplot_spec is None:
            G = fig.add_gridspec(2, 3, left=.200, right=.980, top=.720, bottom=.105, **gkw)
        else:
            G = GridSpecFromSubplotSpec(2, 3, subplot_spec=subplot_spec, **gkw)

        t_ms = times * 1000
        STx = [("W", "Wake", _HERO_SC["W"]), ("N", "NREM", _HERO_SC["N"]),
               ("R", "REM", _HERO_SC["R"])]
        xt = [v for v in (-200, -100, 0, 100, 200) if v <= xmax_ms]

        # ── heatmaps ────────────────────────────────────────────────────────
        a0 = None
        for j, (k, lab, col) in enumerate(STx):
            ax = fig.add_subplot(G[0, j], sharey=a0) if a0 is not None else fig.add_subplot(G[0, j])
            if a0 is None:
                a0 = ax
            im = ax.imshow(np.clip(uniform_filter1d(A[k][o], 5, axis=1, mode="nearest"),
                                   0, CMAX), aspect="auto", cmap="magma",
                           vmin=0, vmax=CMAX, interpolation="antialiased",
                           extent=[t_ms[0], t_ms[-1], NN, 0], rasterized=True)
            # NOT interpolation="nearest". At print width each panel is ~380 px tall
            # for 16,519 rows, so "nearest" SAMPLES every ~43rd row instead of
            # averaging them -- the image fills with aliasing speckle that looks like
            # data. "antialiased" resamples, which is what downsampling requires.
            im.set_zorder(0)
            ax.set_xlim(t_ms[0], xmax_ms)
            # The heatmap row keeps its own time labels: it is separated from the
            # ridge row by a wide gap, so a shared axis is not readable across it.
            ax.set_xticks(xt)
            if heat_xlabels:
                ax.tick_params(axis="x", labelsize=FS["tick"], length=2.0, pad=2.0)
                if j == 1:
                    ax.set_xlabel("time from stimulus (ms)", fontsize=FS["label"],
                                  labelpad=2.0)
            else:
                # embedded and short: one time axis for the panel, on the ridges
                ax.set_xticklabels([]); ax.tick_params(axis="x", length=1.5)
            ax.set_title(lab, fontsize=FS["state"], color=col, pad=3, fontweight="bold")
            for sp in ax.spines.values():
                sp.set_visible(False)
            for y_ in bnd:                                  # tier separators
                ax.axhline(y_, color="w", lw=0.9)
            if j == 0:
                ax.set_yticks([]); ax.set_ylabel("")
                edges = [0] + bnd + [NN]
                _AB = {"cortex": "CTX", "thalamus": "THAL", "brainstem": "BS"}
                _yt = ax.get_yaxis_transform()        # x: axes frac, y: DATA (rows)
                for t, y0, y1 in zip(tiers, edges[:-1], edges[1:]):
                    ymid = 0.5 * (y0 + y1)
                    _lab2 = _AB.get(t, t[:4].upper())
                    if tier_counts:
                        _lab2 += f"  {y1 - y0:,}"
                    ax.text(-0.022, ymid, _lab2, transform=_yt, ha="right",
                            va="center", fontsize=FS["tier"] - 1.5, color="#1a1a1a")
            else:
                ax.set_yticks([])

        # ── colourbar: horizontal, short, in the white space above ──────────
        # ── TOP STRIP, positioned RELATIVE to this panel's own axes ────────
        # Absolute figure fractions only work when the panel owns the whole figure.
        # Embedded in another figure's gridspec they land somewhere else entirely,
        # so every offset below is a fraction of the heatmap row's own height.
        _p0, _p2 = a0.get_position(), fig.axes[2].get_position()
        _HR = _p0.y1 - _p0.y0                      # heatmap row height
        Y_BAR, H_BAR = _p0.y1 + 0.38 * _HR, 0.030 * _HR + 0.008
        Y_TITLE      = Y_BAR + H_BAR + 0.055 * _HR
        CB_W         = 0.42 * (_p2.x1 - _p0.x0)
        _CX          = 0.5 * (_p0.x0 + _p2.x1)     # centred on the three panels

        cax = fig.add_axes([_CX - CB_W / 2, Y_BAR, CB_W, H_BAR])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.outline.set_visible(False)
        cb.set_ticks([0, CMAX / 2, CMAX])
        cb.set_ticklabels(["0", f"{CMAX/2:.2f}".rstrip("0").rstrip("."), f"\u2265{CMAX:g}"])
        cb.ax.tick_params(labelsize=FS["small"], length=0, pad=3.0)
        fig.text(_CX, Y_TITLE, "firing rate  (fraction of each neuron's own wake peak)",
                 ha="center", va="bottom", fontsize=FS["label"], color="#333")
        # ── ridges ──────────────────────────────────────────────────────────
        gap, b0 = 1.0, None
        for j, (k, lab, col) in enumerate(STx):
            ax = fig.add_subplot(G[1, j], sharey=b0) if b0 is not None else fig.add_subplot(G[1, j])
            if b0 is None:
                b0 = ax
            for i, t in enumerate(tiers):
                y0 = (len(tiers) - 1 - i) * gap
                ax.axhline(y0, color="#dcdcdc", lw=0.4, zorder=0)
                _draw_ridge(ax, RD["W"][t], y0, _RIDGE_SCHEME["W"], gap * .80,
                            (t_ms[0], xmax_ms), zbase=1)
                if k != "W":
                    _draw_ridge(ax, RD[k][t], y0, _RIDGE_SCHEME[k], gap * .80,
                                (t_ms[0], xmax_ms), zbase=10)
            ax.set_xlim(t_ms[0], xmax_ms)
            ax.set_ylim(-gap * .30, len(tiers) * gap)
            ax.set_yticks([]); ax.set_xticks(xt)
            ax.tick_params(axis="x", labelsize=FS["tick"], length=2.0, pad=1.5)
            ax.set_xlabel("time from stimulus (ms)" if j == 1 else "",
                          fontsize=FS["label"], labelpad=1.5)
            for sp in ("left", "right", "top"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color("#666")
            # stimulus marker: a glyph on the axis, not a rule through the data
            ax.plot([0], [-gap * .30], marker="^", ms=2.6, color="#1a1a1a",
                    clip_on=False, zorder=6)
            if j == 0:
                y_lo = gap * 2.02
                ax.plot([-0.085, -0.085], [y_lo, y_lo + gap * .80],
                        transform=ax.get_yaxis_transform(), color="#1a1a1a", lw=1.4,
                        clip_on=False, solid_capstyle="butt")
                ax.text(-0.085, y_lo + gap * .92, "1" + "×",
                        transform=ax.get_yaxis_transform(),
                        fontsize=FS["small"] - 1, va="bottom", ha="center", color="#333")
                _ab = {"cortex": "ctx", "thalamus": "thal", "brainstem": "bs"}
                for i2, t2 in enumerate(tiers):
                    yy = ((len(tiers) - 1 - i2) * gap + gap * .34 + gap * .30) / (len(tiers) * gap + gap * .30)
                    ax.text(-0.025, yy, _ab.get(t2, t2[:4]), transform=ax.transAxes,
                            fontsize=FS["small"] - 1.5, ha="right", va="center",
                            color="#666")

        # ── the point a reader will otherwise miss: these are the SAME rows ──
        # Three heatmaps side by side read as three populations unless told otherwise.
        # The spanning bracket says "one set of neurons"; the arrows between panels say
        # "followed into". Both describe the DESIGN, not the result, so they belong on
        # the figure rather than only in the caption.
        pA, pB, pC = (fig.axes[i].get_position() for i in (0, 1, 2))
        # Rotated, in the left margin, spanning the heatmap block it describes.
        # Horizontal at the top it had to share a line with the colour-bar title and
        # grew into it as soon as n reached five digits.
        fig.text(pA.x0 - 0.082, (pA.y0 + pA.y1) / 2,
                 f"wake responders    n = {NN:,}", rotation=90,
                 ha="center", va="center", fontsize=FS["label"], color="#333")
        # bracket spanning every tier block, so the label visibly covers all of them
        _span_bracket(fig, pA.x0 - 0.062, pA.x0 - 0.048, pA.y0, pA.y1,
                      lw=1.0, color="#555")

        # what the ridge row IS -- descriptive, so a reader never has to guess

        if letter:
            fig.text(0.010, 0.980, letter, fontsize=FS["letter"], fontweight="bold",
                     ha="left", va="top", color="#111")
        if own:
            # The figure is 180 mm wide because that is its PRINT width. The on-screen
            # preview must therefore be rendered at print resolution or it shows a
            # quarter-size image of a 16,519-row heatmap and looks broken -- which is
            # a preview artifact, not the figure. 300 dpi over 180 mm is ~2130 px.
            fig.set_dpi(dpi)
    print(f"pub panel: {NN:,} neurons | " + "  ".join(f"{t} {n:,}" for t, n in zip(tiers, sizes))
          + f" | {width_mm}×{height_mm} mm")
    return fig, dict(heat=a0, ridge=b0, cbar=cb, order=o, bounds=bnd)


def check_text_overlaps(fig, pad=1.0, verbose=True):
    """Report every pair of text artists whose rendered boxes intersect.

    Hand-placed fig.text/ax.text are invisible to matplotlib's layout engine, so
    nothing warns when two of them collide -- which is how this panel accumulated
    five overlapping labels across as many rounds of "fix the overlap". This
    measures the drawn extents instead of trusting the coordinates.
    """
    fig.canvas.draw()
    items = []
    for ax in fig.axes:
        cand = list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels())
        if ax.get_title():
            cand.append(ax.title)
        for lbl in (ax.xaxis.label, ax.yaxis.label):
            if lbl.get_text().strip():
                cand.append(lbl)
        for t in cand:
            if t.get_text().strip() and t.get_visible():
                items.append((t, f"ax:{t.get_text()[:28]!r}"))
    for t in fig.texts:
        if t.get_text().strip():
            items.append((t, f"fig:{t.get_text()[:28]!r}"))
    boxes = []
    for t, name in items:
        try:
            boxes.append((t.get_window_extent(fig.canvas.get_renderer()), name))
        except Exception:
            pass
    hits = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][0].expanded(1.0, 1.0), boxes[j][0]
            if (a.x0 - pad < b.x1 and b.x0 < a.x1 + pad
                    and a.y0 - pad < b.y1 and b.y0 < a.y1 + pad):
                hits.append((boxes[i][1], boxes[j][1]))
    if verbose:
        print(f"  overlap check: {len(boxes)} text items, {len(hits)} collisions")
        for a, b in hits:
            print(f"    COLLIDE  {a}  <->  {b}")
    return hits


def _ridge_data_fig5(tiers, lat_hi=0.30):
    """fig5_summary.py's ridge recipe, exactly.

    From code/figures/fig5_summary.py (build_traces + _draw_state_ridge):
        trace  = per-group mean, MIN-MAX normalised per state x group, then its own
                 pre-stimulus baseline subtracted
        height = h = n_responders(state, group) / n_max, so the ridge is SHORT where
                 few neurons respond. This is what makes REM small there, and it is
                 the piece I had dropped.
        fill   = KDE of exc_peak_s, the per-state responder peak latency

    Responder counts and latencies come from df_responders, the same source that file
    uses -- not from a threshold invented here. That also settles the 54% vs 19%
    discrepancy: the 2 SD stand-in counted roughly three times too many REM responders,
    so REM's ridge was roughly three times too tall.
    """
    import sys as _s
    if _PC_CFG_PATH not in _s.path:
        _s.path.insert(0, _PC_CFG_PATH)
    import config as _cfg

    rp = pd.read_parquet(Path(_cfg.PROCESSED) / "df_responders.parquet",
                         columns=["subject_expt_probe", "cluster_ids", "stimulus",
                                  "state", "is_responder", "exc_peak_s"])
    ix = PC["RN"]["W"].index.to_frame(index=False)
    ix.columns = ["subject_expt_probe", "cluster_ids", "stimulus"]
    ix["tier"] = PC["tier"]
    rp = rp.merge(ix, on=["subject_expt_probe", "cluster_ids", "stimulus"], how="inner")

    probe = PC["RN"]["W"].index.get_level_values("probe").to_numpy()
    animal = np.array([str(p).split("_")[0] for p in probe])

    out, n_max = {}, 1
    for k, v in PC["RAW"].items():
        b = np.nanmean(v[:, pre], axis=1, keepdims=True)
        sub = uniform_filter1d(v - b, 5, axis=1, mode="nearest")
        out[k] = {}
        for t in tiers:
            m = (PC["tier"] == t)
            r = rp[(rp.state == k) & (rp.tier == t) & (rp.is_responder == 1)]
            lats = r.exc_peak_s.dropna().to_numpy() * 1000
            lats = lats[(lats >= 0) & (lats <= lat_hi * 1000)]
            A_ = [np.nanmean(sub[m & (animal == a)], axis=0)
                  for a in np.unique(animal) if (m & (animal == a)).sum() >= 20]
            M = np.vstack(A_) if A_ else np.zeros((1, sub.shape[1]))
            mu = np.nanmean(M, axis=0)
            se = (np.nanstd(M, axis=0, ddof=1) / np.sqrt(len(M))) if len(M) > 1 else mu * 0
            amp = max(np.nanmax(mu) - np.nanmin(mu), 1e-9)          # per state x tier
            mu_n = (mu - np.nanmin(mu)) / amp
            mu_n = mu_n - np.nanmean(mu_n[pre])                     # own baseline
            out[k][t] = dict(mu=mu_n, se=se / amp, lats=lats, n=int(len(r)))
            n_max = max(n_max, out[k][t]["n"])
    for k in out:
        for t in out[k]:
            out[k][t]["h"] = max(out[k][t]["n"] / n_max, 0.05)      # THE height rule
    return out
