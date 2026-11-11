#!/usr/bin/env python
"""Time-resolved count of ACTIVE neurons per trial (TIER: cortex by default): how many neurons are already
active at each 5 ms bin after the stimulus.

"Active" uses the population-classes rule unchanged (build_population_classes.py, bs1sd):
per neuron and per trial, threshold = mean + 1 SD (SD floored at 0.1 Hz) of that neuron's
own fr_hz over -1..0 s of THAT trial; in NREM only the UP-state (above-median) baseline
bins count. A neuron is above threshold in a bin when fr_hz > threshold. Population
classes then collapses this to one flag per trial; here the bin axis is kept.

Per probe x region x state x trial x bin (-0.2 .. 0.4 s):
    n_all     units in the region with data on the trial
    n_above   units above threshold in that bin                       (instantaneous)
    cum1      units above threshold in ANY bin from 0 ms up to here   ("already active")
    cum2      same, but requiring 2 consecutive bins (10 ms) above threshold
    pcum1/2   cum1/cum2 counted from -200 ms instead of 0 ms

pcum gives the CHANCE curve: a 1 SD threshold is crossed by noise alone, so the
cumulative count rises without a stimulus. For a lag L < 200 ms, chance recruitment is
pcum at bin -0.2 + L, which sits entirely before the stimulus; compare it with cum at L.

Builds every probe in PSTH_DIR (the cohort superset): filter the cohort at read time with
config.select_cohort. DISCO_ARTIFACT picks the input tree and the output folder, and the
offset-artifact bins never count as above threshold (a no-op for flash, an LED).

Output: REVISION_OUT/active_timecourse.parquet for flash, active_timecourse_<stims>.parquet
otherwise (one shard per probe first, crash-safe).
Env: STIMS (comma list, default "flash"), N_WORKERS (default 8).
"""
import os, sys, glob, time, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # put code/ on path
import config as _cfg
from config import PSTH_DIR, REVISION_OUT

STIMS     = [s.strip() for s in os.environ.get("STIMS", "flash").split(",") if s.strip()]
# REM added 2026-11-02. The UP-state baseline restriction in thresholds() is already
# conditioned on st == "N", so REM correctly takes mean + 1 SD over its WHOLE
# pre-stimulus window: REM has no UP/DOWN structure to select bins from.
STATES    = ["W", "N", "R"]
N_WORKERS = int(os.environ.get("N_WORKERS", "8"))

# same cortex set as build_population_classes (AUD/SSs hold no units; VISl excluded there)
CORTEX = {"VISp", "VISpm", "VISa", "VISam", "SSp", "MOp", "MOs", "ACA", "RSP"}

# TIER (env, default "cortex") picks which regions are counted. Added 2026-11-03 so the
# same per-trial measure can be read off the thalamus and the brainstem; "cortex" is
# unchanged and still writes the original unsuffixed filenames, so every existing
# consumer and every existing output is untouched.
#
# The thalamic list is NOT invented here. regions.py carries no thalamus set, so the repo
# keeps an explicit literal in notebooks/revision_reply/04_rem_crowding/_panelC_orderings.py
# (_PC_TH) and that is what panel A's tier labels use; it is copied verbatim rather than
# re-derived, because two different thalamus definitions in one figure would be worse than
# one that lives in two places.
THALAMUS = {"PO", "MD", "VPM", "VPL", "LD", "LP", "LGd", "LGv", "VAL", "VM", "PF", "CL",
            "CM", "PCN", "PVT", "RT", "MGv", "MGm", "MGd", "MH", "LH"}
_BS_SUBDIV = r"^(SC(dg|dw|ig|iw|op|sg|zo)|IC[cde])$"     # _panelC_orderings' same regex


def _tier_regions(tier):
    """Region set for a tier, plus the subdivision regex the brainstem needs."""
    if tier == "cortex":
        return CORTEX, None
    if tier == "thalamus":
        return THALAMUS, None
    if tier == "brainstem":
        import importlib.util as _ilu
        _sp = _ilu.spec_from_file_location(
            "_bat_regions",
            Path(__file__).resolve().parents[2].parent / "revision" / "regions.py")
        _m = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_m)
        return set(_m.BRAINSTEM_SET), _BS_SUBDIV
    raise SystemExit(f"TIER must be cortex|thalamus|brainstem, got {tier!r}")


TIER = os.environ.get("TIER", "cortex").strip().lower()

BASE_WIN  = (-1.0, 0.0)
OUT_WIN   = (-0.2, 0.4)
PRE_START = -0.2
SD_FLOOR  = 0.1
MIN_UNITS = 5

# flash keeps the original unsuffixed name; any other stimulus set gets its own files, so a
# run can never pick up shards (or overwrite the output) of a different stimulus set
_TAG      = "" if STIMS == ["flash"] else "_" + "-".join(STIMS)
_TAG     += "" if TIER == "cortex" else f"_{TIER}"       # cortex keeps the original names
OUT_DIR   = Path(REVISION_OUT) / f"active_timecourse{_TAG}_shards"
OUT_PATH  = Path(REVISION_OUT) / f"active_timecourse{_TAG}.parquet"
COLS = ["trial_time", "trial_idx", "cluster_ids", "bin_time", "fr_hz", "state", "stimulus",
        "region_base", "subject_expt_probe"]


def thresholds(base, upstate):
    """base: units x trials x bins. Same rule as build_population_classes thr_sd_naive /
    thr_sd_up: mean + 1 SD of the trial's own baseline, UP-state bins only for NREM
    (falls back to all bins when fewer than 5 are above the median)."""
    if not upstate:
        return base.mean(2) + np.maximum(base.std(2, ddof=1), SD_FLOOR)
    med = np.median(base, axis=2, keepdims=True)
    up = base > med
    nup = up.sum(2)
    b = np.where(up, base, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # units with no UP bins -> fallback below
        thr = np.nanmean(b, 2) + np.maximum(np.nanstd(b, 2, ddof=1), SD_FLOOR)
    allb = base.mean(2) + np.maximum(base.std(2, ddof=1), SD_FLOOR)
    return np.where(nup >= 5, thr, allb)


def cumulative(above, start):
    """units x trials x bins -> trials x bins: number of units that crossed at or after
    bin `start` and at or before each bin (1-bin and 2-consecutive-bin rules)."""
    a = above.copy(); a[:, :, :start] = False
    c1 = np.maximum.accumulate(a, axis=2).sum(0)
    run2 = np.zeros_like(a); run2[:, :, 1:] = a[:, :, 1:] & a[:, :, :-1]
    run2[:, :, :start + 1] = False            # both bins of the pair must be >= start
    c2 = np.maximum.accumulate(run2, axis=2).sum(0)
    return c1, c2


# Per-probe shards are reused when present, which makes a rerun cheap -- and makes a
# CONFIG CHANGE SILENT. Adding "R" to STATES on 2026-11-02 completed in 0.2 min with
# every probe "cached" and produced no REM at all. FORCE exists so a changed STATES,
# STIMS or window can be rebuilt without hand-deleting the shard tree.
FORCE = os.environ.get("DISCO_ACTIVE_FORCE", "").strip().lower() in ("1", "true", "yes")


def process_probe(path):
    probe = os.path.basename(path).replace("_perCL_trials.parquet", "")
    shard = OUT_DIR / f"{probe}.parquet"
    if shard.exists() and not FORCE:
        return probe, -1
    try:
        df = pd.read_parquet(path, columns=COLS, filters=[
            ("stimulus", "in", STIMS), ("state", "in", STATES),
            ("bin_time", ">=", BASE_WIN[0]), ("bin_time", "<", OUT_WIN[1])])
    except Exception as e:
        print(f"  SKIP {probe}: {e}", flush=True); return probe, 0
    _regs, _sub = _tier_regions(TIER)
    _rb = df.region_base.astype(str)
    df = df[_rb.isin(_regs) | (_rb.str.match(_sub) if _sub else False)]
    out = []
    if not df.empty:
        bt = np.round(np.sort(df.bin_time.unique()), 6)
        ib = (bt >= BASE_WIN[0]) & (bt < BASE_WIN[1])
        io = (bt >= OUT_WIN[0]) & (bt < OUT_WIN[1])
        i0 = int(np.searchsorted(bt[io], 0.0 - 1e-9))         # first bin >= 0 in the out window
        ip = int(np.searchsorted(bt[io], PRE_START - 1e-9))
        for (reg, stim, st), g in df.groupby(["region_base", "stimulus", "state"], observed=True):
            units = np.sort(g.cluster_ids.unique()); trials = np.sort(g.trial_time.unique())
            if len(units) < MIN_UNITS or len(trials) < 1:
                continue
            ui = np.searchsorted(units, g.cluster_ids.values)
            ti = np.searchsorted(trials, g.trial_time.values)
            bi = np.searchsorted(bt, np.round(g.bin_time.values, 6))
            X = np.full((len(units), len(trials), len(bt)), np.nan, np.float32)
            X[ui, ti, bi] = g.fr_hz.values
            have = ~np.isnan(X).all(2)                         # unit present on this trial
            X = np.nan_to_num(X, nan=0.0)
            thr = thresholds(X[:, :, ib], upstate=(st == "N"))
            Y = X[:, :, io]
            above = (Y > thr[:, :, None]) & have[:, :, None]
            art = _cfg.artifact_bins(stim, bt[io])
            if art.any():
                above[:, :, art] = False
            n_all = have.sum(0)
            n_above = above.sum(0)
            c1, c2 = cumulative(above, i0)
            p1, p2 = cumulative(above, ip)
            tidx = g.drop_duplicates("trial_time").set_index("trial_time").trial_idx.reindex(trials).values
            nT, nB = n_above.shape
            out.append(pd.DataFrame({
                "probe": probe, "region_base": reg, "stimulus": stim, "state": st,
                "trial_time": np.repeat(trials, nB), "trial_idx": np.repeat(tidx, nB),
                "bin_time": np.tile(bt[io], nT).astype(np.float32),
                "n_all": np.repeat(n_all, nB).astype(np.int16),
                "n_above": n_above.ravel().astype(np.int16),
                "cum1": c1.ravel().astype(np.int16), "cum2": c2.ravel().astype(np.int16),
                "pcum1": p1.ravel().astype(np.int16), "pcum2": p2.ravel().astype(np.int16)}))
    res = (pd.concat(out, ignore_index=True) if out else
           pd.DataFrame(columns=["probe", "region_base", "stimulus", "state", "trial_time",
                                 "trial_idx", "bin_time", "n_all", "n_above", "cum1", "cum2",
                                 "pcum1", "pcum2"]))
    tmp = shard.with_suffix(".tmp")
    res.to_parquet(tmp, index=False, compression="zstd"); os.replace(tmp, shard)
    return probe, len(res)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"stims={STIMS} states={STATES} force={FORCE}", flush=True)
    files = sorted(glob.glob(str(PSTH_DIR / "*_perCL_trials.parquet")))
    print(_cfg.describe(), flush=True)
    print(f"stims={STIMS} states={STATES} probes={len(files)} workers={N_WORKERS}\n"
          f"out={OUT_PATH}", flush=True)
    t0 = time.time(); done = 0
    with Pool(N_WORKERS) as pool:
        for probe, n in pool.imap_unordered(process_probe, files):
            done += 1
            print(f"[{time.strftime('%H:%M:%S')}] {done}/{len(files)} {probe}: "
                  f"{'cached' if n < 0 else f'{n:,} rows'}", flush=True)
    shards = sorted(OUT_DIR.glob("*.parquet"))
    D = pd.concat((pd.read_parquet(p) for p in shards), ignore_index=True)
    for c in ("probe", "region_base", "stimulus", "state"):
        D[c] = D[c].astype("category")
    # self-checks: counts are nested and bounded
    assert (D.cum2 <= D.cum1).all() and (D.cum1 <= D.n_all).all() and (D.n_above <= D.n_all).all()
    assert (D.loc[D.bin_time < 0, ["cum1", "cum2"]] == 0).all().all()
    assert (D.pcum1 >= D.cum1).all()
    D.to_parquet(OUT_PATH, index=False, compression="zstd")
    print(f"wrote {len(D):,} rows from {len(shards)} shards in {(time.time()-t0)/60:.1f} min "
          f"-> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
