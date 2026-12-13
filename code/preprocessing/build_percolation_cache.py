# %% ═══════════════════ PERCOLATION CACHE — per-region trial matrices ═════════
"""
Time-resolved per-region trial matrices: the data source for the cortical-percolation
analyses (composite_percolation, percolation_atlas, cortical_percolation_index).

HARVESTED INTO THE REPO from revision/build_cortex_trialmats_psths.py (2026-08-26), which
had no in-repo producer, so region_trialmats_psths/ could not be regenerated from a clone.
Renamed for what it is FOR rather than how it is made, and written to a new directory so
the 2026-08 cache stays readable while notebooks migrate.

WHY IT EXISTS AT ALL: percolation asks "which cortical areas were recruited, and when, on
THIS trial". That needs per-trial x per-time x per-region together. psth_cache is
trial-averaged (no per-trial axis), off_truncation's per_trial.csv has no time axis, and
the per-cluster parquets have all three but are 143 GB. This is the ~1000x reduction that
makes the question tractable: one row per (probe, trial, state, stimulus, region, bin),
carrying the summed rate `s` and the contributing unit count `n`, so fr = s/n.

WHAT CHANGED vs the 2026-08 version, all of it forced:
  * input     glob("*_perCL_kr.csv") matched 0 files -- the KR CSVs were retired in the
              2026-09 reprocess and moved to psths_beforestimtimescorr/. Reads the typed
              parquets now, with column projection instead of CSV chunking.
  * cohort    none -> per-file cohort.in_cohort(), so the 7 post-publication animals are
              included or excluded deliberately (DISCO_COHORT), not by accident.
  * stimuli   none -> cohort.rename_stimuli(), so the FAST_ISI animals' 2.087 s train
              click does not pool with real clicks.
  * states    ["N", "Arousal from N"] -> every scored state. The old pair could not
              support any cross-state percolation, which is half of what it is wanted for.
  * window    -197.5..397.5 ms -> WIDE_WIN below. The OFF strata now turn on whether an
              OFF was already underway at the stimulus, which the old grid could not show.

Output
    <out>/_perfile_cache/<probe>.parquet                      resume unit, one per probe
    <out>/REGION_<area>/<area>_STATE-<st>_STIM-<stim>_heat.npy   trials x time
    <out>/                          ..._time.npy                 the time grid
    <out>/                          ..._trialmetrics.csv         baseline/evoked per trial

Run:  DISCO_COHORT=extended nice -n 10 python code/preprocessing/build_percolation_cache.py
      DISCO_PERC_WORKERS=6 to change parallelism; DISCO_PERC_OUT to redirect.
"""
from __future__ import annotations

import glob
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # code/
import cohort                                                          # noqa: E402

import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import PSTH_DIR, ARTIFACT                         # DISCO_ARTIFACT switches these

BASE = str(_P(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3")) / "disco-per-cl")
SRC  = str(PSTH_DIR)          # raw psths/ or psths_post_artifact/, per DISCO_ARTIFACT
# The output must split too, or a masked run silently overwrites the published cache that
# _cascade_pool.parquet is built from.
_SUF = "" if ARTIFACT == "raw" else f"_{ARTIFACT}"
ROOT = os.environ.get("DISCO_PERC_OUT", f"{BASE}/percolation_cache{_SUF}")
CACHE = f"{ROOT}/_perfile_cache"

# Wider than the 2026-08 grid (-197.5..397.5): the OFF strata distinguish an OFF that was
# already underway at the stimulus from one that starts after it, and that is invisible
# without pre-stimulus coverage. 5 ms bins to match the source.
WIDE_WIN = (-0.4975, 0.4975)
TGT  = np.round(np.arange(WIDE_WIN[0], WIDE_WIN[1] + 1e-9, 0.005), 4)
WIN  = (TGT[0] - 0.0026, TGT[-1] + 0.0026)

BASE_WIN, EVO_WIN = (-0.050, 0.0), (0.0, 0.25)
NWORK = int(os.environ.get("DISCO_PERC_WORKERS", "6"))
EXCLUDE_STIMS = {"movie", "usv"}

# Isocortex at region_base granularity -- the level percolation counts areas at.
ISO = {"ACA","ACAd","ACAv","AI","AId","AIp","AIv","AUD","AUDd","AUDp","AUDpo","AUDv","ECT",
       "FRP","GU","ILA","MOp","MOs","ORB","ORBl","ORBm","ORBvl","PERI","PL","PTLp","RSP",
       "RSPagl","RSPd","RSPv","SSp","SSs","TEa","VISC","VISa","VISal","VISam","VISl",
       "VISli","VISp","VISpl","VISpm","VISpor","VISrl"}

USE = ["trial_time","cluster_ids","bin_time","state","stimulus","fr_hz",
       "region_base","subject_expt_probe"]
GRP = ["subject_expt_probe","trial_time","state","stimulus","region_base","bin_time"]


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def tag(s): return re.sub(r"[^A-Za-z0-9]+", "", str(s))
def _sep_of(f): return os.path.basename(f).replace("_perCL_trials.parquet", "")


def process_file(f):
    out = f"{CACHE}/{_sep_of(f)}.parquet"
    if os.path.exists(out):
        return (f, -1)
    sep = _sep_of(f)
    if not cohort.in_cohort(sep):
        pd.DataFrame(columns=GRP + ["s", "n"]).to_parquet(out)
        return (f, -2)
    d = pd.read_parquet(f, columns=USE)
    d = d[(d.bin_time >= WIN[0]) & (d.bin_time <= WIN[1])]
    d = d[d.region_base.astype(str).isin(ISO)]
    # FAST_ISI animals' `click` is a 2.087 s train click; must not pool with real clicks.
    d["stimulus"] = cohort.rename_stimuli(cohort.split_probe_key(sep)[0],
                                          d.stimulus.astype(str).str.lower())
    d = d[~d.stimulus.isin(EXCLUDE_STIMS)]
    if d.empty:
        pd.DataFrame(columns=GRP + ["s", "n"]).to_parquet(out)
        return (f, 0)
    r = (d.groupby(GRP, observed=True).fr_hz.agg(s="sum", n="size").reset_index())
    r.to_parquet(out)
    del d
    return (f, len(r))


def main():
    os.makedirs(CACHE, exist_ok=True)
    files = sorted(glob.glob(f"{SRC}/*_perCL_trials.parquet"))
    log(f"{len(files)} probes | cohort={os.environ.get('DISCO_COHORT','extended')} "
        f"| {NWORK} workers | grid {TGT[0]*1000:.1f}..{TGT[-1]*1000:.1f} ms ({len(TGT)} bins)")
    log(f"out -> {ROOT}")

    done = 0
    with ProcessPoolExecutor(max_workers=NWORK) as ex:
        futs = {ex.submit(process_file, f): f for f in files}
        for fu in as_completed(futs):
            f, nr = fu.result(); done += 1
            note = {-1: "cached", -2: "not in cohort", 0: "empty"}.get(nr, f"rows={nr}")
            log(f"[{done}/{len(files)}] {_sep_of(f)[:44]}  {note}")

    log("combining per-file caches...")
    parts = [pd.read_parquet(p) for p in sorted(glob.glob(f"{CACHE}/*.parquet"))]
    parts = [p for p in parts if len(p)]
    D = pd.concat(parts, ignore_index=True)
    D = D.groupby(GRP, observed=True).agg(s=("s", "sum"), n=("n", "sum")).reset_index()
    D["fr"] = D.s / D.n
    D["trial_uid"] = D.subject_expt_probe.astype(str) + "::" + D.trial_time.astype(str)
    log(f"pooled rows={len(D):,}  areas={D.region_base.nunique()}  "
        f"states={sorted(D.state.unique())}")

    bmask = (TGT >= BASE_WIN[0]) & (TGT < BASE_WIN[1])
    emask = (TGT >= EVO_WIN[0]) & (TGT < EVO_WIN[1])
    for area in sorted(D.region_base.unique()):
        outdir = f"{ROOT}/REGION_{tag(area)}"; os.makedirs(outdir, exist_ok=True)
        da = D[D.region_base == area]
        for (state, stim), blk in da.groupby(["state", "stimulus"], observed=True):
            piv = blk.pivot_table(index="trial_uid", columns="bin_time", values="fr")
            bt, M = piv.columns.to_numpy(), piv.to_numpy()
            H = np.vstack([np.interp(TGT, bt, row) for row in M])
            tm = pd.DataFrame({"trial_uid": piv.index.to_numpy(),
                               "baseline_fr": np.nanmean(H[:, bmask], 1),
                               "evoked_fr":   np.nanmean(H[:, emask], 1)})
            tm = tm.sort_values("baseline_fr"); order = tm.index.to_numpy()
            tm["trial_rank"] = np.arange(len(tm))
            b = f"{tag(area)}_STATE-{tag(state)}_STIM-{tag(stim)}"
            np.save(f"{outdir}/{b}_heat.npy", H[order])
            np.save(f"{outdir}/{b}_time.npy", TGT)
            tm.to_csv(f"{outdir}/{b}_trialmetrics.csv", index=False)
        log(f"saved {area}: " + "  ".join(
            f"{st}={da[da.state == st].trial_uid.nunique()}"
            for st in sorted(da.state.unique())))

    nan = D.trial_uid.str.split("::").str[0].str.split("_discoflow").str[0].nunique()
    log(f"DONE areas={D.region_base.nunique()} trials={D.trial_uid.nunique():,} animals={nan}")


if __name__ == "__main__":
    main()
