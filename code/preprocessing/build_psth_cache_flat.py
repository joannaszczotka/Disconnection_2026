#!/usr/bin/env python
"""
Flat psth_cache parquet -> revision/outputs/psth_cache.parquet

Recovered producer. This file had NO script on disk (written from an inline session
heredoc on 2026-08-31, i.e. PRE stim-time fix) yet it is read by
`Disconnection/notebooks/{mechanisms,rem_dprime,rem_signal_detection_heatmaps}.ipynb`
and by `code/figures/{figS4_incr_decrFR,figS10b_spontaneousFRtables}.py`.

It is NOT the same artifact as `data/processed/psth_cache/` (the sharded per-tier cache
built by build_psth_cache.py). Differences that matter:
  - sharded holds `histology` (ACAd5); flat holds `region` == region_base (ACA)
  - sharded has stimuli {click, flash, movie, puff}; the flat file also has `usv`
  - sharded spans +/-1 s in 400 bins; flat spans [-0.3, 0.5) in 160 bins
  - sharded carries all 7 states; flat is W/N/R only
So the flat file is built from the per-CL *avg* parquets directly, which is what this
script does -- reading the sharded cache instead would silently drop `usv`.

Spec reverse-engineered from the old file (45,468,800 rows / 31,485 neurons):
    states   W, N, R
    bin_time [-0.3, 0.5)      5 ms bins
    columns  cluster_ids, state, stimulus, bin_time, fr_hz, region, probe
             (probe == subject_expt_probe, region == region_base)

Source is the POST-fix per-CL avg parquets written by prep_PSTHs.py.
Run:  OMP_NUM_THREADS=4 nice -n 10 python code/preprocessing/build_psth_cache_flat.py
"""
from pathlib import Path
import os, sys, glob, json, time
import pandas as pd

import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import PSTH_DIR, PSTH_SIBLINGS, REVISION_OUT   # DISCO_ARTIFACT switches these

DATA_ROOT = Path(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3"))

OUT_DIR   = REVISION_OUT
OUT_PQ    = OUT_DIR / "psth_cache.parquet"
MANIFEST  = OUT_DIR / "psth_cache.manifest.json"

STATES  = ["W", "N", "R"]
BIN_LO, BIN_HI = -0.3, 0.5
USECOLS = ["cluster_ids", "state", "stimulus", "bin_time", "fr_hz",
           "region_base", "subject_expt_probe"]
OUTCOLS = ["cluster_ids", "state", "stimulus", "bin_time", "fr_hz", "region", "probe"]


def log(m): print(m, flush=True)


def one_probe(fp):
    d = pd.read_parquet(fp, columns=USECOLS)
    d["state"] = d.state.astype(str)
    d = d[d.state.isin(STATES) & (d.bin_time >= BIN_LO) & (d.bin_time < BIN_HI)]
    if d.empty:
        return None
    d = d.rename(columns={"region_base": "region", "subject_expt_probe": "probe"})
    for c in ("stimulus", "region", "probe"):
        d[c] = d[c].astype(str)
    return d[OUTCOLS]


def main():
    files = sorted(glob.glob(str(PSTH_DIR / "*_perCL_avg.parquet")))
    if not files:
        log(f"FATAL: no *_perCL_avg.parquet under {PSTH_DIR}"); return 1
    log(f"flattening {len(files)} post-fix per-CL avg parquets")
    log(f"  states {STATES} | bin_time [{BIN_LO}, {BIN_HI})")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Map/reduce: one_probe() is independent per file, so the reads and filtering
    # parallelise; only the concat and the single write stay in the parent. Arithmetic
    # is unchanged -- the parts are re-sorted by filename below so the concatenation
    # order matches the serial run exactly.
    from concurrent.futures import ProcessPoolExecutor, as_completed
    WORKERS = int(os.environ.get("DISCO_FLAT_WORKERS", 16))
    parts_by_name, failed, skipped, t0 = {}, [], [], time.time()
    log(f"  {WORKERS} workers")
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(one_probe, fp): Path(fp).name for fp in files}
        for i, fut in enumerate(as_completed(futs), 1):
            name = futs[fut]
            try:
                d = fut.result()
                if d is None:
                    skipped.append(name)
                else:
                    parts_by_name[name] = d
            except Exception as e:
                failed.append((name, repr(e))); log(f"  !! {name}: {e!r}")
            if i % 25 == 0 or i == len(files):
                log(f"  [{i:>3}/{len(files)}] "
                    f"{sum(len(p) for p in parts_by_name.values()):>12,} rows "
                    f"({time.time()-t0:.0f}s)")
    # deterministic order, independent of completion order
    parts = [parts_by_name[n] for n in sorted(parts_by_name)]
    if not parts:
        log("FATAL: nothing collected"); return 1
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(OUT_PQ, index=False, compression="zstd")
    log(f"\nwrote {OUT_PQ}  ({len(df):,} rows, {OUT_PQ.stat().st_size/1e6:.1f} MB)")
    log(f"  neurons {df.groupby(['probe','cluster_ids']).ngroups:,} | "
        f"stimuli {sorted(df.stimulus.unique())} | states {sorted(df.state.unique())} | "
        f"regions {df.region.nunique()}")
    log(f"  bin_time {df.bin_time.min():.4f} .. {df.bin_time.max():.4f} "
        f"({df.bin_time.nunique()} bins)")
    MANIFEST.write_text(json.dumps(
        {"n_files": len(files), "n_failed": len(failed), "failed": failed,
         "n_skipped": len(skipped), "rows": int(len(df)),
         "states": STATES, "bin_range": [BIN_LO, BIN_HI],
         "source": str(PSTH_DIR)}, indent=2))
    if failed:
        log(f"\n{len(failed)} probe(s) FAILED -- see manifest"); return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
