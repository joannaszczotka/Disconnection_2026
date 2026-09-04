# %% ════════════════════════ OFF DETECTION — aligned window ═══════════════════
"""
OFF-period detection and per-trial stratification.  HARVESTED INTO THE REPO.

Provenance: main_scripts/off_stratified.py (JS working copy). It had no in-repo producer,
so figS18b, figS19 and 11_OFF_class_BH_slope_lmm.R all read off_truncation_aligned/
without any way to regenerate it from a clone. Logic is unchanged; the only edit is the
input format (see below).

CHANGED vs the original: reads *_perCL_trials.parquet instead of *_perCL_kr.csv. The KR
CSVs were replaced by typed zstd parquet in the 2026-09 reprocess and moved to
psths/psths_beforestimtimescorr/, so the original glob matches nothing.

Detection: OFF = a run of >=MIN_OFF_BINS bins below the OFF_Q quantile of the pooled
active-fraction trace, gaps of <=OFF_GAP_BINS bridged. POST_STIM_OFF_WIN is narrowed to
(0.05, 0.20) so only OFFs whose onset falls inside the response classification window are
counted.

Outputs: <psths>/off_truncation_aligned/{per_trial,time_courses,time_grid}.csv
Consumed by: figS18b_cos_by_OFF_onset.py, figS19_OFFonset_popclass.py,
             11_OFF_class_BH_slope_lmm.R  (staged into data/r_stats/off_lmm/inputs/)

NOTE: depends on stimulus times, so it MUST be re-run after the stim-time correction.
Run: OMP_NUM_THREADS=8 nice -n 10 python code/preprocessing/build_off_strata.py
"""
import os, gc, glob, time
from pathlib import Path
import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────
PSTH_DIR = Path("/Volumes/npx_nfs/shared_s3/disco-per-cl/psths")
KR_GLOB  = str(PSTH_DIR / "*_perCL_trials.parquet")   # was *_perCL_kr.csv
OUT_DIR  = PSTH_DIR / "off_truncation_aligned"
OUT_DIR.mkdir(exist_ok=True)
OUT_TRIAL = OUT_DIR / "per_trial.csv"
OUT_TC    = OUT_DIR / "time_courses.csv"
OUT_TGRID = OUT_DIR / "time_grid.csv"
PROGRESS  = OUT_DIR / "progress.txt"

# ── Config ────────────────────────────────────────────────────────────────
BIN_SIZE = 0.005

ACTIVE_FR_THRESH_HZ = 0.5
SMOOTH_BINS  = 5         # boxcar on AF time series (different layer from KR)
OFF_Q        = 0.20
MIN_OFF_BINS = 8         # 40 ms
OFF_GAP_BINS = 2

POST_STIM_OFF_WIN = (0.05, 0.20)
EARLY_WIN = (0.05, 0.15)
LATE_WIN  = (0.20, 0.40)
BASE_WIN  = (-0.50, 0.0)

STATES = ["W", "N", "R"]
CORTEX_BASES = ["VISp", "VISpm", "VISa", "VISam", "SSp", "SSs",
                "MOp", "MOs", "AUD", "ACA", "RSP"]
EXCLUDE_REGIONS = {"VISl"}
EXCLUDE_STIMS   = {"movie", "usv"}

MIN_UNITS_POOL_OFF = 10
MIN_UNITS_PER_REG  = 5
MIN_TRIALS_PER_GRP = 5
MAX_NAN_FRAC       = 0.20

KR_USECOLS = ["trial_time", "cluster_ids", "bin_time", "state",
              "stimulus", "fr_hz", "region_base", "subject_expt_probe"]

allowed_regions = set(CORTEX_BASES) - EXCLUDE_REGIONS


# ── Helpers ───────────────────────────────────────────────────────────────
def smooth_1d(x, win):
    if win <= 1: return x.copy()
    return pd.Series(x).rolling(win, center=True, min_periods=1).mean().to_numpy()

def fill_short_zero_gaps(b, max_gap):
    x = b.copy().astype(np.uint8); i, n = 0, len(x)
    while i < n:
        while i < n and x[i] == 1: i += 1
        j = i
        while j < n and x[j] == 0: j += 1
        if 0 < (j - i) <= max_gap: x[i:j] = 1
        i = j
    return x

def detect_offs(trial_mat, time_axis):
    af = (trial_mat > ACTIVE_FR_THRESH_HZ).mean(axis=0)
    af_sm = smooth_1d(af, SMOOTH_BINS)
    m = (time_axis >= BASE_WIN[0]) & (time_axis < BASE_WIN[1])
    thr = (np.quantile(af_sm[m], OFF_Q) if m.sum() >= 2*SMOOTH_BINS
           else np.quantile(af_sm, OFF_Q))
    off = fill_short_zero_gaps((af_sm <= thr).astype(np.uint8), OFF_GAP_BINS)
    offs, i, n = [], 0, len(off)
    while i < n:
        if off[i] == 0: i += 1; continue
        j = i
        while j < n and off[j] == 1: j += 1
        if (j - i) >= MIN_OFF_BINS: offs.append((i, j))
        i = j
    return offs


# ── Setup ─────────────────────────────────────────────────────────────────
def _completed():
    return set(PROGRESS.read_text().split("\n")) if PROGRESS.exists() else set()
def _mark(fname):
    with open(PROGRESS, "a") as f: f.write(fname + "\n")

all_files = sorted(glob.glob(KR_GLOB))
done = _completed()
remaining = [f for f in all_files if Path(f).name not in done]
print(f"Files: {len(all_files)} total | {len(done)} done | {len(remaining)} to do")
print(f"POST_STIM_OFF_WIN: {POST_STIM_OFF_WIN}  (aligned to response window)")
print(f"Output dir: {OUT_DIR}")

TGRID = (pd.read_csv(OUT_TGRID)["time_s"].to_numpy()
         if OUT_TGRID.exists() else None)
if TGRID is not None:
    print(f"TGRID: {len(TGRID)} bins, {TGRID[0]*1000:.1f} → {TGRID[-1]*1000:.1f} ms")


# ── Main loop ─────────────────────────────────────────────────────────────
n_done = 0; t0 = time.time()
for fi, fpath in enumerate(remaining):
    fname = Path(fpath).name
    sep   = fname.replace("_perCL_kr.csv", "")
    print(f"\n[{fi+1}/{len(remaining)}] {sep}  ({time.strftime('%H:%M:%S')})")
    try:
        df = pd.read_parquet(fpath, columns=KR_USECOLS)      # was read_csv
        df["state"]       = df["state"].astype(str).str.strip()
        df["stimulus"]    = df["stimulus"].astype(str).str.strip().str.lower()
        df["region_base"] = df["region_base"].astype(str).str.strip()
        df["bin_time"]    = df["bin_time"].astype(float)
        df = df[df["state"].isin(STATES)
              & ~df["stimulus"].isin(EXCLUDE_STIMS)
              & df["region_base"].isin(allowed_regions)]
        if df.empty:
            print("  empty after filter, skip"); _mark(fname); continue

        if TGRID is None:
            TGRID = np.sort(df["bin_time"].unique())
            pd.DataFrame({"bin_idx": np.arange(len(TGRID)), "time_s": TGRID}
                         ).to_csv(OUT_TGRID, index=False)
            print(f"  TGRID set: {len(TGRID)} bins, "
                  f"{TGRID[0]*1000:.1f} → {TGRID[-1]*1000:.1f} ms")

        df = df[df["bin_time"].isin(set(TGRID))]
        if df.empty:
            print("  no bins match TGRID, skip"); _mark(fname); continue

        subject, experiment, probe_name = sep.rsplit("_", 2)
        per_trial_rows, tc_rows = [], []
        skip_units, skip_trials, skip_nan = 0, 0, 0

        for (stim, state), grp in df.groupby(["stimulus", "state"], observed=True):
            trials = np.sort(grp["trial_time"].unique())
            units  = np.sort(grp["cluster_ids"].unique())
            unit_region = (grp.drop_duplicates("cluster_ids")
                              .set_index("cluster_ids")["region_base"]
                              .reindex(units))

            if len(trials) < 2 * MIN_TRIALS_PER_GRP: skip_trials += 1; continue
            if len(units)  < MIN_UNITS_POOL_OFF:    skip_units  += 1; continue

            pivot = (grp.pivot_table(index=["trial_time","cluster_ids"],
                                      columns="bin_time", values="fr_hz",
                                      aggfunc="first")
                        .reindex(pd.MultiIndex.from_product(
                            [trials, units], names=["trial_time","cluster_ids"]))
                        .reindex(columns=TGRID))
            X = pivot.to_numpy().reshape(len(trials), len(units), len(TGRID)
                                          ).astype(np.float32)

            nan_frac = np.isnan(X).mean(axis=(0, 2))
            keep = nan_frac < MAX_NAN_FRAC
            X = X[:, keep, :]
            unit_region_kept = unit_region.iloc[np.where(keep)[0]]
            X = np.nan_to_num(X, nan=0.0)

            if X.shape[1] < MIN_UNITS_POOL_OFF:
                skip_nan += 1; continue

            # POOLED-cortex OFF detection — onset must fall in (50, 200) ms
            bin_lo = np.searchsorted(TGRID, POST_STIM_OFF_WIN[0])
            bin_hi = np.searchsorted(TGRID, POST_STIM_OFF_WIN[1])
            has_off  = np.zeros(X.shape[0], dtype=bool)
            onset_ms = np.full(X.shape[0], np.nan)
            n_offs   = np.zeros(X.shape[0], dtype=int)
            for ti in range(X.shape[0]):
                offs = detect_offs(X[ti], TGRID)
                trunc = [(s, e) for s, e in offs if bin_lo <= s < bin_hi]
                n_offs[ti] = len(offs)
                if trunc:
                    has_off[ti]  = True
                    onset_ms[ti] = TGRID[trunc[0][0]] * 1000

            # Per-region response (X is already KR-smoothed, no extra smoothing)
            base_idx = (TGRID >= BASE_WIN[0]) & (TGRID < BASE_WIN[1])
            e_idx = (TGRID >= EARLY_WIN[0]) & (TGRID < EARLY_WIN[1])
            l_idx = (TGRID >= LATE_WIN[0])  & (TGRID < LATE_WIN[1])

            for region in unit_region_kept.dropna().unique():
                u_mask = (unit_region_kept == region).to_numpy()
                if u_mask.sum() < MIN_UNITS_PER_REG: continue

                pop_fr    = X[:, u_mask, :].mean(axis=1)
                pop_fr_bs = pop_fr - np.nanmean(pop_fr[:, base_idx],
                                                 axis=1, keepdims=True)
                early_fr  = np.nanmean(pop_fr_bs[:, e_idx], axis=1)
                late_fr   = np.nanmean(pop_fr_bs[:, l_idx], axis=1)

                for ti in range(X.shape[0]):
                    per_trial_rows.append(dict(
                        subject=subject, experiment=experiment, probe=probe_name,
                        subject_expt_probe=sep,
                        region=region, stimulus=stim, state=state,
                        trial_idx=int(ti), trial_time=float(trials[ti]),
                        n_units_region=int(u_mask.sum()),
                        n_units_pool=int(X.shape[1]),
                        n_offs_total=int(n_offs[ti]),
                        has_truncating_off=bool(has_off[ti]),
                        first_off_onset_ms=(float(onset_ms[ti])
                                            if not np.isnan(onset_ms[ti]) else np.nan),
                        early_fr=float(early_fr[ti]),
                        late_fr=float(late_fr[ti]),
                    ))

                for grp_name, mask in [("has_off", has_off), ("no_off", ~has_off)]:
                    if mask.sum() < MIN_TRIALS_PER_GRP: continue
                    mn = np.nanmean(pop_fr_bs[mask], axis=0)
                    row = dict(subject=subject, experiment=experiment,
                               probe=probe_name, subject_expt_probe=sep,
                               region=region, stimulus=stim, state=state,
                               group=grp_name, n_trials=int(mask.sum()),
                               n_units_region=int(u_mask.sum()),
                               n_units_pool=int(X.shape[1]))
                    for k, v in enumerate(mn): row[f"t_{k}"] = float(v)
                    tc_rows.append(row)

            del X, pop_fr, pop_fr_bs, pivot

        if per_trial_rows:
            pd.DataFrame(per_trial_rows).to_csv(
                OUT_TRIAL, mode='a', index=False, header=not OUT_TRIAL.exists())
        if tc_rows:
            pd.DataFrame(tc_rows).to_csv(
                OUT_TC, mode='a', index=False, header=not OUT_TC.exists())

        n_done += 1
        elapsed = time.time() - t0
        eta = elapsed / max(n_done, 1) * (len(remaining) - n_done)
        diag = ""
        if skip_units:  diag += f" skip-units={skip_units}"
        if skip_trials: diag += f" skip-trials={skip_trials}"
        if skip_nan:    diag += f" skip-nan={skip_nan}"
        print(f"  ✓ {len(per_trial_rows)} trial rows, {len(tc_rows)} time courses"
              f"{(' ('+diag.strip()+')') if diag else ''} "
              f"| elapsed {elapsed/60:.1f}m, ETA {eta/60:.1f}m")
        _mark(fname); del df; gc.collect()

    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback; traceback.print_exc()
        gc.collect(); continue

print(f"\nDONE — {n_done} probes processed")
print(f"  {OUT_TRIAL}\n  {OUT_TC}\n  {OUT_TGRID}")