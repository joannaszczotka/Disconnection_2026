"""Within-state cosine retention: each trial's cortical population vector against its own
state's peak template, averaged across trials.

Output: <psths>/cosine_hybrid/
"""
# %% HYBRID cosine retention — updated for new pipeline
# PATCHED (revision): arousal-inclusive SUPERSET — keeps NATIVE 'Arousal from N/R' states;
# arousal trials scored vs their BASE-state template (Arousal from N -> N template).
# Downstream config.select_trials does the per-variant transform.
#
# APPROACH:
#   1. Template = pop vector at peak of trial-averaged response (0–100ms)
#      from cortex parquet cache (per region, stim, state, probe)
#   2. Single-trial data from *_perCL_trials.parquet
#   3. Cosine(template, single_trial_pop_vector) per trial per time bin
#   4. Average cosine curves across trials
#
# Output → disco-per-cl/psths/cosine_hybrid/

import os, re, glob, gc
import numpy as np
import pandas as pd
from pathlib import Path

# ──────────── PATHS ────────────
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
import config as _cfg            # artifact_bins()
from config import PSTH_DIR, PSTH_SIBLINGS, PSTH_CACHE        # DISCO_ARTIFACT switches these
# Region cache on the lab mount, mirrored from data/processed/psth_cache/cortex by
# build_psth_cache. If it is stale relative to the repo copy the templates will be too.
# The REPO cache is the source of truth (build_psth_cache.py writes it); psths/_cache_cortex
# is only a mirror, and on 2026-09-18 it was 16 days stale -- 143 probes / 24 animals vs the
# repo's 169 / 31 -- so every revision animal would have been skipped "no cortex cache".
# Override with DISCO_CORTEX_CACHE to force the mirror.
# The cortex region cache is ARTIFACT-AWARE: config.PSTH_CACHE resolves to
# data/processed/psth_cache under DISCO_ARTIFACT=raw (identical to the old hardcoded
# path, so published output is unchanged) and to .../artifact_masked/psth_cache under
# masked. It was hardcoded to the raw path, so a masked run silently built its
# templates from unmasked fr_hz. build_psth_cache.py writes it -- it MUST complete
# before this script starts. Override with DISCO_CORTEX_CACHE.
#
# TIER (env DISCO_COSINE_TIER) selects cortex or subcortex. Same analysis, different region
# set -- so one script with a branch, not a near-duplicate file. That is not a style
# preference: build_cosine_wake_template.py WAS a near-copy, got left behind when the other
# two migrated off the stale _cache_cortex mirror on 2026-09-18, and silently produced 0
# curves while exiting 0. The artifact fix then had to be applied to three copies. A fourth
# copy would be a fourth place to forget.
TIER = os.environ.get("DISCO_COSINE_TIER", "cortex")
if TIER not in ("cortex", "subcort"):
    raise SystemExit(f"DISCO_COSINE_TIER={TIER!r}; expected 'cortex' or 'subcort'")
CORTEX_CACHE = Path(os.environ.get("DISCO_CORTEX_CACHE", PSTH_CACHE / TIER))
KR_GLOB = str(PSTH_DIR / "*_perCL_trials.parquet")

_TSUF = "" if TIER == "cortex" else "_subcort"
OUT_DIR = Path(os.environ.get("OUT_DIR", str(PSTH_DIR / f"cosine_hybrid{_TSUF}")))
OUT_DIR.mkdir(exist_ok=True)

# Sharded like the other producers: the original appended to one shared CSV, which is not
# concurrency-safe, so it could only run single-threaded over 218 probes.
# DISCO_COS_SHARD="i/N" gives worker sharding; DISCO_COS_ASSEMBLE=1 concatenates.
SHARD_DIR = OUT_DIR / "shards"; SHARD_DIR.mkdir(parents=True, exist_ok=True)
_SH = os.environ.get("DISCO_COS_SHARD")
SHARD_I, SHARD_N = (int(x) for x in _SH.split("/")) if _SH else (0, 1)

CURVES_CSV    = OUT_DIR / "cosine_curves.csv"
TIME_CSV      = OUT_DIR / "time_grid.csv"
PROGRESS_FILE = OUT_DIR / "progress.txt"

# ──────────── CONFIG ────────────
BASE_WIN  = (-0.200, 0.0)    # must match avg file baseline (fr_bs)
EARLY_WIN = (0.0, 0.100)
RESP_WIN  = (0.0, 0.500)
PLOT_WIN  = (-0.050, 0.400)

LOAD_T_MIN = -0.200
LOAD_T_MAX =  0.600

MIN_UNITS  = 5
MIN_TRIALS = 3

CORTEX_BASES = [
    "VISp", "VISpm", "VISa", "VISam", "VISl",
    "SSp", "SSs", "MOp", "MOs", "AUD", "ACA", "RSP",
]
EXCLUDE_REGIONS = {"VISl"}
EXCLUDE_STIMS   = {"movie", "usv"}

# "D" added 2026-09-18 for parity with build_cosine_per_trial.py. It is in the cache and is
# not marginal (159 D trials vs 358 N / 146 W / 39 R on Bruce d2 imec1). Safe for the
# published consumers: fig4_cosine.py hardcodes STATES = ["W","N","R"] and
# 9_cosinesimilarity_lmm.R does factor(levels=c("W","N","R")), so extra states are dropped,
# not pooled. Adding a state only ADDS rows.
STATES = ["W", "N", "R", "D"]
AROUSAL_STATES = ["Arousal from N", "Arousal from R"]

# Column names — new pipeline
YVAR_AVG = "fr_bs"     # baseline-subtracted in trial-averaged cache
YVAR_KR  = "fr_hz"     # SMOOTHED Hz in the per-trial files (spike_count holds raw counts)

DT = 0.005
T_REF = np.arange(PLOT_WIN[0], PLOT_WIN[1] + 1e-6, DT)

# KR file columns to load
KR_USECOLS = ["trial_time", "cluster_ids", "bin_time", "state",
              "stimulus", "fr_hz", "region_base", "subject_expt_probe", "histology"]

# Subcortical grouping is NOT region_base. build_psth_cache.py re-derives it from the full
# `histology` label -- region_base leaves LSc/LSr unpooled and collapses CA1/CA2/CA3/DG to
# CA, so joining the cache on region_base would silently match 11 of 52 groups and raise
# nothing. build_psth_cache owns the authoritative rules; import them rather than keeping a
# second copy that can drift (its own docstring warns against exactly this shortcut).
if TIER == "subcort":
    from build_psth_cache import (assign_region_group as _assign_rg, TIERS as _TIERS,
                                  FAMILY_OF as _FAMILY_OF)
else:
    # cortex rows carry an empty family -- the column exists in both tiers so the
    # schema does not depend on DISCO_COSINE_TIER.
    _FAMILY_OF = {}


def tier_region(df):
    """Per-trial region label for the active tier, as a Series aligned to df."""
    if TIER == "cortex":
        return df["region_base"].astype(str).str.strip()
    return _assign_rg(df["histology"], _TIERS["subcort"])


def tier_regions_in_cache():
    """Region groups this tier's cache actually holds."""
    if TIER == "cortex":
        return [r for r in CORTEX_BASES if r not in EXCLUDE_REGIONS]
    return sorted(p.stem.replace("group_", "") for p in CORTEX_CACHE.glob("group_*.parquet"))

# ──────────── HELPERS ────────────
def safe_cosine(template, vectors):
    tn = np.linalg.norm(template)
    vn = np.linalg.norm(vectors, axis=0)
    cos = (template @ vectors) / (tn * vn + 1e-12)
    return np.clip(cos, -1.0, 1.0)


def _sep_of(fname):
    return fname.replace("_perCL_trials.parquet", "")


def load_completed():
    """Resume by shard existence -- concurrency-safe, unlike the old progress.txt."""
    return {f.stem for f in SHARD_DIR.glob("*.parquet")} | \
           {f.stem for f in (OUT_DIR / "_empty").glob("*.marker")}


def mark_completed(filename):
    d = OUT_DIR / "_empty"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{_sep_of(filename)}.marker").touch()


def load_cortex_cache_for_sep(sep):
    """
    Load all cortex cache parquets, filter to one subject_expt_probe.
    Returns DataFrame with columns: cluster_ids, bin_time, state, stimulus,
    fr_bs, _region_group, subject_expt_probe.
    """
    parts = []
    for region in tier_regions_in_cache():
        pq = CORTEX_CACHE / f"group_{region}.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        df = df[df["subject_expt_probe"] == sep]
        if df.empty:
            continue
        parts.append(df)

    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


def build_template(avg_df, region, state, stimulus):
    """
    Build template from trial-averaged cache for one (region, state, stimulus).

    Returns dict(template, t_peak, units, times) or None.
    Template = pop vector at time of peak population norm in early window.
    """
    mask = (
        (avg_df["_region_group"] == region) &
        (avg_df["state"] == state) &
        (avg_df["stimulus"] == stimulus)
    )
    df_grp = avg_df[mask]
    if df_grp.empty:
        return None

    times = np.sort(df_grp["bin_time"].unique()).astype(float)
    if len(times) < 8:
        return None

    early_mask = (times >= EARLY_WIN[0]) & (times <= EARLY_WIN[1])
    resp_mask  = (times >= RESP_WIN[0])  & (times <= RESP_WIN[1])
    # Exclude the stimulus-offset bins: their fr_hz is an estimate from the surviving
    # kernel taps, not a measurement, so neither the template peak nor the unit-quality
    # filter should be decided on them. Safe to simply drop here -- the cosine is a
    # per-bin dot product with no run-length logic, so removing bins cannot invent
    # continuity the way it would in detect_responders or build_off_strata.
    resp_mask &= ~_cfg.artifact_bins(stimulus, times)
    if early_mask.sum() == 0 or resp_mask.sum() == 0:
        return None

    t2i = {float(t): i for i, t in enumerate(times)}
    units = sorted(df_grp["cluster_ids"].unique())
    if len(units) < MIN_UNITS:
        return None
    unit2i = {u: i for i, u in enumerate(units)}

    # Build (n_units, n_times) matrix
    U = np.full((len(units), len(times)), np.nan, dtype=np.float64)
    for row in df_grp.itertuples(index=False):
        ui = unit2i.get(row.cluster_ids)
        ti = t2i.get(float(row.bin_time))
        if ui is not None and ti is not None:
            U[ui, ti] = float(getattr(row, YVAR_AVG))

    # Drop units with NaN in response window
    good = ~np.any(np.isnan(U[:, resp_mask]), axis=1)
    if good.sum() < MIN_UNITS:
        return None
    good_units = [units[i] for i in range(len(units)) if good[i]]
    U = U[good]

    # Peak pop norm in early window
    early_idx = np.where(early_mask)[0]
    mags = np.linalg.norm(U[:, early_idx], axis=0)
    i_peak = early_idx[int(np.argmax(mags))]
    t_peak = float(times[i_peak])

    template = U[:, i_peak].copy()
    if np.linalg.norm(template) < 1e-10:
        return None

    return dict(template=template, t_peak=t_peak, units=good_units, times=times)


def compute_hybrid_cosine(trial_df, bin_times, tmpl_info):
    """
    Per-trial cosine against trial-averaged template.
    Returns dict(cos_mean, cos_sem, n_trials, n_units, mean_t_peak) or None.
    """
    template = tmpl_info["template"]
    t_peak = tmpl_info["t_peak"]
    tmpl_units = tmpl_info["units"]

    trials = trial_df["trial_time"].unique()
    if len(trials) < MIN_TRIALS:
        return None

    t = np.sort(bin_times)
    t2i = {round(float(tv), 6): i for i, tv in enumerate(t)}
    n_t = len(t)

    # Shared units between template and trial data
    trial_units = set(trial_df["cluster_ids"].unique())
    shared_units = [u for u in tmpl_units if u in trial_units]
    if len(shared_units) < MIN_UNITS:
        return None

    tmpl_unit2i = {u: i for i, u in enumerate(tmpl_units)}
    shared_tmpl_idx = [tmpl_unit2i[u] for u in shared_units]
    template_shared = template[shared_tmpl_idx]
    if np.linalg.norm(template_shared) < 1e-10:
        return None

    n_units = len(shared_units)
    unit2i = {u: i for i, u in enumerate(shared_units)}
    trial_list = sorted(trials)
    n_trials = len(trial_list)
    trial2i = {tr: i for i, tr in enumerate(trial_list)}

    # Build tensor (n_units, n_trials, n_timebins)
    tensor = np.full((n_units, n_trials, n_t), np.nan, dtype=np.float32)
    for row in trial_df.itertuples(index=False):
        ui = unit2i.get(row.cluster_ids)
        ti = trial2i.get(row.trial_time)
        bi = t2i.get(round(float(row.bin_time), 6))
        if ui is not None and ti is not None and bi is not None:
            tensor[ui, ti, bi] = float(row.fr_hz)

    # Drop units with >20% NaN
    nan_frac = np.isnan(tensor).mean(axis=(1, 2))
    good_mask = nan_frac < 0.20
    if good_mask.sum() < MIN_UNITS:
        return None

    surviving_idx = np.where(good_mask)[0]
    tensor = tensor[good_mask]
    template_final = template_shared[surviving_idx]
    n_units = tensor.shape[0]
    tensor = np.nan_to_num(tensor, nan=0.0)

    if np.linalg.norm(template_final) < 1e-10:
        return None

    # Baseline subtract per unit per trial
    idx_base = (t >= BASE_WIN[0]) & (t < BASE_WIN[1])
    if idx_base.sum() == 0:
        return None
    baseline = tensor[:, :, idx_base].mean(axis=2, keepdims=True)
    tensor = tensor - baseline

    # Response window
    idx_resp = np.where((t >= RESP_WIN[0]) & (t <= RESP_WIN[1]))[0]
    if len(idx_resp) < 5:
        return None
    t_resp = t[idx_resp]

    # Cosine per trial
    cos_curves = []
    for tr in range(n_trials):
        pop_resp = tensor[:, tr, idx_resp]
        cos = safe_cosine(template_final, pop_resp)
        t_rel = t_resp - t_peak
        cos_curves.append((t_rel, cos))

    if len(cos_curves) < MIN_TRIALS:
        return None

    # Interpolate onto fixed grid
    COS = np.full((len(cos_curves), len(T_REF)), np.nan, dtype=np.float64)
    for i, (t_rel, cos) in enumerate(cos_curves):
        COS[i] = np.interp(T_REF, t_rel, cos, left=np.nan, right=np.nan)

    cos_mean = np.nanmean(COS, axis=0)
    n_valid = np.sum(np.isfinite(COS), axis=0).clip(min=1)
    cos_sem = np.nanstd(COS, axis=0, ddof=1) / np.sqrt(n_valid)

    return dict(
        cos_mean=cos_mean,
        cos_sem=cos_sem,
        n_trials=len(cos_curves),
        n_units=n_units,
        mean_t_peak=t_peak,
    )


def result_to_row(res, sep, region, stimulus, state):
    subject, experiment, probe = sep.rsplit("_", 2)
    row = {
        "subject": subject,
        "experiment": experiment,
        "probe": probe,
        "subject_expt_probe": sep,
        "region": region,
        "family": _FAMILY_OF.get(region, ""),
        "stimulus": stimulus,
        "state": state,
        "n_units": res["n_units"],
        "n_trials": res["n_trials"],
        "mean_t_peak": res["mean_t_peak"],
    }
    for i, val in enumerate(res["cos_mean"]):
        row[f"cos_{i}"] = val
    for i, val in enumerate(res["cos_sem"]):
        row[f"sem_{i}"] = val
    return row


# ──────────── MAIN ────────────
if __name__ == "__main__":
    print("=" * 70)
    print("HYBRID COSINE RETENTION — new pipeline")
    print(f"  Template source: {CORTEX_CACHE}")
    print(f"  Trial source: {KR_GLOB}")
    print(f"  Output: {OUT_DIR}")
    print("=" * 70)

    # Save time grid
    pd.DataFrame({"time_bin_idx": range(len(T_REF)), "time_s": T_REF}).to_csv(
        TIME_CSV, index=False
    )

    # Find KR files
    all_files = sorted(glob.glob(KR_GLOB))
    _only = os.environ.get("DISCO_COS_ONLY")
    if _only: all_files = [f for f in all_files if _only in Path(f).name]
    _mx=int(os.environ.get("MAX_PROBES","0"))
    if _mx: all_files=all_files[:_mx]
    all_files = all_files[SHARD_I::SHARD_N]
    print(f"Found {len(all_files)} KR files")

    completed = load_completed()
    remaining = [f for f in all_files if Path(f).name not in completed]
    print(f"Already completed: {len(completed)}")
    print(f"Remaining: {len(remaining)}")

    # Column defs
    n_t = len(T_REF)
    meta_cols = ["subject", "experiment", "probe", "subject_expt_probe",
                 "region", "family", "stimulus", "state", "n_units", "n_trials", "mean_t_peak"]
    cos_cols = [f"cos_{i}" for i in range(n_t)]
    sem_cols = [f"sem_{i}" for i in range(n_t)]
    all_cols = meta_cols + cos_cols + sem_cols

    # This loop APPENDS to CURVES_CSV (mode="a") and skips inputs listed in
    # progress.txt. After the per-trial rename those entries no longer match, so every
    # probe is reprocessed and the rows would be appended to the PREVIOUS run's file.
    # Workers write shards; the canonical CSV only appears at assembly, so the old
    # "would mix runs" hazard is gone -- a shard is rewritten wholesale or not at all.
    if os.environ.get("DISCO_COS_ASSEMBLE"):
        files = sorted(SHARD_DIR.glob("*.parquet"))
        if not files:
            raise SystemExit("no shards to assemble")
        df_all = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
        df_all.reindex(columns=all_cols).to_csv(CURVES_CSV, index=False)
        print(f"  {len(files)} shards -> {len(df_all):,} curves, "
              f"{df_all.subject_expt_probe.nunique()} probes, "
              f"{df_all.state.nunique()} states -> {CURVES_CSV}")
        raise SystemExit(0)

    total_curves = 0

    for fi, fpath in enumerate(remaining):
        fname = Path(fpath).name
        sep = fname.replace("_perCL_trials.parquet", "")

        print(f"\n[{fi+1}/{len(remaining)}] {fname}")

        try:
            # Load trial-averaged data from cortex cache for this probe
            avg_df = load_cortex_cache_for_sep(sep)
            if avg_df is None or avg_df.empty:
                print(f"  No cortex cache data for {sep}, skip")
                mark_completed(fname)
                continue

            avg_df["state"]    = avg_df["state"].astype(str).str.strip()
            avg_df["stimulus"] = avg_df["stimulus"].astype(str).str.strip().str.lower()
            avg_df = avg_df[avg_df["state"].isin(STATES)]
            avg_df = avg_df[~avg_df["stimulus"].isin(EXCLUDE_STIMS)]

            print(f"  Cache: {avg_df['cluster_ids'].nunique()} units, "
                  f"regions: {sorted(avg_df['_region_group'].unique())}")

            # Load single-trial KR data
            df = pd.read_parquet(fpath, columns=KR_USECOLS)
            df = df[(df["bin_time"] >= LOAD_T_MIN) & (df["bin_time"] <= LOAD_T_MAX)]
            df["stimulus"] = df["stimulus"].astype(str).str.strip().str.lower()
            df = df[~df["stimulus"].isin(EXCLUDE_STIMS)]
            df["state"] = df["state"].astype(str).str.strip()
            df = df[df["state"].isin(STATES + AROUSAL_STATES)]   # keep native arousal single-trials
            df["_rg"] = tier_region(df)
            df = df[df["_rg"].isin(set(tier_regions_in_cache()))]

            if df.empty:
                print(f"  No {TIER} trial data, skip")
                mark_completed(fname)
                continue

            bin_times = np.sort(df["bin_time"].unique())
            regions = sorted(set(df["_rg"].unique()) & set(avg_df["_region_group"].unique()))
            stimuli = sorted(set(df["stimulus"].unique()) & set(avg_df["stimulus"].unique()))

            results_all = {}
            for region in regions:
                for stimulus in stimuli:
                    for state in STATES + AROUSAL_STATES:
                        tmpl_state = state.split("Arousal from ")[-1]   # 'Arousal from N' -> 'N' template
                        tmpl_info = build_template(avg_df, region, tmpl_state, stimulus)
                        if tmpl_info is None:
                            continue

                        mask = ((df["_rg"] == region) &
                                (df["stimulus"] == stimulus) &
                                (df["state"] == state))
                        trial_df = df[mask]
                        if trial_df.empty:
                            continue

                        result = compute_hybrid_cosine(trial_df, bin_times, tmpl_info)
                        if result is not None:
                            results_all[(region, stimulus, state)] = result

            if results_all:
                rows = [result_to_row(res, sep, reg, stim, st)
                        for (reg, stim, st), res in results_all.items()]
                df_out = pd.DataFrame(rows, columns=all_cols)
                df_out.to_parquet(SHARD_DIR / f"{_sep_of(fname)}.parquet",
                                  compression="zstd", index=False)
                total_curves += len(rows)
                regions_done = set(r["region"] for r in rows)
                print(f"  → {len(rows)} curves | Regions: {sorted(regions_done)}")
            else:
                print("  → No results")

            mark_completed(fname)
            del avg_df, df
            gc.collect()

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback; traceback.print_exc()
            continue

    print(f"\nDONE. Total curves: {total_curves}")
    print(f"Output: {CURVES_CSV}")