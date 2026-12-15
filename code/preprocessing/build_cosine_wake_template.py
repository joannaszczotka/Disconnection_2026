"""Cross-state cosine retention: each trial's population vector against the WAKE template,
so sleep states are expressed in the waking ensemble's coordinates.

Output: <psths>/cosine_wake_template_crossstate/
"""
# %% Cross-state wake template re-expression
#
# Brought into the repo from main_scripts/cross_cos.py (2026-03), which produced the
# published psths/cosine_wake_template_crossstate/. It had no in-repo producer, so
# fig4_cosine, figS19a, s9_table_cosine_fdr and build_cos_for_r all read a file that
# could not be regenerated from a clone. Updated here for the corrected per-trial
# parquets and extended to the arousal states.
#
# For each (probe, region, stimulus):
#   1. Template from WAKE trial-averaged data (cortex cache, fr_bs, peak in 0–100ms)
#   2. For each state {W, N, R}: load single-trial KR, baseline-subtract, compute cosine vs Wake template
#   3. Average cosine curves across trials
#
# Output → psths/cosine_wake_template_crossstate/

import os, re, glob, gc
import numpy as np
import pandas as pd
from pathlib import Path
import json

# ──────────── PATHS ────────────
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
import config as _cfg            # artifact_bins()
from config import PSTH_DIR, PSTH_SIBLINGS, PSTH_CACHE        # DISCO_ARTIFACT switches these
# The cortex region cache is ARTIFACT-AWARE: config.PSTH_CACHE resolves to
# data/processed/psth_cache under DISCO_ARTIFACT=raw (identical to the old hardcoded
# path, so published output is unchanged) and to .../artifact_masked/psth_cache under
# masked. It was hardcoded to the raw path, so a masked run silently built its
# templates from unmasked fr_hz. build_psth_cache.py writes it -- it MUST complete
# before this script starts. Override with DISCO_CORTEX_CACHE.
# NOTE: this read PSTH_DIR/_cache_cortex, a mount mirror NOTHING in code/ writes. Under
# masked that directory is empty, so this script skipped all 218 probes and wrote 0
# curves while exiting 0 -- a silent no-op the chain recorded as success. The sibling
# cosine scripts moved to the repo cache on 2026-09-18; this one was missed.
# TIER (env DISCO_COSINE_TIER): cortex or subcort. Same analysis, different region set --
# see the note in build_cosine.py for why this is a branch and not a fourth near-copy.
TIER = os.environ.get("DISCO_COSINE_TIER", "cortex")
if TIER not in ("cortex", "subcort"):
    raise SystemExit(f"DISCO_COSINE_TIER={TIER!r}; expected 'cortex' or 'subcort'")
CORTEX_CACHE = Path(os.environ.get("DISCO_CORTEX_CACHE", PSTH_CACHE / TIER))
KR_GLOB = str(PSTH_DIR / "*_perCL_trials.parquet")

_TSUF = "" if TIER == "cortex" else "_subcort"
# OUT_DIR overridable like build_cosine's -- without it there is no way to dry-run this
# script into a scratch dir, so a parity check silently reads the real output instead.
_DEF_OUT = "cosine_wake_template_crossstate" if TIER == "cortex" else "cosine_wake_template_subcort"
OUT_DIR = Path(os.environ.get("OUT_DIR", str(PSTH_DIR / _DEF_OUT)))
OUT_DIR.mkdir(exist_ok=True)

CURVES_CSV    = OUT_DIR / "cosine_curves.csv"
TIME_CSV      = OUT_DIR / "time_grid.csv"
PROGRESS_FILE = OUT_DIR / "progress.txt"

# ──────────── CONFIG ────────────
BASE_WIN  = (-0.200, 0.0)    # match avg file baseline (fr_bs)
EARLY_WIN = (0.0, 0.100)
RESP_WIN  = (0.0, 0.500)
PLOT_WIN  = (-0.050, 0.400)

LOAD_T_MIN = -0.200
LOAD_T_MAX =  0.600

MIN_UNITS  = 5
MIN_TRIALS = 3
MAX_NAN_FRAC = 0.20

CORTEX_BASES = [
    "VISp", "VISpm", "VISa", "VISam", "VISl",
    "SSp", "SSs", "MOp", "MOs", "AUD", "ACA", "RSP",
]
EXCLUDE_REGIONS = {"VISl"}
EXCLUDE_STIMS   = {"movie", "usv"}

STATES = ["W", "N", "R"]

# Arousal trials are kept as native states and measured against the WAKE template, same
# as N and R. That is the interesting question here: does a stimulus that produced an
# arousal re-express the wake population pattern more than one that did not?
# (build_cosine, the within-state script, instead scores them against their BASE-state
# template — a different question, deliberately.)
AROUSAL_STATES = ["Arousal from N", "Arousal from R"]
MEASURE_STATES = STATES + AROUSAL_STATES

YVAR_AVG = "fr_bs"    # baseline-subtracted in cache
YVAR_KR  = "fr_hz"    # SMOOTHED Hz per trial (spike_count holds the raw counts)

DT = 0.005
T_REF = np.arange(PLOT_WIN[0], PLOT_WIN[1] + 1e-6, DT)

KR_USECOLS = ["trial_time", "cluster_ids", "bin_time", "state",
              "stimulus", "fr_hz", "region_base", "subject_expt_probe", "histology"]

# Subcortical grouping comes from `histology` via build_psth_cache's authoritative rules,
# NOT region_base (which collapses CA1/CA2/CA3/DG to CA and leaves LSc/LSr unpooled).
if TIER == "subcort":
    from build_psth_cache import (assign_region_group as _assign_rg, TIERS as _TIERS,
                                  FAMILY_OF as _FAMILY_OF)
else:
    # cortex rows carry an empty family -- the column exists in both tiers so the
    # schema does not depend on DISCO_COSINE_TIER.
    _FAMILY_OF = {}


def tier_region(df):
    if TIER == "cortex":
        return df["region_base"].astype(str).str.strip()
    return _assign_rg(df["histology"], _TIERS["subcort"])


def tier_regions_in_cache():
    if TIER == "cortex":
        return [r for r in CORTEX_BASES if r not in EXCLUDE_REGIONS]
    return sorted(p.stem.replace("group_", "") for p in CORTEX_CACHE.glob("group_*.parquet"))

# ──────────── HELPERS ────────────
def safe_cosine(template, vectors):
    tn = np.linalg.norm(template)
    if tn < 1e-12:
        return np.full(vectors.shape[1], np.nan, dtype=np.float64)
    vn = np.linalg.norm(vectors, axis=0)
    cos = (template @ vectors) / (tn * vn + 1e-12)
    return np.clip(cos, -1.0, 1.0)


def load_completed():
    if PROGRESS_FILE.exists():
        lines = PROGRESS_FILE.read_text().strip().split("\n")
        return set(l for l in lines if l)
    return set()


def mark_completed(filename):
    with open(PROGRESS_FILE, "a") as f:
        f.write(filename + "\n")


def load_cortex_cache_for_sep(sep):
    """Load all cortex cache parquets, filter to one probe."""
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


def build_wake_template(avg_df, region, stimulus):
    """
    Build template from WAKE trial-averaged cache for one (region, stimulus).
    Template = pop vector at peak population norm in 0–100ms.
    """
    mask = (
        (avg_df["_region_group"] == region) &
        (avg_df["state"] == "W") &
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
    if early_mask.sum() < 2 or resp_mask.sum() < 5:
        return None

    t2i = {float(t): i for i, t in enumerate(times)}
    units = sorted(df_grp["cluster_ids"].unique())
    if len(units) < MIN_UNITS:
        return None
    unit2i = {u: i for i, u in enumerate(units)}

    U = np.full((len(units), len(times)), np.nan, dtype=np.float64)
    for row in df_grp.itertuples(index=False):
        ui = unit2i.get(row.cluster_ids)
        ti = t2i.get(float(row.bin_time))
        if ui is not None and ti is not None:
            U[ui, ti] = float(getattr(row, YVAR_AVG))

    # Require fully-defined in response window
    resp_idx = np.where(resp_mask)[0]
    good = ~np.any(np.isnan(U[:, resp_idx]), axis=1)
    if good.sum() < MIN_UNITS:
        return None
    good_units = [units[i] for i in range(len(units)) if good[i]]
    U = U[good]

    # Peak in early window
    early_idx = np.where(early_mask)[0]
    mags = np.linalg.norm(U[:, early_idx], axis=0)
    i_peak = early_idx[int(np.argmax(mags))]
    t_peak = float(times[i_peak])

    template = U[:, i_peak].copy()
    if np.linalg.norm(template) < 1e-10:
        return None

    return dict(template=template, t_peak=t_peak, units=good_units, times=times)


def compute_cosine_vs_wake(trial_df, bin_times, tmpl_info):
    """
    Cosine of single-trial pop vectors against WAKE template.
    trial_df can be from any state.
    """
    template = tmpl_info["template"]
    t_peak = float(tmpl_info["t_peak"])
    tmpl_units = tmpl_info["units"]

    trials = trial_df["trial_time"].unique()
    if len(trials) < MIN_TRIALS:
        return None

    t = np.sort(bin_times).astype(float)
    t2i = {round(float(tv), 6): i for i, tv in enumerate(t)}
    n_t = len(t)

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

    tensor = np.full((n_units, n_trials, n_t), np.nan, dtype=np.float32)
    for row in trial_df.itertuples(index=False):
        ui = unit2i.get(row.cluster_ids)
        ti = trial2i.get(row.trial_time)
        bi = t2i.get(round(float(row.bin_time), 6))
        if ui is not None and ti is not None and bi is not None:
            tensor[ui, ti, bi] = float(row.fr_hz)

    # Drop units with too many NaNs
    nan_frac = np.isnan(tensor).mean(axis=(1, 2))
    good_mask = nan_frac < MAX_NAN_FRAC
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

    cos_curves = []
    for tr in range(n_trials):
        pop_resp = tensor[:, tr, idx_resp]
        cos = safe_cosine(template_final, pop_resp)
        t_rel = t_resp - t_peak  # align to Wake peak
        cos_curves.append((t_rel, cos))

    if len(cos_curves) < MIN_TRIALS:
        return None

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
        t_peak_wake=t_peak,
    )


def result_to_row(res, sep, region, stimulus, measure_state):
    parts = sep.rsplit("_", 2)
    subject = parts[0] if len(parts) >= 3 else sep
    experiment = parts[1] if len(parts) >= 3 else "unknown"
    probe = parts[2] if len(parts) >= 3 else "unknown"
    row = {
        "subject": subject,
        "experiment": experiment,
        "probe": probe,
        "subject_expt_probe": sep,
        "region": region,
        "family": _FAMILY_OF.get(region, ""),
        "stimulus": stimulus,
        "template_state": "W",
        "measure_state": measure_state,
        "n_units": res["n_units"],
        "n_trials": res["n_trials"],
        "t_peak_wake": res["t_peak_wake"],
    }
    for i, val in enumerate(res["cos_mean"]):
        row[f"cos_{i}"] = val
    for i, val in enumerate(res["cos_sem"]):
        row[f"sem_{i}"] = val
    return row


# ──────────── MAIN ────────────
if __name__ == "__main__":
    print("=" * 70)
    print("CROSS-STATE WAKE TEMPLATE RE-EXPRESSION — new pipeline")
    print(f"  Template: Wake from {CORTEX_CACHE}")
    print(f"  Trials: {KR_GLOB}")
    print(f"  Output: {OUT_DIR}")
    print("=" * 70)

    pd.DataFrame({"time_bin_idx": range(len(T_REF)), "time_s": T_REF}).to_csv(TIME_CSV, index=False)

    all_files = sorted(glob.glob(KR_GLOB))
    print(f"Found {len(all_files)} per-trial files")

    completed = load_completed()
    remaining = [f for f in all_files if Path(f).name not in completed]
    # Worker sharding. This script APPENDS to one CSV (mode="a"), which is not
    # concurrency-safe, so shards must not share an OUT_DIR: run each worker with its own
    # OUT_DIR and concatenate afterwards. Cortex took 333 min serial; subcortex has 52
    # region groups against cortex's 11, so serial there is many hours.
    _sh = os.environ.get("DISCO_COS_SHARD")
    if _sh:
        _i, _n = (int(x) for x in _sh.split("/"))
        remaining = remaining[_i::_n]
        print(f"worker {_i}/{_n}: {len(remaining)} of this worker's files -> {OUT_DIR}")
    print(f"Already completed: {len(completed)}")
    print(f"Remaining: {len(remaining)}")

    n_t = len(T_REF)
    meta_cols = ["subject", "experiment", "probe", "subject_expt_probe",
                 "region", "family", "stimulus", "template_state", "measure_state",
                 "n_units", "n_trials", "t_peak_wake"]
    cos_cols = [f"cos_{i}" for i in range(n_t)]
    sem_cols = [f"sem_{i}" for i in range(n_t)]
    all_cols = meta_cols + cos_cols + sem_cols

    # The loop APPENDS to CURVES_CSV and skips inputs listed in progress.txt. With new
    # inputs those names no longer match, so every probe is reprocessed and the rows
    # would be appended to the previous run's file. Refuse unless resuming deliberately.
    RESUME = os.environ.get("DISCO_RESUME", "") == "1"
    if CURVES_CSV.exists() and not RESUME:
        raise SystemExit(
            f"{CURVES_CSV} already exists. This script appends, so continuing would mix "
            f"runs. Move {OUT_DIR} aside, or set DISCO_RESUME=1 to genuinely resume.")
    if not CURVES_CSV.exists():
        pd.DataFrame(columns=all_cols).to_csv(CURVES_CSV, index=False)

    total_curves = 0

    for fi, fpath in enumerate(remaining):
        fname = Path(fpath).name
        sep = fname.replace("_perCL_trials.parquet", "")

        print(f"\n[{fi+1}/{len(remaining)}] {fname}")

        try:
            # Load Wake trial-averaged data from cortex cache
            avg_df = load_cortex_cache_for_sep(sep)
            if avg_df is None or avg_df.empty:
                print(f"  No cortex cache for {sep}, skip")
                mark_completed(fname)
                continue

            avg_df["state"]    = avg_df["state"].astype(str).str.strip()
            avg_df["stimulus"] = avg_df["stimulus"].astype(str).str.strip().str.lower()
            avg_df = avg_df[avg_df["state"].isin(STATES)]   # template needs W only
            avg_df = avg_df[~avg_df["stimulus"].isin(EXCLUDE_STIMS)]

            # Only need Wake for template building
            avg_wake = avg_df[avg_df["state"] == "W"]
            if avg_wake.empty:
                print("  No Wake data in cache, skip")
                mark_completed(fname)
                continue

            print(f"  Cache: {avg_wake['cluster_ids'].nunique()} Wake units, "
                  f"regions: {sorted(avg_wake['_region_group'].unique())}")

            # Load single-trial KR data (all states)
            df = pd.read_parquet(fpath, columns=KR_USECOLS)
            df = df[(df["bin_time"] >= LOAD_T_MIN) & (df["bin_time"] <= LOAD_T_MAX)]
            df["stimulus"] = df["stimulus"].astype(str).str.strip().str.lower()
            df = df[~df["stimulus"].isin(EXCLUDE_STIMS)]
            df["state"] = df["state"].astype(str).str.strip()
            df = df[df["state"].isin(MEASURE_STATES)]
            df["_rg"] = tier_region(df)
            df = df[df["_rg"].isin(set(tier_regions_in_cache()))]

            if df.empty:
                print(f"  No {TIER} trial data, skip")
                mark_completed(fname)
                continue

            bin_times = np.sort(df["bin_time"].unique())
            regions = sorted(set(df["_rg"].unique()) & set(avg_df["_region_group"].unique()))
            stimuli = sorted(set(df["stimulus"].unique()) & set(avg_df["stimulus"].unique()))

            rows = []
            for region in regions:
                for stimulus in stimuli:
                    # Build WAKE template once per (region, stimulus)
                    tmpl_info = build_wake_template(avg_df, region, stimulus)
                    if tmpl_info is None:
                        continue

                    # Measure cosine in each state
                    for measure_state in MEASURE_STATES:
                        mask = ((df["_rg"] == region) &
                                (df["stimulus"] == stimulus) &
                                (df["state"] == measure_state))
                        trial_df = df[mask]
                        if trial_df.empty:
                            continue

                        res = compute_cosine_vs_wake(trial_df, bin_times, tmpl_info)
                        if res is not None:
                            rows.append(result_to_row(res, sep, region, stimulus, measure_state))

            if rows:
                df_out = pd.DataFrame(rows, columns=all_cols)
                df_out.to_csv(CURVES_CSV, mode="a", header=False, index=False)
                total_curves += len(rows)
                regions_done = sorted(set(r["region"] for r in rows))
                states_done = sorted(set(r["measure_state"] for r in rows))
                print(f"  → {len(rows)} curves | Regions: {regions_done} | States: {states_done}")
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