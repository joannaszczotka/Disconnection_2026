"""Per-trial population-class assignment for cortical neurons — persister, newcomer,
early-only, ongoer — at two thresholds over a 200 ms window, NREM UP-state aware.

Writes three grains from one pass: aggregate, per-trial and per-neuron.
"""
# %% Population classes v14 — per-trial output
#
# Same logic as v13 but saves per-trial values for OFF trial-split analysis.
# PATCHED (revision): arousal-inclusive SUPERSET — keeps NATIVE 'Arousal from N/R' states
# (no remap here). common_units intersection stays over BASE states; arousal states join
# the classification loop. Downstream config.select_trials does the per-variant transform.
# Outputs to a NEW folder, does NOT touch v13 results.
#
#   - Only bs1sd + p95 thresholds
#   - Only 200ms window  (matches v13_200ms)
#   - No shuffle
#   - Multiprocessing: 10 probes in parallel
#   - NREM upstate-aware, cortex only
#   - Per-trial denominator, conditional fractions
#   - Saves THREE grains, all from the same single pass:
#       aggregate.csv        region x stim x state          -> fig4 violins (via build_popclass_for_R)
#       per_trial.csv        + trial                        -> figS20, 11_OFF_class_BH_slope_lmm.R
#       per_neuron.parquet   + neuron_uid                   -> fig4 stats (via 8_unit_classes_glmm.R)
#     The per-neuron grain is the file build_popclass_for_R.py reads.
#     Per-neuron shards are written by each worker (never pickled back to the
#     parent) and concatenated at the end.

import re, glob, os, gc, sys, time
import numpy as np
import pandas as pd
from multiprocessing import Pool

# ── Early/late boundary — the knob Reviewer 3 pt 9 asks about ─────────────
# "The 100 ms boundary used to classify neurons as newcomers is arbitrary and
# unjustified by any independent criterion." It is a choice, so make it a parameter and
# show the conclusion does not depend on it, rather than defending the number.
#
# NB moving it moves BOTH windows: early is [0, E), late is [E, RESP_END). At E=50 the
# late window is 150 ms wide, at E=150 only 50 ms, so the newcomer FRACTION necessarily
# changes with E. What has to be stable is the comparison (NREM vs wake/REM, OFF vs
# no-OFF), not the raw number.
EARLY_END_MS = float(os.environ.get("DISCO_EARLY_END_MS", "100"))

# Default output dir keeps its historical name at 100 ms so existing figure scripts and
# r_stats inputs resolve unchanged; any other boundary gets its own directory so a sweep
# can never overwrite the reference run.
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
import config as _cfg            # artifact_bins()
from config import PSTH_DIR, PSTH_SIBLINGS                    # DISCO_ARTIFACT switches this

_DEFAULT_OUT = (str(PSTH_DIR) + "/"
                "population_classes_v14_200ms_per_trial/" if EARLY_END_MS == 100 else
                str(PSTH_DIR) + "/"
                f"population_classes_v14_200ms_per_trial_early{int(EARLY_END_MS)}ms/")
OUT_DIR = os.environ.get("OUT_DIR", _DEFAULT_OUT)
os.makedirs(OUT_DIR, exist_ok=True)

DATA_DIR = str(PSTH_DIR) + "/"

OUT_AGG_PATH    = os.path.join(OUT_DIR, "aggregate.csv")
OUT_PT_PATH     = os.path.join(OUT_DIR, "per_trial.csv")
PARTIAL_AGG     = os.path.join(OUT_DIR, "aggregate_partial.csv")
PARTIAL_PT      = os.path.join(OUT_DIR, "per_trial_partial.csv")

# per-neuron grain: one parquet shard per probe (crash-safe), then combined
OUT_NU_DIR      = os.path.join(OUT_DIR, "per_neuron_shards")
OUT_NU_PATH     = os.path.join(OUT_DIR, "per_neuron.parquet")
os.makedirs(OUT_NU_DIR, exist_ok=True)

# Column order matches the archived population_classes_v13_200ms_final_per_neuron_neurons.csv
# so build_popclass_for_R.py needs no schema change.
NU_COLS = ["probe", "region", "stimulus", "state", "trial_idx", "neuron_uid",
           "threshold", "is_persister", "is_newcomer", "is_early_only", "is_ongoer"]

# ── Config (same as v13_200ms) ────────────────────────────────────────────
BASE_WIN   = (-1.0, 0.0)
EARLY_END  = EARLY_END_MS / 1000.0
RESP_END   = 0.200

ONGOER_BASE_WIN   = (-1.0, -0.2)
ONGOER_RUN_WIN    = (-0.2,  0.1)
ONGOER_EARLY_END  = 0.0
ONGOER_LATE_START = 0.0

LOAD_T_MIN = -1.100
LOAD_T_MAX =  0.500

BRIDGE_MS  = 4
SD_FLOOR   = 0.1

MIN_UNITS  = 5
MIN_TRIALS = 5
MIN_ACTIVE = 3

N_WORKERS  = int(os.environ.get("N_WORKERS", "10"))

CORTEX_BASES = {"VISp","VISpm","VISa","VISam","VISl",
                "SSp","SSs","MOp","MOs","AUD","ACA","RSP"}
EXCLUDE_REGIONS = {"VISl"}
EXCLUDE_STIMS = {"movie", "usv"}
STATES = ["W", "N", "R"]
AROUSAL_STATES = ["Arousal from N", "Arousal from R"]

USECOLS = ["trial_time", "cluster_ids", "bin_time",
           "state", "stimulus", "fr_hz", "region_base",
           "subject_expt_probe"]


# ── Thresholds ────────────────────────────────────────────────────────────
def _upstate_bins(bv_1d):
    med = np.median(bv_1d)
    up = bv_1d[bv_1d > med]
    return up if len(up) >= 5 else bv_1d

def thr_sd_naive(bv):
    return bv.mean(axis=1) + 1.0 * np.maximum(bv.std(axis=1, ddof=1), SD_FLOOR)

def thr_sd_up(bv):
    thr = np.zeros(bv.shape[0])
    for ui in range(bv.shape[0]):
        up = _upstate_bins(bv[ui])
        thr[ui] = up.mean() + 1.0 * max(up.std(ddof=1), SD_FLOOR)
    return thr

def thr_p95_naive(bv):
    return np.percentile(bv, 95, axis=1)

def thr_p95_up(bv):
    thr = np.zeros(bv.shape[0])
    for ui in range(bv.shape[0]):
        thr[ui] = np.percentile(_upstate_bins(bv[ui]), 95)
    return thr

THR_SPECS = {
    "bs1sd": (thr_sd_naive, thr_sd_up),
    "p95":   (thr_p95_naive, thr_p95_up),
}
THR_NAMES = list(THR_SPECS.keys())


# ── Classification ────────────────────────────────────────────────────────
def bridge_array(mask, bridge_bins):
    a = mask.astype(np.uint8).copy()
    i = 0; n = len(a)
    while i < n:
        while i < n and a[i] == 1: i += 1
        j = i
        while j < n and a[j] == 0: j += 1
        if 0 < (j - i) <= bridge_bins: a[i:j] = 1
        i = j
    return a.astype(bool)

def classify(above, early_end, late_start, bridge_bins):
    if not np.any(above[:early_end]) and np.any(above[late_start:]):
        return 1  # newcomer
    if not np.any(above[:early_end]):
        return 0  # none
    a = bridge_array(above, bridge_bins)
    i = 0; n = len(a)
    while i < n:
        if not a[i]: i += 1; continue
        j = i
        while j < n and a[j]: j += 1
        if i < early_end and j > late_start: return 3  # persister
        i = j
    return 2  # early_only

def is_ongoer(above_run, early_end_idx, late_start_idx, bridge_bins):
    a = bridge_array(above_run, bridge_bins)
    i = 0; n = len(a)
    while i < n:
        if not a[i]: i += 1; continue
        j = i
        while j < n and a[j]: j += 1
        if i < early_end_idx and j > late_start_idx: return True
        i = j
    return False

def extract_region_base(region):
    if not isinstance(region, str): return None
    region = region.split(",")[0].strip().split("-")[0].strip()
    region = re.sub(r'_(infra|supra)$', '', region)
    region = re.sub(r'\d+[/\da-z]*$', '', region)
    if region in CORTEX_BASES: return region
    for base in sorted(CORTEX_BASES, key=len, reverse=True):
        if region.startswith(base): return base
    return None


def process_probe(csv_path):
    """Process one probe. Returns (probe, agg_rows, per_trial_rows, n_per_neuron).

    Per-neuron rows are written straight to a parquet shard here rather than
    returned, so 2.3M rows never cross the multiprocessing boundary.
    """
    probe = os.path.basename(csv_path).replace("_perCL_trials.parquet", "")
    agg_rows = []
    pt_rows  = []
    nu_rows  = []

    try:
        df = pd.read_parquet(csv_path, columns=USECOLS)
    except Exception as e:
        print(f"  SKIP {probe}: {e}")
        return probe, agg_rows, pt_rows, 0

    df = df[(df["bin_time"] >= LOAD_T_MIN) & (df["bin_time"] <= LOAD_T_MAX)]
    df["stimulus"] = df["stimulus"].astype(str).str.strip().str.lower()
    df = df[~df["stimulus"].isin(EXCLUDE_STIMS)]
    df["state"] = df["state"].astype(str).str.strip()
    df = df[df["state"].isin(STATES + AROUSAL_STATES)]   # keep native arousal states

    if 'region_base' not in df.columns or df['region_base'].isna().all():
        if 'histology' in df.columns:
            df['region_base'] = df['histology'].apply(extract_region_base)
        else:
            return probe, agg_rows, pt_rows, 0
    df["region_base"] = df["region_base"].astype(str).str.strip()
    df = df[df["region_base"].isin(CORTEX_BASES - EXCLUDE_REGIONS)]
    if df.empty:
        return probe, agg_rows, pt_rows, 0

    bt = np.sort(df["bin_time"].unique())
    t2i = {round(float(tv), 6): i for i, tv in enumerate(bt)}
    dt = float(np.median(np.diff(bt)))
    idx_base     = np.where((bt >= BASE_WIN[0]) & (bt < BASE_WIN[1]))[0]
    idx_resp     = np.where((bt >= 0.0) & (bt <= RESP_END))[0]
    idx_ong_base = np.where((bt >= ONGOER_BASE_WIN[0]) & (bt < ONGOER_BASE_WIN[1]))[0]
    idx_ong_run  = np.where((bt >= ONGOER_RUN_WIN[0]) & (bt <= ONGOER_RUN_WIN[1]))[0]
    bridge_bins  = int(round(BRIDGE_MS / (1000 * dt)))

    if len(idx_base) < 10 or len(idx_resp) < 5 or len(idx_ong_base) < 5 or len(idx_ong_run) < 5:
        return probe, agg_rows, pt_rows, 0

    resp_times = bt[idx_resp]
    ee = np.searchsorted(resp_times, EARLY_END, side='left')
    ls = ee

    ong_run_times = bt[idx_ong_run]
    ong_ee = np.searchsorted(ong_run_times, ONGOER_EARLY_END, side='left')
    ong_ls = np.searchsorted(ong_run_times, ONGOER_LATE_START, side='left')

    for region in df["region_base"].unique():
        for stimulus in df["stimulus"].unique():
            units_per_state = {}
            for state in STATES:
                mask = ((df["region_base"] == region) & (df["stimulus"] == stimulus) & (df["state"] == state))
                gdf = df[mask]
                if gdf.empty: continue
                units_per_state[state] = set(gdf["cluster_ids"].unique())

            if len(units_per_state) < 2: continue
            common_units = sorted(set.intersection(*units_per_state.values()))
            if len(common_units) < MIN_UNITS: continue
            unit2i = {u: i for i, u in enumerate(common_units)}
            n_all = len(common_units)

            for state in STATES + AROUSAL_STATES:   # arousal states use base common_units
                if state in STATES and state not in units_per_state: continue
                mask = ((df["region_base"] == region) & (df["stimulus"] == stimulus) & (df["state"] == state))
                gdf = df[mask]
                if gdf.empty: continue
                gdf = gdf[gdf["cluster_ids"].isin(common_units)]
                trials = sorted(gdf["trial_time"].unique())
                if len(trials) < MIN_TRIALS: continue

                trial2i = {tr: i for i, tr in enumerate(trials)}
                tensor = np.full((n_all, len(trials), len(bt)), np.nan, dtype=np.float32)
                for row in gdf.itertuples(index=False):
                    ui = unit2i.get(row.cluster_ids)
                    ti = trial2i.get(row.trial_time)
                    bi = t2i.get(round(float(row.bin_time), 6))
                    if ui is not None and ti is not None and bi is not None:
                        tensor[ui, ti, bi] = float(row.fr_hz)
                _art_resp = _cfg.artifact_bins(stimulus, bt[idx_resp])
                nan_frac = np.isnan(tensor).mean(axis=(1, 2))
                if (nan_frac < 0.20).sum() < MIN_UNITS: continue
                tensor = np.nan_to_num(tensor, nan=0.0)

                use_upstate = state in ("N", "Arousal from N")

                accum = {tn: dict(pers=[], new=[], early=[], ong=[],
                                  pers_ong=[], new_ong=[], n_act=[], frac=[])
                         for tn in THR_NAMES}

                for tr in range(len(trials)):
                    trace = tensor[:, tr, :]
                    bv = trace[:, idx_base]

                    for thr_name, (naive_fn, upstate_fn) in THR_SPECS.items():
                        thr = upstate_fn(bv) if use_upstate else naive_fn(bv)

                        above_ong = trace[:, idx_ong_run] > thr[:, None]
                        above = trace[:, idx_resp] > thr[:, None]
                        # Stimulus-offset mask: fr_hz there is an estimate, so a unit is
                        # not counted active on the strength of those bins. idx_resp ends
                        # at 200 ms so only the 197.5 ms bin is affected, at the very edge
                        # of the window -- classify()'s run-length sees a boundary gap,
                        # not a hole mid-run. idx_ong_run (-200..100 ms) and idx_base
                        # (-1000..0 ms) are entirely before the mask and untouched.
                        if _art_resp.any():
                            above[:, _art_resp] = False
                        active = np.any(above, axis=1)
                        n_active = active.sum()
                        if n_active < MIN_ACTIVE: continue

                        n_p=0; n_n=0; n_e=0; n_o=0; n_po=0; n_no=0
                        for ui in np.where(active)[0]:
                            cat = classify(above[ui], ee, ls, bridge_bins)
                            ong = is_ongoer(above_ong[ui], ong_ee, ong_ls, bridge_bins)
                            # per-neuron grain: same cat/ong, kept instead of discarded.
                            # trial_idx matches the per-trial row emitted below.
                            nu_rows.append((
                                region, stimulus, state, int(tr),
                                int(common_units[ui]), thr_name,
                                int(cat == 3), int(cat == 1),
                                int(cat == 2), int(ong),
                            ))
                            if cat == 3: n_p += 1; n_po += int(ong)
                            elif cat == 1: n_n += 1; n_no += int(ong)
                            elif cat == 2: n_e += 1
                            if ong: n_o += 1

                        a = accum[thr_name]
                        a["pers"].append(n_p/n_active); a["new"].append(n_n/n_active)
                        a["early"].append(n_e/n_active); a["ong"].append(n_o/n_active)
                        a["pers_ong"].append(n_po/n_active); a["new_ong"].append(n_no/n_active)
                        a["n_act"].append(n_active); a["frac"].append(n_active/n_all)

                        # ── per-trial row ──
                        pt_rows.append(dict(
                            probe=probe, subject_expt_probe=probe,
                            region=region, stimulus=stimulus, state=state,
                            threshold=thr_name,
                            trial_idx=int(tr), trial_time=float(trials[tr]),
                            n_all=int(n_all), n_active=int(n_active),
                            frac_active=float(n_active/n_all),
                            persister=float(n_p/n_active),
                            newcomer=float(n_n/n_active),
                            early_only=float(n_e/n_active),
                            ongoer=float(n_o/n_active),
                            persister_also_ong=float(n_po/n_active),
                            newcomer_also_ong=float(n_no/n_active),
                        ))

                for thr_name in THR_NAMES:
                    a = accum[thr_name]
                    if not a["pers"]: continue
                    for metric_name, arr_key in [
                        ("persister","pers"), ("newcomer","new"),
                        ("early_only","early"), ("ongoer","ong"),
                        ("persister_also_ong","pers_ong"),
                        ("newcomer_also_ong","new_ong"),
                        ("n_active","n_act"), ("frac_active","frac"),
                    ]:
                        arr = np.array(a[arr_key])
                        agg_rows.append(dict(
                            probe=probe, region=region, stimulus=stimulus, state=state,
                            metric=f"{metric_name}_{thr_name}",
                            n_all=n_all, n_trials=len(arr),
                            value_mean=float(arr.mean()),
                            value_sem=float(arr.std(ddof=1)/np.sqrt(len(arr))) if len(arr)>1 else np.nan,
                        ))

    # ── write per-neuron shard (in the worker; never pickled to parent) ──
    n_nu = len(nu_rows)
    if n_nu:
        nu = pd.DataFrame(nu_rows, columns=[
            "region", "stimulus", "state", "trial_idx", "cluster_id",
            "threshold", "is_persister", "is_newcomer", "is_early_only",
            "is_ongoer"])
        nu.insert(0, "probe", probe)
        nu["neuron_uid"] = probe + "_" + nu["cluster_id"].astype(str)
        nu = nu.drop(columns=["cluster_id"])[NU_COLS]
        for c in ("probe", "region", "stimulus", "state", "threshold"):
            nu[c] = nu[c].astype("category")
        for c in ("is_persister", "is_newcomer", "is_early_only", "is_ongoer"):
            nu[c] = nu[c].astype("int8")
        nu["trial_idx"] = nu["trial_idx"].astype("int32")
        tmp = os.path.join(OUT_NU_DIR, f".{probe}.parquet.tmp")
        nu.to_parquet(tmp, index=False, compression="zstd")
        os.replace(tmp, os.path.join(OUT_NU_DIR, f"{probe}.parquet"))
        del nu
    del nu_rows
    gc.collect()

    return probe, agg_rows, pt_rows, n_nu


# ── Main ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    csv_files = sorted(glob.glob(f"{DATA_DIR}*_perCL_trials.parquet"))
    _mx=int(os.environ.get("MAX_PROBES","0"))
    if _mx: csv_files=csv_files[:_mx]
    print(f"Found {len(csv_files)} KR files")
    print(f"Window: {int(RESP_END*1000)}ms, Early: {int(EARLY_END*1000)}ms "
          f"(DISCO_EARLY_END_MS={EARLY_END_MS:g})")
    print(f"Out: {OUT_DIR}")
    print(f"Thresholds: {THR_NAMES}")
    print(f"Workers: {N_WORKERS}")
    print(f"Output dir: {OUT_DIR}")

    # Resume — agg
    done_probes_agg = set()
    existing_agg = []
    if os.path.exists(PARTIAL_AGG):
        d = pd.read_csv(PARTIAL_AGG)
        done_probes_agg = set(d["probe"].unique())
        existing_agg = d.to_dict("records")
        print(f"Resuming agg: {len(done_probes_agg)} probes, {len(existing_agg)} rows")

    # Resume — per-trial
    done_probes_pt = set()
    existing_pt = []
    if os.path.exists(PARTIAL_PT):
        d = pd.read_csv(PARTIAL_PT)
        done_probes_pt = set(d["probe"].unique())
        existing_pt = d.to_dict("records")
        print(f"Resuming per-trial: {len(done_probes_pt)} probes, {len(existing_pt)} rows")

    # per-neuron: a probe counts as done only if its shard exists, otherwise a
    # resume would silently produce agg+per_trial with no per-neuron rows.
    done_probes_nu = {
        os.path.basename(p)[:-len(".parquet")]
        for p in glob.glob(os.path.join(OUT_NU_DIR, "*.parquet"))
    }
    print(f"Existing per-neuron shards: {len(done_probes_nu)}")

    done_probes = done_probes_agg & done_probes_pt & done_probes_nu
    todo = [f for f in csv_files
            if os.path.basename(f).replace("_perCL_trials.parquet","") not in done_probes]
    print(f"To process: {len(todo)} probes")

    t0 = time.time()
    all_agg = list(existing_agg)
    all_pt  = list(existing_pt)
    n_done  = len(done_probes)

    for batch_start in range(0, len(todo), N_WORKERS):
        batch = todo[batch_start:batch_start + N_WORKERS]

        with Pool(min(N_WORKERS, len(batch))) as pool:
            batch_results = pool.map(process_probe, batch)

        for probe, agg, pt, n_nu in batch_results:
            if agg: all_agg.extend(agg)
            if pt:  all_pt.extend(pt)
            print(f"  {probe}: {len(agg)} agg rows, {len(pt)} per-trial rows, "
                  f"{n_nu} per-neuron rows")
            n_done += 1

        pd.DataFrame(all_agg).to_csv(PARTIAL_AGG, index=False)
        pd.DataFrame(all_pt).to_csv(PARTIAL_PT, index=False)
        elapsed = time.time() - t0
        rate = n_done / elapsed * 60 if elapsed > 0 else 0
        remaining = (len(csv_files) - n_done) / rate if rate > 0 else 0
        print(f"  ✓ batch done: {n_done}/{len(csv_files)} probes, "
              f"{len(all_agg)} agg, {len(all_pt)} pt rows, "
              f"{elapsed/60:.1f}min elapsed, ~{remaining:.0f}min remaining")

    total_time = (time.time() - t0) / 60
    print(f"\nDone: {len(all_agg)} agg rows, {len(all_pt)} per-trial rows, "
          f"{n_done} probes, {total_time:.1f} min")

    pd.DataFrame(all_agg).to_csv(OUT_AGG_PATH, index=False)
    pd.DataFrame(all_pt).to_csv(OUT_PT_PATH, index=False)
    print(f"Saved aggregate  → {OUT_AGG_PATH}")
    print(f"Saved per-trial → {OUT_PT_PATH}")

    # ── combine per-neuron shards ──
    shards = sorted(glob.glob(os.path.join(OUT_NU_DIR, "*.parquet")))
    if shards:
        nu_all = pd.concat((pd.read_parquet(p) for p in shards),
                           ignore_index=True)
        for c in ("probe", "region", "stimulus", "state", "threshold"):
            nu_all[c] = nu_all[c].astype("category")
        nu_all.to_parquet(OUT_NU_PATH, index=False, compression="zstd")
        size_mb = os.path.getsize(OUT_NU_PATH) / 1e6
        print(f"Saved per-neuron → {OUT_NU_PATH}")
        print(f"  {len(nu_all):,} rows from {len(shards)} shards, "
              f"{size_mb:.1f} MB")

        # invariant: per_trial fractions must equal the mean of the per-neuron
        # flags, and n_active must equal the per-neuron count. Both hold
        # regardless of stimulus times, so they validate post-fix data too.
        pt_df = pd.DataFrame(all_pt)
        if len(pt_df):
            keys = ["probe", "region", "stimulus", "state", "trial_idx",
                    "threshold"]
            roll = (nu_all.groupby(keys, observed=True)
                    .agg(n_active_chk=("neuron_uid", "nunique"),
                         persister_chk=("is_persister", "mean"),
                         newcomer_chk=("is_newcomer", "mean"),
                         early_only_chk=("is_early_only", "mean"),
                         ongoer_chk=("is_ongoer", "mean")).reset_index())
            chk = pt_df.merge(roll, on=keys, how="inner")
            print(f"\n── invariant check ({len(chk):,} of {len(pt_df):,} "
                  f"per-trial rows matched) ──")
            bad = 0
            for col in ["persister", "newcomer", "early_only", "ongoer"]:
                d = (chk[col] - chk[f"{col}_chk"]).abs().max()
                ok = d < 1e-9
                bad += (not ok)
                print(f"  {col:12s} max|diff| {d:.2e}  "
                      f"{'OK' if ok else 'MISMATCH'}")
            d = (chk["n_active"] - chk["n_active_chk"]).abs().max()
            ok_n = d == 0
            bad += (not ok_n)
            print(f"  {'n_active':12s} max|diff| {d}         "
                  f"{'OK' if ok_n else 'MISMATCH'}")
            if bad:
                print("\n!! per-neuron output is INCONSISTENT with per_trial "
                      "— do not use downstream")
                sys.exit(1)
            print("  all invariants hold")
        del nu_all
    else:
        print("!! no per-neuron shards written")
        sys.exit(1)

    for p in [PARTIAL_AGG, PARTIAL_PT]:
        if os.path.exists(p):
            os.remove(p)
    print("Removed partial checkpoints")