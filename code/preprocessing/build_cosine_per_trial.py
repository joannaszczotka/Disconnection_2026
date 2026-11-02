# %% ══════════════════ PER-TRIAL HYBRID COSINE ══════════════════════════════
"""
Per-trial cosine retention, one row per trial.  HARVESTED INTO THE REPO.

Provenance: main_scripts/cpt_hybrid.py (JS working copy). It had no in-repo producer, so
figS19b_cos_by_OFF_onset.py and 11_OFF_class_BH_slope_lmm.R both read
cosine_hybrid_per_trial/ with no way to regenerate it from a clone. The numerical logic
below (template construction, cosine, interpolation onto T_REF) is UNCHANGED.

WHAT CHANGED vs the original, all plumbing:

  input     globbed *_perCL_kr.csv, which the 2026-09 reprocess replaced with typed zstd
            parquet and moved to psths/psths_beforestimtimescorr/. As harvested it matched
            ZERO files and silently did nothing. Now *_perCL_trials.parquet + read_parquet.

  sep       `fname.replace("_perCL_kr.csv", "")` stripped nothing once the input became
            parquet, so subject_expt_probe kept the whole filename and
            subject/experiment/probe came out as "..._imec0" / "perCL" / "trials.parquet".
            (The same stale-strip bug was found and fixed in build_off_strata.py.)
            Every id column downstream joins on was wrong.

  cohort    psths/ is a 31-animal SUPERSET carrying RAW stimulus labels. Without a filter
            the 7 revision animals mix into a published analysis; without relabelling the
            FAST_ISI animals (Batman, Waxey, Dua) pool their 2.087 s train click with real
            clicks. Applied PER FILE (one probe per file), so it costs nothing.
            DISCO_COHORT picks which (extended = 31, published = the frozen 24).

  templates CORTEX_CACHE now defaults to the REPO cache, data/processed/psth_cache/cortex,
            which build_psth_cache.py writes and which is the source of truth. The mount's
            _cache_cortex/ is only a mirror, and on 2026-09-18 it was 16 days stale (143
            probes / 24 animals) while the repo copy had 169 probes / 31 animals -- so every
            new animal would have been skipped with "no cortex cache". Override with
            DISCO_CORTEX_CACHE if you really want the mirror.

  output    per-probe parquet SHARDS, then an assembly step. The original appended to one
            shared CSV with mode="a", which is not concurrency-safe, so it could not be
            parallelised. DISCO_CPT_SHARD="i/N" gives worker sharding;
            DISCO_CPT_ASSEMBLE=1 concatenates into the canonical per_trial_cosine.csv that
            figS18b and 11_OFF_class_BH_slope_lmm.R read.

  states    "D" added. It is in the cache and is NOT marginal -- on Bruce d2 imec1 there are
            159 D trials vs 358 N, 146 W and 39 R, i.e. more D than wake. The original
            discarded it. IS and the three "Arousal from *" states are also present in the
            cache; add them here if wanted.
            NOTE this script scores each trial against its OWN state's template, whereas
            build_cosine.py was patched for the revision to be arousal-inclusive (arousal
            trials scored against their BASE-state template). They are deliberately NOT
            unified here -- that would change which trials enter figS18b -- but it is a
            one-line change if parity is wanted.

Outputs: <psths>/cosine_hybrid_per_trial[_wtemplate]/{per_trial_cosine.csv,time_grid.csv}
         DISCO_CPT_TEMPLATE=W scores every trial against the WAKE template instead of its
         own state's, writing to the _wtemplate directory so the two never collide.
Consumed by: figS19b_cos_by_OFF_onset.py, 11_OFF_class_BH_slope_lmm.R

Run:  DISCO_CPT_SHARD=0/8 python code/preprocessing/build_cosine_per_trial.py
      DISCO_CPT_ASSEMBLE=1 python code/preprocessing/build_cosine_per_trial.py
"""
import glob, gc, os, sys, json, time
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # put code/ on sys.path
import cohort                                                   # noqa: E402

REPO_ROOT    = Path(__file__).resolve().parents[2]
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
# TIER (env DISCO_COSINE_TIER): "cortex" (default, unchanged) or "brainstem". The same
# analysis on a different region set, mirroring build_cosine_wake_template.py's switch.
# brainstem reads the SUBCORT cache and keeps only regions in regions.BRAINSTEM_SET;
# cortex keeps the hardcoded CORTEX_BASES, so existing runs are bit-identical.
TIER = os.environ.get("DISCO_COSINE_TIER", "cortex").strip().lower()
if TIER not in ("cortex", "brainstem"):
    raise SystemExit(f"DISCO_COSINE_TIER must be cortex|brainstem, got {TIER!r}")
_CACHE_TIER = "cortex" if TIER == "cortex" else "subcort"
CORTEX_CACHE = Path(os.environ.get("DISCO_CORTEX_CACHE", PSTH_CACHE / _CACHE_TIER))
KR_GLOB      = str(PSTH_DIR / "*_perCL_trials.parquet")

TEMPLATE_STATE = os.environ.get("DISCO_CPT_TEMPLATE", "").strip()   # "" = own-state (original)
_SUF = "" if not TEMPLATE_STATE else f"_{TEMPLATE_STATE.lower()}template"
_TSUF = "" if TIER == "cortex" else f"_{TIER}"
OUT_DIR = Path(os.environ.get("DISCO_CPT_OUT",
                              PSTH_DIR / f"cosine_hybrid_per_trial{_SUF}{_TSUF}"))
SHARD_DIR = OUT_DIR / "shards"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SHARD_DIR.mkdir(parents=True, exist_ok=True)

PER_TRIAL_CSV = OUT_DIR / "per_trial_cosine.csv"
TIME_CSV      = OUT_DIR / "time_grid.csv"

_SH = os.environ.get("DISCO_CPT_SHARD")
SHARD_I, SHARD_N = (int(x) for x in _SH.split("/")) if _SH else (0, 1)


# Same config as hybrid_cosine.py
BASE_WIN  = (-0.200, 0.0)
EARLY_WIN = (0.0, 0.100)
RESP_WIN  = (0.0, 0.500)
PLOT_WIN  = (-0.050, 0.400)
LOAD_T_MIN, LOAD_T_MAX = -0.200, 0.600
MIN_UNITS, MIN_TRIALS = 5, 3

CORTEX_BASES = ["VISp","VISpm","VISa","VISam","VISl","SSp","SSs",
                "MOp","MOs","AUD","ACA","RSP"]
EXCLUDE_REGIONS = {"VISl"}
if TIER == "brainstem":
    # enumerate from the cache rather than hardcoding, as the wake-template builder does
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "revision"))
    from regions import BRAINSTEM_SET as _BS
    CORTEX_BASES = sorted(r for r in
                          (p.stem.replace("group_", "") for p in
                           CORTEX_CACHE.glob("group_*.parquet"))
                          if r in _BS)
    EXCLUDE_REGIONS = set()
    if not CORTEX_BASES:
        raise SystemExit(f"no brainstem groups in {CORTEX_CACHE}")
EXCLUDE_STIMS   = {"movie", "usv"}
# "D" added on harvest -- see header. IS also exists in the cache if wanted.
STATES = ["W", "N", "R", "D"]
# Arousal parity with build_cosine.py: arousal trials are KEPT AS THEIR OWN STATE in the
# output, but scored against their BASE-state template ('Arousal from N' -> the N template),
# because a template built from arousal trials alone would be unstable. The split() below is
# a no-op for plain states, so one loop covers both.
AROUSAL_STATES = ["Arousal from N", "Arousal from R"]
YVAR_AVG, YVAR_KR = "fr_bs", "fr_hz"

DT = 0.005
T_REF = np.arange(PLOT_WIN[0], PLOT_WIN[1] + 1e-6, DT)

# subject_expt_probe dropped: constant within a file, and `sep` carries it.
KR_USECOLS = ["trial_time","cluster_ids","bin_time","state",
              "stimulus","fr_hz","region_base"]


def safe_cosine(template, vectors):
    tn = np.linalg.norm(template)
    vn = np.linalg.norm(vectors, axis=0)
    cos = (template @ vectors) / (tn * vn + 1e-12)
    return np.clip(cos, -1.0, 1.0)

def _sep_of(fname):
    return fname.replace("_perCL_trials.parquet", "")

def load_completed():
    return {f.stem for f in SHARD_DIR.glob("*.parquet")} | \
           {f.stem for f in (OUT_DIR / "_empty").glob("*.marker")}

def mark_completed(fname):
    d = OUT_DIR / "_empty"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{_sep_of(fname)}.marker").touch()

def load_cortex_cache_for_sep(sep):
    parts = []
    for region in CORTEX_BASES:
        if region in EXCLUDE_REGIONS: continue
        pq = CORTEX_CACHE / f"group_{region}.parquet"
        if not pq.exists(): continue
        df = pd.read_parquet(pq)
        df = df[df["subject_expt_probe"] == sep]
        if df.empty: continue
        parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else None

def build_template(avg_df, region, state, stimulus):
    mask = ((avg_df["_region_group"] == region) &
            (avg_df["state"] == state) &
            (avg_df["stimulus"] == stimulus))
    df_grp = avg_df[mask]
    if df_grp.empty: return None
    times = np.sort(df_grp["bin_time"].unique()).astype(float)
    if len(times) < 8: return None
    early_mask = (times >= EARLY_WIN[0]) & (times <= EARLY_WIN[1])
    resp_mask  = (times >= RESP_WIN[0])  & (times <= RESP_WIN[1])
    # Exclude the stimulus-offset bins: their fr_hz is an estimate from the surviving
    # kernel taps, not a measurement, so neither the template peak nor the unit-quality
    # filter should be decided on them. Safe to simply drop here -- the cosine is a
    # per-bin dot product with no run-length logic, so removing bins cannot invent
    # continuity the way it would in detect_responders or build_off_strata.
    resp_mask &= ~_cfg.artifact_bins(stimulus, times)
    if early_mask.sum() == 0 or resp_mask.sum() == 0: return None
    t2i = {float(t): i for i, t in enumerate(times)}
    units = sorted(df_grp["cluster_ids"].unique())
    if len(units) < MIN_UNITS: return None
    unit2i = {u: i for i, u in enumerate(units)}
    U = np.full((len(units), len(times)), np.nan, dtype=np.float64)
    for row in df_grp.itertuples(index=False):
        ui = unit2i.get(row.cluster_ids)
        ti = t2i.get(float(row.bin_time))
        if ui is not None and ti is not None:
            U[ui, ti] = float(getattr(row, YVAR_AVG))
    good = ~np.any(np.isnan(U[:, resp_mask]), axis=1)
    if good.sum() < MIN_UNITS: return None
    good_units = [units[i] for i in range(len(units)) if good[i]]
    U = U[good]
    early_idx = np.where(early_mask)[0]
    mags = np.linalg.norm(U[:, early_idx], axis=0)
    i_peak = early_idx[int(np.argmax(mags))]
    template = U[:, i_peak].copy()
    if np.linalg.norm(template) < 1e-10: return None
    return dict(template=template, t_peak=float(times[i_peak]),
                units=good_units, times=times)


def compute_per_trial_cosine(trial_df, bin_times, tmpl_info):
    """Returns list of per-trial dicts (trial_idx, trial_time, cos_curve)."""
    template, t_peak, tmpl_units = tmpl_info["template"], tmpl_info["t_peak"], tmpl_info["units"]

    trials = trial_df["trial_time"].unique()
    if len(trials) < MIN_TRIALS: return None

    t = np.sort(bin_times)
    t2i = {round(float(tv), 6): i for i, tv in enumerate(t)}
    n_t = len(t)

    trial_units = set(trial_df["cluster_ids"].unique())
    shared_units = [u for u in tmpl_units if u in trial_units]
    if len(shared_units) < MIN_UNITS: return None

    tmpl_unit2i = {u: i for i, u in enumerate(tmpl_units)}
    shared_idx = [tmpl_unit2i[u] for u in shared_units]
    template_shared = template[shared_idx]
    if np.linalg.norm(template_shared) < 1e-10: return None

    unit2i = {u: i for i, u in enumerate(shared_units)}
    trial_list = sorted(trials)
    n_trials = len(trial_list)
    trial2i = {tr: i for i, tr in enumerate(trial_list)}

    tensor = np.full((len(shared_units), n_trials, n_t), np.nan, dtype=np.float32)
    for row in trial_df.itertuples(index=False):
        ui = unit2i.get(row.cluster_ids)
        ti = trial2i.get(row.trial_time)
        bi = t2i.get(round(float(row.bin_time), 6))
        if ui is not None and ti is not None and bi is not None:
            tensor[ui, ti, bi] = float(row.fr_hz)

    nan_frac = np.isnan(tensor).mean(axis=(1, 2))
    good_mask = nan_frac < 0.20
    if good_mask.sum() < MIN_UNITS: return None

    surviving = np.where(good_mask)[0]
    tensor = tensor[good_mask]
    template_final = template_shared[surviving]
    n_units = tensor.shape[0]
    tensor = np.nan_to_num(tensor, nan=0.0)
    if np.linalg.norm(template_final) < 1e-10: return None

    idx_base = (t >= BASE_WIN[0]) & (t < BASE_WIN[1])
    if idx_base.sum() == 0: return None
    baseline = tensor[:, :, idx_base].mean(axis=2, keepdims=True)
    tensor = tensor - baseline

    idx_resp = np.where((t >= RESP_WIN[0]) & (t <= RESP_WIN[1]))[0]
    if len(idx_resp) < 5: return None
    t_resp = t[idx_resp]
    t_rel = t_resp - t_peak

    out = []
    for tr_idx in range(n_trials):
        pop_resp = tensor[:, tr_idx, idx_resp]
        cos = safe_cosine(template_final, pop_resp)
        cos_interp = np.interp(T_REF, t_rel, cos, left=np.nan, right=np.nan)
        out.append(dict(trial_idx=tr_idx,
                        trial_time=float(trial_list[tr_idx]),
                        n_units=int(n_units),
                        mean_t_peak=float(t_peak),
                        cos_curve=cos_interp))
    return out



if __name__ == "__main__":
    n_t = len(T_REF)
    meta_cols = ["subject", "experiment", "probe", "subject_expt_probe",
                 "region", "stimulus", "state", "trial_idx", "trial_time",
                 "n_units", "mean_t_peak"]
    cos_cols = [f"cos_{i}" for i in range(n_t)]
    all_cols = meta_cols + cos_cols

    # ── assembly: shards -> the canonical CSV the consumers hardcode ──────
    if os.environ.get("DISCO_CPT_ASSEMBLE"):
        files = sorted(SHARD_DIR.glob("*.parquet"))
        if not files:
            raise SystemExit("no shards to assemble")
        df_all = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
        df_all = df_all.reindex(columns=all_cols)
        df_all.to_csv(PER_TRIAL_CSV, index=False)
        pd.DataFrame({"time_bin_idx": range(n_t), "time_s": T_REF}).to_csv(TIME_CSV, index=False)
        n_empty = len(list((OUT_DIR / "_empty").glob("*.marker")))
        (OUT_DIR / "run_manifest.json").write_text(json.dumps(dict(
            assembled=time.strftime("%Y-%m-%d %H:%M:%S"),
            cohort=os.environ.get("DISCO_COHORT", "extended"),
            cortex_cache=str(CORTEX_CACHE), states=STATES + AROUSAL_STATES,
            n_shards=len(files), n_empty=n_empty, rows=len(df_all),
            probes=int(df_all.subject_expt_probe.nunique()),
            animals=int(df_all.subject.nunique()),
        ), indent=2))
        print(f"  {len(files)} shards -> {len(df_all):,} rows, "
              f"{df_all.subject_expt_probe.nunique()} probes, "
              f"{df_all.subject.nunique()} animals")
        print(f"  {PER_TRIAL_CSV} ({PER_TRIAL_CSV.stat().st_size/1e6:.1f} MB)")
        raise SystemExit(0)

    print("=" * 70)
    print(f"PER-TRIAL COSINE -> {SHARD_DIR}")
    print(f"  tier         : {TIER}  ({len(CORTEX_BASES)} regions)")
    print(f"  cortex cache : {CORTEX_CACHE}")
    print(f"  states       : {STATES} + {AROUSAL_STATES} (base-state templates)")
    print(f"  cohort       : {os.environ.get('DISCO_COHORT','extended')}")
    print("=" * 70)

    pd.DataFrame({"time_bin_idx": range(n_t), "time_s": T_REF}).to_csv(TIME_CSV, index=False)

    all_files = sorted(glob.glob(KR_GLOB))
    only = os.environ.get("DISCO_CPT_ONLY")
    if only:
        all_files = [f for f in all_files if only in Path(f).name]
    all_files = all_files[SHARD_I::SHARD_N]
    completed = load_completed()
    remaining = [f for f in all_files if _sep_of(Path(f).name) not in completed]
    print(f"Files: {len(all_files)} for this worker, {len(remaining)} remaining")

    total = 0
    for fi, fpath in enumerate(remaining):
        fname = Path(fpath).name
        sep = _sep_of(fname)
        print(f"\n[{fi+1}/{len(remaining)}] {sep}", flush=True)
        try:
            if not cohort.in_cohort(sep):
                print("  not in cohort, skip"); mark_completed(fname); continue

            avg_df = load_cortex_cache_for_sep(sep)
            if avg_df is None or avg_df.empty:
                # _CACHE_TIER, not "cortex": under DISCO_COSINE_TIER=brainstem this
                # reads the SUBCORT cache, and a probe with no brainstem regions is
                # skipped here legitimately. The message used to say "cortex" on every
                # tier, which reads like the brainstem run is silently doing nothing.
                print(f"  no {_CACHE_TIER} cache, skip"); mark_completed(fname); continue
            avg_df["state"]    = avg_df["state"].astype(str).str.strip()
            avg_df["stimulus"] = avg_df["stimulus"].astype(str).str.strip().str.lower()
            # templates come only from base states ...
            avg_df = avg_df[avg_df["state"].isin(STATES)
                            & ~avg_df["stimulus"].isin(EXCLUDE_STIMS)]

            df = pd.read_parquet(fpath, columns=KR_USECOLS)
            df = df[(df["bin_time"] >= LOAD_T_MIN) & (df["bin_time"] <= LOAD_T_MAX)]
            df["stimulus"]    = df["stimulus"].astype(str).str.strip().str.lower()
            df["state"]       = df["state"].astype(str).str.strip()
            df["region_base"] = df["region_base"].astype(str).str.strip()
            # FAST_ISI relabel, per file: their `click` is a 2.087 s train click and must
            # not pool with real clicks. No-op for every other animal.
            if cohort.split_probe_key(sep)[0] in cohort.FAST_ISI:
                df["stimulus"] = df["stimulus"].map(
                    lambda x: cohort.STIMULUS_RENAMES.get(x, x))
                print("  FAST_ISI animal: stimulus labels relabelled")
            df = df[~df["stimulus"].isin(EXCLUDE_STIMS)
                    # ... while single trials keep their NATIVE arousal state label
                    & df["state"].isin(STATES + AROUSAL_STATES)
                    & df["region_base"].isin(set(CORTEX_BASES) - EXCLUDE_REGIONS)]
            if df.empty:
                print("  no cortical trial data, skip"); mark_completed(fname); continue

            bin_times = np.sort(df["bin_time"].unique())
            regions = sorted(set(df["region_base"].unique())
                             & set(avg_df["_region_group"].unique()))
            stimuli = sorted(set(df["stimulus"].unique()) & set(avg_df["stimulus"].unique()))
            subject, experiment, probe = sep.rsplit("_", 2)

            rows = []
            for region in regions:
                for stimulus in stimuli:
                    for state in STATES + AROUSAL_STATES:
                        # WAKE-TEMPLATE VARIANT. The original scores each trial against its
                        # OWN state template (is the response still stereotyped within this
                        # state?). With DISCO_CPT_TEMPLATE=W every trial is scored against the
                        # WAKE template instead (does it still look like waking?). Those are
                        # different questions and the two outputs are deliberately NOT
                        # interchangeable -- see the note at the top of the original file.
                        tmpl_state = (TEMPLATE_STATE if TEMPLATE_STATE
                                      else state.split("Arousal from ")[-1])
                        tmpl = build_template(avg_df, region, tmpl_state, stimulus)
                        if tmpl is None: continue
                        trial_df = df[(df["region_base"] == region)
                                      & (df["stimulus"] == stimulus)
                                      & (df["state"] == state)]
                        if trial_df.empty: continue
                        res = compute_per_trial_cosine(trial_df, bin_times, tmpl)
                        if res is None: continue
                        for tr in res:
                            row = dict(subject=subject, experiment=experiment, probe=probe,
                                       subject_expt_probe=sep, region=region,
                                       stimulus=stimulus, state=state,
                                       trial_idx=tr["trial_idx"], trial_time=tr["trial_time"],
                                       n_units=tr["n_units"], mean_t_peak=tr["mean_t_peak"])
                            for i, val in enumerate(tr["cos_curve"]):
                                row[f"cos_{i}"] = val
                            rows.append(row)

            if rows:
                pd.DataFrame(rows, columns=all_cols).to_parquet(
                    SHARD_DIR / f"{sep}.parquet", compression="zstd", index=False)
                total += len(rows)
                print(f"  -> {len(rows)} per-trial rows "
                      f"({len(regions)} regions x {len(stimuli)} stim x {len(STATES)+len(AROUSAL_STATES)} states)")
            else:
                print("  no rows"); mark_completed(fname)
            del df, avg_df; gc.collect()

        except Exception as exc:
            import traceback
            print(f"  ERROR: {exc}"); traceback.print_exc(); gc.collect()

    print(f"\nDONE - worker {SHARD_I}/{SHARD_N}: {total:,} rows")
