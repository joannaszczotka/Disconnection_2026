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

DETECTOR (env DISCO_OFF_DETECTOR) selects how the OFF operating point is set. Detection
itself is unchanged in shape -- a run of >=MIN_OFF_BINS below an operating point, gaps of
<=OFF_GAP_BINS bridged -- but WHERE that operating point comes from is the whole question:

  quantile_pertrial  the original: threshold = OFF_Q quantile of THAT TRIAL's own baseline
                     active fraction. Kept to reproduce historical numbers. MEASURED BIAS:
                     the threshold tracks the trial's baseline (rho=+0.83, 2.3x span), so
                     the deeper the NREM the stricter the criterion. On Bruce d2 imec1 the
                     deepest-baseline quartile is called has_truncating_off in 14.4% of
                     trials vs 50.0% for the lightest (chi2 p=3e-7) -- i.e. the trials most
                     likely to contain a real evoked OFF are the least likely to be labelled
                     one. `has_truncating_off` is the stratification variable for figS18b,
                     figS19 and 11_OFF_class_BH_slope_lmm.R, so this is not cosmetic.

  quantile_fixed     same statistic, but the quantile is taken ONCE over every trial's
                     baseline in a (probe, state), then applied to all its trials. Removes
                     the within-probe bias above. Still a fraction-of-units-active criterion,
                     so it does NOT transfer across probes of different size.

  oo_threshold       on_off_detection's `threshold` method (Chen et al. 2009), run on the
                     POOLED unit spike train -- a genuine unit-based detector, from the
                     package already installed in this environment. Read-only use: nothing
                     in that package is modified, and nothing from it is vendored here.

                     Its AUTO thresholds do not work at our pooling level -- measured on
                     Bruce d2 imec1 (246 cortical units, 398 Hz pooled), the auto count
                     threshold lands at 0.25 spikes/10ms bin and yields 1 OFF in 60 trials
                     (0.1% occupancy); RSP alone (120 units) gives 4. So count_threshold is
                     set explicitly, as a PER-UNIT silence rate:

                         count_threshold = OO_OFF_HZ_PER_UNIT * n_units * binsize

                     Per-unit, not pooled, is the point. CSC-UW prefer a `cap0` constraint
                     ("OFF = silent") because it is population-size-invariant -- but that is
                     invariant only because zero is zero at any population size; an absolute
                     POOLED rate is not. Scaling by n_units is the invariant formulation and
                     is this script's own choice, not theirs. Measured sweep at 246 units:
                     0.4 Hz/unit -> 3% occupancy, 0.8 -> 14%, 1.6 -> 39%.

Method audit: CSC-UW/on_off_detection (public, MIT) and CSC-UW/offproj (private), read via
the GitHub API only. Their manuscript OFFs come from hand-tuned morphological quantile
thresholds, NOT from the unit-based line; their `sticky` engine (Li & La Camera 2025) is
recommended in a doc section flagged [PENDING USER CONFIRMATION] and is absent from the
version installed here. No attempt is made to install or change it -- discoflow/on_off.py
and several ANPIX scripts import the installed version.

Cohort: psths/ is a 31-animal superset with RAW stimulus labels, so this script applies
config.relabel_stimuli() then config.select_cohort() (DISCO_COHORT: extended = all 31
probes=218, published = the frozen 24, probes=179). It previously did neither.

Outputs: <psths>/off_truncation_aligned__<detector>/{per_trial,time_courses,time_grid}.csv
Each detector writes its own directory so arms can be compared side by side; point the
consumers at whichever wins code/qc/compare_off_detectors.py.
Consumed by: figS19b_cos_by_OFF_onset.py, figS20_OFFonset_popclass.py,
             11_OFF_class_BH_slope_lmm.R  (staged into data/r_stats/off_lmm/inputs/)

NOTE: depends on stimulus times, so it MUST be re-run after the stim-time correction.
Run: DISCO_OFF_DETECTOR=quantile_fixed OMP_NUM_THREADS=8 nice -n 10 \
         python code/preprocessing/build_off_strata.py
"""
import os, gc, glob, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # put code/ on sys.path
import config as _cfg                                          # noqa: E402

# ── Paths ─────────────────────────────────────────────────────────────────
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import PSTH_DIR, PSTH_SIBLINGS                    # DISCO_ARTIFACT switches this
KR_GLOB  = str(PSTH_DIR / "*_perCL_trials.parquet")   # was *_perCL_kr.csv
DETECTOR = os.environ.get("DISCO_OFF_DETECTOR", "quantile_fixed")
_VALID = ("quantile_pertrial", "quantile_fixed", "oo_threshold")
if DETECTOR not in _VALID:
    raise SystemExit(f"DISCO_OFF_DETECTOR={DETECTOR!r}; expected one of {_VALID}")
OUT_DIR = Path(os.environ.get("DISCO_OFF_OUT",
                              PSTH_DIR / f"off_truncation_aligned__{DETECTOR}"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
# Per-probe parquet SHARDS during the run: concurrency-safe (the old shared-CSV
# append was not), resumable by file existence, typed and compressed. The canonical
# per_trial.csv the consumers hardcode is assembled from them afterwards --
# figS18b, figS19 and 11_OFF_class_BH_slope_lmm.R all read that one path.
SHARD_TRIAL = OUT_DIR / "shards" / "per_trial"
SHARD_TC    = OUT_DIR / "shards" / "time_courses"
SHARD_OFF   = OUT_DIR / "shards" / "per_off"
SHARD_TRIAL.mkdir(parents=True, exist_ok=True)
SHARD_TC.mkdir(parents=True, exist_ok=True)
SHARD_OFF.mkdir(parents=True, exist_ok=True)
OUT_TRIAL = OUT_DIR / "per_trial.csv"
OUT_TC    = OUT_DIR / "time_courses.csv"
# per_off.csv: EVERY detected OFF over the whole trial, one row each. per_trial.csv keeps
# only a count plus the first onset inside POST_STIM_OFF_WIN -- ~8% of what is detected --
# so any question about a different window, about OFF duration, about more than one OFF in
# a trial, or about whether a "no OFF" trial really has none, is unanswerable from it.
# With this table the window becomes a READ-TIME filter and never needs re-detecting.
OUT_OFF   = OUT_DIR / "per_off.csv"
OUT_TGRID = OUT_DIR / "time_grid.csv"

# Worker sharding: DISCO_OFF_SHARD="i/N" takes every Nth file. No locking, no IPC --
# each worker owns disjoint probes and writes only its own shard files.
_SH = os.environ.get("DISCO_OFF_SHARD")
SHARD_I, SHARD_N = (int(x) for x in _SH.split("/")) if _SH else (0, 1)

# ── Config ────────────────────────────────────────────────────────────────
BIN_SIZE = 0.005

ACTIVE_FR_THRESH_HZ = 0.5
SMOOTH_BINS  = 5         # boxcar on AF time series (different layer from KR)
OFF_Q        = 0.20
MIN_OFF_BINS = 8         # 40 ms
OFF_GAP_BINS = 2

# oo_threshold only. Per-unit silence rate -> count_threshold (see docstring).
OO_OFF_HZ_PER_UNIT = float(os.environ.get("DISCO_OO_OFF_HZ_PER_UNIT", "0.8"))
OO_BINSIZE = 0.010       # on_off_detection's own binsize for the pooled train

POST_STIM_OFF_WIN = (0.05, 0.20)
EARLY_WIN = (0.05, 0.15)
LATE_WIN  = (0.20, 0.40)
BASE_WIN  = (-0.50, 0.0)

# D and the arousal states added 2026-09-18. OFF detection is per-trial and
# self-contained, so unlike cosine there is no template/base-state question -- arousal
# trials are detected like any other. The reason to include them: popclass v14 already
# carries 28,693 "Arousal from N" rows and the cosine per-trial build now carries D +
# arousal, so an OFF table limited to W/N/R silently drops all of them at the
# (subject_expt_probe, region, stimulus, state, trial_idx) inner join that figS18b and
# 11_OFF_class_BH_slope_lmm.R perform.
# CAVEAT: POST_STIM_OFF_WIN (0.05, 0.20) s was chosen for evoked OFFs in NREM. The rows
# for W/arousal are computed correctly but "an evoked OFF in wake" is a different object;
# current consumers filter to state == "N".
STATES = ["W", "N", "R", "D", "Arousal from N", "Arousal from R"]
CORTEX_BASES = ["VISp", "VISpm", "VISa", "VISam", "SSp", "SSs",
                "MOp", "MOs", "AUD", "ACA", "RSP"]
EXCLUDE_REGIONS = {"VISl"}
EXCLUDE_STIMS   = {"movie", "usv"}

MIN_UNITS_POOL_OFF = 10
MIN_UNITS_PER_REG  = 5
MIN_TRIALS_PER_GRP = 5
MAX_NAN_FRAC       = 0.20

# subject_expt_probe dropped: it is constant within a file and `sep` carries it, so
# reading it means an extra ~6M-row object column per probe for nothing.
KR_USECOLS = ["trial_time", "cluster_ids", "bin_time", "state",
              "stimulus", "fr_hz", "region_base"]
if DETECTOR == "oo_threshold":
    KR_USECOLS = KR_USECOLS + ["spike_count"]   # raw counts: the unit-based train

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

def _runs_from_mask(mask):
    """[(start,end)) runs of 1s in a 0/1 mask, after bridging short gaps and
    dropping runs shorter than MIN_OFF_BINS. Shared by every detector so the OFF
    *shape* rule is identical and only the operating point differs."""
    off = fill_short_zero_gaps(mask.astype(np.uint8), OFF_GAP_BINS)
    runs, i, n = [], 0, len(off)
    while i < n:
        if off[i] == 0:
            i += 1
            continue
        j = i
        while j < n and off[j] == 1:
            j += 1
        if (j - i) >= MIN_OFF_BINS:
            runs.append((i, j))
        i = j
    return runs


def active_fraction(trial_mat, masked_bins=None):
    """Smoothed fraction of units above ACTIVE_FR_THRESH_HZ, per bin.

    masked_bins marks the stimulus-offset artifact window (mask_offset_artifact.py),
    which is NaN in every unit and trial. `NaN > thresh` is False, so left alone those
    bins read as SILENCE and the detector manufactures an OFF — verified: click OFF
    onsets piled up 3-4x at 185-195 ms and vanished at 210-230, while flash stayed flat.
    OFF_GAP_BINS (2) is too narrow to bridge a 5-bin mask, so bridging cannot save it.

    Instead the fraction is linearly interpolated across the masked bins, BEFORE
    smoothing so the zeros never leak into neighbours. A genuine OFF spanning the window
    stays OFF (both sides low), a non-OFF stays non-OFF (both sides high): the detector
    neither invents nor splits an OFF over bins we deliberately removed."""
    frac = (trial_mat > ACTIVE_FR_THRESH_HZ).mean(axis=0)
    if masked_bins is not None and masked_bins.any() and (~masked_bins).sum() >= 2:
        idx = np.arange(len(frac))
        good = ~masked_bins
        frac = frac.copy()
        frac[masked_bins] = np.interp(idx[masked_bins], idx[good], frac[good])
    return smooth_1d(frac, SMOOTH_BINS)


# ── Detectors ─────────────────────────────────────────────────────────────
# Each exposes fit(recs_for_one_state) -> operating point, and
# detect(rec, op) -> {trial_index: [(start_bin, end_bin), ...]}.
# Hoisting fit() out of the trial loop IS the bias fix: the original folded the two
# together, so every trial set its own threshold from its own baseline.

class QuantilePerTrial:
    """Original behaviour. Threshold = OFF_Q quantile of THIS trial's baseline."""
    name = "quantile_pertrial"
    needs_counts = False

    def fit(self, recs, TGRID):
        return None

    def detect(self, rec, op, TGRID):
        bm = (TGRID >= BASE_WIN[0]) & (TGRID < BASE_WIN[1])
        out = {}
        for ti, af in enumerate(rec["af"]):
            thr = (np.quantile(af[bm], OFF_Q) if bm.sum() >= 2 * SMOOTH_BINS
                   else np.quantile(af, OFF_Q))
            out[ti] = _runs_from_mask(af <= thr)
        return out


class QuantileFixed:
    """One threshold per (probe, state), from every trial's baseline pooled."""
    name = "quantile_fixed"
    needs_counts = False

    def fit(self, recs, TGRID):
        bm = (TGRID >= BASE_WIN[0]) & (TGRID < BASE_WIN[1])
        pool = np.concatenate([af[bm] for rec in recs for af in rec["af"]])
        return float(np.quantile(pool, OFF_Q)) if pool.size else None

    def detect(self, rec, op, TGRID):
        if op is None:
            return {ti: [] for ti in range(len(rec["af"]))}
        return {ti: _runs_from_mask(af <= op) for ti, af in enumerate(rec["af"])}


class OOThreshold:
    """on_off_detection's `threshold` (Chen et al. 2009) on the pooled unit train.

    Used read-only from the installed package. count_threshold is set explicitly as a
    PER-UNIT silence rate (auto-thresholding fails at this pooling level, see docstring).
    Detection runs once per group over all its trials via bouts_df, then OFF periods are
    mapped back to trials; the package's own cut-and-concatenate handles the gaps.
    """
    name = "oo_threshold"
    needs_counts = True

    def fit(self, recs, TGRID):
        return None            # operating point is per-group (depends on n_units)

    def detect(self, rec, op, TGRID):
        from on_off_detection import OnOffModel, THRESHOLD_PARAMS
        n_tr = len(rec["af"])
        out = {ti: [] for ti in range(n_tr)}
        counts, trials = rec["counts"], rec["trials"]
        if counts is None or not len(trials):
            return out
        lo, hi = float(TGRID[0]), float(TGRID[-1]) + BIN_SIZE
        centres = TGRID + BIN_SIZE / 2.0
        train = np.sort(np.concatenate([
            np.repeat(trials[ti] + centres, counts[ti].astype(int))
            for ti in range(n_tr)])) if n_tr else np.array([])
        if train.size < 100:
            return out
        bouts = pd.DataFrame({"start_time": trials + lo,
                              "end_time": trials + hi, "state": "bout"})
        bouts["duration"] = bouts.end_time - bouts.start_time
        params = dict(THRESHOLD_PARAMS)
        params["binsize"] = OO_BINSIZE
        params["count_threshold"] = OO_OFF_HZ_PER_UNIT * rec["n_units"] * OO_BINSIZE
        try:
            res = OnOffModel([train], float(bouts.duration.sum()), method="threshold",
                             params=params, bouts_df=bouts, verbose=False).run()
        except Exception as exc:
            print(f"    oo_threshold failed ({type(exc).__name__}: {exc}); no OFFs")
            return out
        res = res[res["state"] == "off"]
        for _, r in res.iterrows():
            # Assign each OFF to the trial whose WINDOW contains it. Searching `trials`
            # (the stimulus times) was wrong: every window starts at trials[i]+lo, i.e.
            # ~1 s BEFORE its own stimulus, so an OFF beginning pre-stimulus has
            # start_time < trials[i], landed on trial i-1, and was then silently dropped
            # by the rel_s >= hi guard below. That removed EVERY pre-stimulus OFF --
            # measured: onsets began at +2.5 ms and ongoing_at_stim was 0 everywhere.
            ti = int(np.searchsorted(trials + lo, r.start_time, side="right") - 1)
            if ti < 0 or ti >= n_tr:
                continue
            rel_s, rel_e = r.start_time - trials[ti], r.end_time - trials[ti]
            if rel_s < lo or rel_s >= hi:
                continue                      # spans a trial gap; drop
            sb = int(np.searchsorted(TGRID, rel_s))
            eb = int(np.clip(np.searchsorted(TGRID, rel_e), sb + 1, len(TGRID)))
            if (eb - sb) >= MIN_OFF_BINS:
                out[ti].append((sb, eb))
        for ti in out:
            out[ti].sort()
        return out


DETECTORS = {d.name: d for d in (QuantilePerTrial(), QuantileFixed(), OOThreshold())}
DET = DETECTORS[DETECTOR]


# ── Setup ─────────────────────────────────────────────────────────────────
def _sep_of(fname):
    return fname.replace("_perCL_trials.parquet", "")
def _completed():
    return {f.stem for f in SHARD_TRIAL.glob("*.parquet")} | \
           {f.stem for f in (OUT_DIR / "shards" / "_empty").glob("*.marker")}
def _mark(fname):
    """Record a probe that legitimately produced no rows, so it is not retried."""
    d = OUT_DIR / "shards" / "_empty"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{_sep_of(fname)}.marker").touch()

all_files = sorted(glob.glob(KR_GLOB))
_only = os.environ.get("DISCO_OFF_ONLY")          # substring filter, for smoke runs
if _only:
    all_files = [f for f in all_files if _only in Path(f).name]
    print(f"DISCO_OFF_ONLY={_only!r} -> {len(all_files)} file(s)")
all_files = all_files[SHARD_I::SHARD_N]
done = _completed()
remaining = [f for f in all_files if _sep_of(Path(f).name) not in done]
if SHARD_N > 1:
    print(f"worker {SHARD_I}/{SHARD_N}: {len(all_files)} of this worker's files")
print(f"Files: {len(all_files)} total | {len(done)} done | {len(remaining)} to do")
print(f"POST_STIM_OFF_WIN: {POST_STIM_OFF_WIN}  (aligned to response window)")
print(f"Detector: {DETECTOR}   Output dir: {OUT_DIR}")

TGRID = (pd.read_csv(OUT_TGRID)["time_s"].to_numpy()
         if OUT_TGRID.exists() else None)
if TGRID is not None:
    print(f"TGRID: {len(TGRID)} bins, {TGRID[0]*1000:.1f} → {TGRID[-1]*1000:.1f} ms")


# ── Assembly ──────────────────────────────────────────────────────────────
# DISCO_OFF_ASSEMBLE=1 concatenates the per-probe shards into the canonical CSVs.
# per_trial.csv is the contract: figS19b_cos_by_OFF_onset.py, figS20_OFFonset_popclass.py
# and 11_OFF_class_BH_slope_lmm.R all read <psths>/off_truncation_aligned/per_trial.csv.
if os.environ.get("DISCO_OFF_ASSEMBLE"):
    import json
    for shard_dir, out_csv, label in ((SHARD_TRIAL, OUT_TRIAL, "per_trial"),
                                      (SHARD_TC, OUT_TC, "time_courses"),
                                      (SHARD_OFF, OUT_OFF, "per_off")):
        files = sorted(shard_dir.glob("*.parquet"))
        if not files:
            print(f"  {label}: no shards, skipped")
            continue
        df_all = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
        df_all.to_csv(out_csv, index=False)
        print(f"  {label}: {len(files)} shards -> {len(df_all):,} rows, "
              f"{out_csv.stat().st_size/1e6:.1f} MB  {out_csv}")
    n_empty = len(list((OUT_DIR / "shards" / "_empty").glob("*.marker"))) \
        if (OUT_DIR / "shards" / "_empty").exists() else 0
    (OUT_DIR / "run_manifest.json").write_text(json.dumps(dict(
        assembled=time.strftime("%Y-%m-%d %H:%M:%S"), detector=DETECTOR,
        cohort=os.environ.get("DISCO_COHORT", "extended"),
        n_shards=len(list(SHARD_TRIAL.glob("*.parquet"))), n_empty=n_empty,
        config=dict(off_q=OFF_Q, min_off_bins=MIN_OFF_BINS, off_gap_bins=OFF_GAP_BINS,
                    active_fr_thresh_hz=ACTIVE_FR_THRESH_HZ, smooth_bins=SMOOTH_BINS,
                    post_stim_off_win=list(POST_STIM_OFF_WIN),
                    oo_off_hz_per_unit=OO_OFF_HZ_PER_UNIT, oo_binsize=OO_BINSIZE),
    ), indent=2))
    print(f"  manifest -> {OUT_DIR / 'run_manifest.json'}")
    raise SystemExit(0)


# ── Main loop ─────────────────────────────────────────────────────────────
n_done = 0; t0 = time.time()
for fi, fpath in enumerate(remaining):
    fname = Path(fpath).name
    # NB the original stripped "_perCL_kr.csv" -- stale from before the parquet switch,
    # so sep kept the whole filename and subject/experiment/probe came out as
    # "..._imec0" / "perCL" / "trials.parquet". Every id column downstream joins on was wrong.
    sep   = _sep_of(fname)
    print(f"\n[{fi+1}/{len(remaining)}] {sep}  ({time.strftime('%H:%M:%S')})")
    try:
        df = pd.read_parquet(fpath, columns=KR_USECOLS)      # was read_csv
        df["state"]       = df["state"].astype(str).str.strip()
        df["stimulus"]    = df["stimulus"].astype(str).str.strip().str.lower()
        df["region_base"] = df["region_base"].astype(str).str.strip()
        df["bin_time"]    = df["bin_time"].astype(float)
        # psths/ is a 31-animal SUPERSET carrying RAW stimulus labels, and config.py is
        # explicit that direct readers must handle both: without relabelling, the FAST_ISI
        # animals (Batman, Waxey, Dua) pool their 2.087 s train click with real clicks;
        # without a cohort filter the 7 revision animals mix into a published
        # stratification. DISCO_COHORT picks which (extended = 31, published = 24).
        #
        # Done per FILE, not per row: one probe per file, so cohort membership and the
        # FAST_ISI rename are properties of that probe. Calling config.select_cohort /
        # relabel_stimuli on the frame instead costs ~110 GB and ~10 min per probe
        # (.copy() plus Series.replace over ~6M object-dtype rows).
        import cohort as _cohort
        if not _cohort.in_cohort(sep):
            print(f"  not in cohort (DISCO_COHORT="
                  f"{os.environ.get('DISCO_COHORT','extended')}), skip")
            _mark(fname); continue
        if _cohort.split_probe_key(sep)[0] in _cohort.FAST_ISI:
            df["stimulus"] = df["stimulus"].map(
                lambda x: _cohort.STIMULUS_RENAMES.get(x, x))
            print(f"  FAST_ISI animal: stimulus labels relabelled")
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

        # Exact float equality is WRONG here. When TGRID is read back from
        # time_grid.csv (any resume, or any run into an existing OUT_DIR) the CSV round
        # trip perturbs some values by ~1e-16: measured 52 of 400 bins, so 13% of every
        # trial was silently dropped, changing the detector's operating point on 87% of
        # trials. Snap each bin_time to the nearest grid value within half a bin instead.
        # This restores those bins AND preserves the "every bin_time is exactly in TGRID"
        # invariant that the searchsorted scatter below depends on.
        _bt = df["bin_time"].to_numpy()
        _j  = np.clip(np.searchsorted(TGRID, _bt), 0, len(TGRID) - 1)
        _lo = np.maximum(_j - 1, 0)
        _j  = np.where(np.abs(TGRID[_lo] - _bt) <= np.abs(TGRID[_j] - _bt), _lo, _j)
        _ok = np.abs(TGRID[_j] - _bt) <= BIN_SIZE / 2
        df = df.loc[_ok].assign(bin_time=TGRID[_j[_ok]])
        if df.empty:
            print("  no bins match TGRID, skip"); _mark(fname); continue

        subject, experiment, probe_name = sep.rsplit("_", 2)
        per_trial_rows, tc_rows, per_off_rows = [], [], []
        skip_units, skip_trials, skip_nan = 0, 0, 0

        # ── PASS A: build X once per group, keep only the reduced traces ──
        # Detection needs a 1-D trace per trial (active fraction, or pooled counts),
        # never the full unit x bin matrix -- so X is discarded here and never rebuilt.
        recs = []
        base_idx = (TGRID >= BASE_WIN[0]) & (TGRID < BASE_WIN[1])
        e_idx    = (TGRID >= EARLY_WIN[0]) & (TGRID < EARLY_WIN[1])
        l_idx    = (TGRID >= LATE_WIN[0])  & (TGRID < LATE_WIN[1])

        for (stim, state), grp in df.groupby(["stimulus", "state"], observed=True):
            trials = np.sort(grp["trial_time"].unique())
            units  = np.sort(grp["cluster_ids"].unique())
            unit_region = (grp.drop_duplicates("cluster_ids")
                              .set_index("cluster_ids")["region_base"]
                              .reindex(units))

            if len(trials) < 2 * MIN_TRIALS_PER_GRP: skip_trials += 1; continue
            if len(units)  < MIN_UNITS_POOL_OFF:    skip_units  += 1; continue

            # Scatter rather than pivot_table: the latter built ~50 GB of intermediates
            # per worker, which caps parallelism at 1-2 workers. trials/units/TGRID are
            # sorted and every bin_time was filtered to be in TGRID, so searchsorted is
            # an exact index lookup.
            ti = np.searchsorted(trials, grp["trial_time"].to_numpy())
            ui = np.searchsorted(units,  grp["cluster_ids"].to_numpy())
            bi = np.searchsorted(TGRID,  grp["bin_time"].to_numpy())
            X = np.full((len(trials), len(units), len(TGRID)), np.nan, dtype=np.float32)
            X[ti, ui, bi] = grp["fr_hz"].to_numpy(dtype=np.float32)

            nan_frac = np.isnan(X).mean(axis=(0, 2))
            keep = nan_frac < MAX_NAN_FRAC
            X = X[:, keep, :]
            unit_region_kept = unit_region.iloc[np.where(keep)[0]]
            # Bins that are NaN in EVERY unit and trial are the deliberately masked
            # artifact window, not missing data. Record them before zero-filling so
            # active_fraction can interpolate rather than read them as silence.
            masked_bins = np.isnan(X).all(axis=(0, 1))
            X = np.nan_to_num(X, nan=0.0)

            if X.shape[1] < MIN_UNITS_POOL_OFF:
                skip_nan += 1; del X; continue

            af = np.vstack([active_fraction(X[ti], masked_bins)
                            for ti in range(X.shape[0])])

            counts = None
            if DET.needs_counts:
                kept_ids = units[keep]
                km = np.isin(grp["cluster_ids"].to_numpy(), kept_ids)
                counts = np.zeros((len(trials), len(TGRID)), dtype=np.float64)
                sc = grp["spike_count"].to_numpy(dtype=np.float64)[km]
                np.add.at(counts, (ti[km], bi[km]), np.nan_to_num(sc, nan=0.0))
                # masked bins carry no counts; interpolate so a counts-based detector
                # sees the same continuity active_fraction does.
                if masked_bins.any() and (~masked_bins).sum() >= 2:
                    gi = np.arange(counts.shape[1]); gd = ~masked_bins
                    for _t in range(counts.shape[0]):
                        counts[_t, masked_bins] = np.interp(gi[masked_bins], gi[gd],
                                                            counts[_t, gd])

            # per-region baseline-subtracted population response (detection-independent)
            regions = {}
            for region in unit_region_kept.dropna().unique():
                u_mask = (unit_region_kept == region).to_numpy()
                if u_mask.sum() < MIN_UNITS_PER_REG: continue
                pop_fr = X[:, u_mask, :].mean(axis=1)
                regions[region] = (pop_fr - np.nanmean(pop_fr[:, base_idx],
                                                       axis=1, keepdims=True),
                                   int(u_mask.sum()))

            recs.append(dict(stim=str(stim), state=str(state), trials=trials,
                             af=af, counts=counts, n_units=int(X.shape[1]),
                             regions=regions,
                             # TGRID bins the stimulus-offset mask covers for THIS
                             # stimulus, so each emitted OFF can report whether it
                             # overlaps bins whose active fraction was interpolated.
                             art_bins=_cfg.artifact_bins(str(stim), TGRID)))
            del X
            gc.collect()

        # ── FIT: one operating point per (probe, state) ───────────────────
        ops = {st: DET.fit([r for r in recs if r["state"] == st], TGRID)
               for st in {r["state"] for r in recs}}

        # ── PASS B: detect and emit ───────────────────────────────────────
        bin_lo = np.searchsorted(TGRID, POST_STIM_OFF_WIN[0])
        bin_hi = np.searchsorted(TGRID, POST_STIM_OFF_WIN[1])

        for rec in recs:
            offs_by_trial = DET.detect(rec, ops[rec["state"]], TGRID)
            n_tr = len(rec["trials"])
            # Detector-INDEPENDENT sleep-depth axis, so arms are scored on one axis
            # (the per-trial arm's threshold is internal to detect() and not comparable).
            base_af = rec["af"][:, base_idx].mean(axis=1)
            has_off  = np.zeros(n_tr, dtype=bool)
            onset_ms = np.full(n_tr, np.nan)
            n_offs   = np.zeros(n_tr, dtype=int)
            for ti in range(n_tr):
                offs = offs_by_trial.get(ti, [])
                n_offs[ti] = len(offs)
                trunc = [(s, e) for s, e in offs if bin_lo <= s < bin_hi]
                if trunc:
                    has_off[ti]  = True
                    onset_ms[ti] = TGRID[trunc[0][0]] * 1000
                # Full record of every OFF in this trial. No region column: detection is on
                # the pooled cortical population, so a region column would just duplicate
                # each OFF n_regions times.
                for oi, (sb, eb) in enumerate(offs):
                    on_ms  = float(TGRID[sb] * 1000)
                    off_ms = float((TGRID[eb] if eb < len(TGRID)
                                    else TGRID[-1] + BIN_SIZE) * 1000)
                    per_off_rows.append(dict(
                        subject=subject, experiment=experiment, probe=probe_name,
                        subject_expt_probe=sep,
                        stimulus=rec["stim"], state=rec["state"],
                        trial_idx=int(ti), trial_time=float(rec["trials"][ti]),
                        off_idx=int(oi),
                        onset_ms=on_ms, offset_ms=off_ms, duration_ms=off_ms - on_ms,
                        in_post_stim_win=bool(bin_lo <= sb < bin_hi),
                        # True when this OFF overlaps the stimulus-offset mask, where the
                        # active fraction was interpolated rather than measured. The event
                        # is kept -- excluding the bins would split OFFs into sub-threshold
                        # fragments and silently delete real ones -- but its onset/offset
                        # can be uncertain by up to the mask width (25 ms), so downstream
                        # can drop these as a sensitivity check.
                        spans_artifact=bool(rec["art_bins"][sb:max(eb, sb + 1)].any()),
                        ongoing_at_stim=bool(sb < np.searchsorted(TGRID, 0.0) <= eb),
                        n_units_pool=rec["n_units"],
                        base_af=float(base_af[ti]),
                        detector=DETECTOR,
                    ))

            op = ops[rec["state"]]
            for region, (pop_fr_bs, n_reg) in rec["regions"].items():
                early_fr = np.nanmean(pop_fr_bs[:, e_idx], axis=1)
                late_fr  = np.nanmean(pop_fr_bs[:, l_idx], axis=1)

                for ti in range(n_tr):
                    per_trial_rows.append(dict(
                        subject=subject, experiment=experiment, probe=probe_name,
                        subject_expt_probe=sep,
                        region=region, stimulus=rec["stim"], state=rec["state"],
                        trial_idx=int(ti), trial_time=float(rec["trials"][ti]),
                        n_units_region=n_reg,
                        n_units_pool=rec["n_units"],
                        n_offs_total=int(n_offs[ti]),
                        has_truncating_off=bool(has_off[ti]),
                        first_off_onset_ms=(float(onset_ms[ti])
                                            if not np.isnan(onset_ms[ti]) else np.nan),
                        early_fr=float(early_fr[ti]),
                        late_fr=float(late_fr[ti]),
                        detector=DETECTOR,
                        base_af=float(base_af[ti]),
                        operating_point=(float(op) if op is not None else np.nan),
                    ))

                for grp_name, mask in [("has_off", has_off), ("no_off", ~has_off)]:
                    if mask.sum() < MIN_TRIALS_PER_GRP: continue
                    mn = np.nanmean(pop_fr_bs[mask], axis=0)
                    row = dict(subject=subject, experiment=experiment,
                               probe=probe_name, subject_expt_probe=sep,
                               region=region, stimulus=rec["stim"], state=rec["state"],
                               group=grp_name, n_trials=int(mask.sum()),
                               n_units_region=n_reg,
                               n_units_pool=rec["n_units"], detector=DETECTOR)
                    for k, v in enumerate(mn): row[f"t_{k}"] = float(v)
                    tc_rows.append(row)

        del recs
        gc.collect()

        if per_trial_rows:
            pd.DataFrame(per_trial_rows).to_parquet(
                SHARD_TRIAL / f"{sep}.parquet", compression="zstd", index=False)
        if tc_rows:
            pd.DataFrame(tc_rows).to_parquet(
                SHARD_TC / f"{sep}.parquet", compression="zstd", index=False)
        if per_off_rows:
            # Fail loudly if an arm reports nothing pre-stimulus: that is not a quirk,
            # it is a trial-assignment bug (see OOThreshold.detect).
            _on = np.array([r["onset_ms"] for r in per_off_rows])
            if len(_on) > 200 and (_on < 0).sum() == 0:
                raise RuntimeError(
                    f"{sep}: {len(_on)} OFFs, none before the stimulus "
                    f"(onsets {_on.min():.1f}..{_on.max():.1f} ms) -- "
                    f"detector {DETECTOR} is dropping pre-stimulus OFFs")
            pd.DataFrame(per_off_rows).to_parquet(
                SHARD_OFF / f"{sep}.parquet", compression="zstd", index=False)
        if not per_trial_rows:
            _mark(fname)

        n_done += 1
        elapsed = time.time() - t0
        eta = elapsed / max(n_done, 1) * (len(remaining) - n_done)
        diag = ""
        if skip_units:  diag += f" skip-units={skip_units}"
        if skip_trials: diag += f" skip-trials={skip_trials}"
        if skip_nan:    diag += f" skip-nan={skip_nan}"
        print(f"  ✓ {len(per_trial_rows)} trial rows, {len(per_off_rows)} OFFs, "
              f"{len(tc_rows)} time courses"
              f"{(' ('+diag.strip()+')') if diag else ''} "
              f"| elapsed {elapsed/60:.1f}m, ETA {eta/60:.1f}m")
        del df; gc.collect()

    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback; traceback.print_exc()
        gc.collect(); continue

print(f"\nDONE — {n_done} probes processed")
print(f"  {OUT_TRIAL}\n  {OUT_TC}\n  {OUT_TGRID}")