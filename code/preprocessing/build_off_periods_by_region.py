# %% ═══════════════ PER-REGION OFF periods, one row per detected OFF ═══════════
"""
Rebuilds <revision>/all_animals_off_periods.parquet -- the PER-REGION OFF table that
fig S22 (code/figures/figS22_cortical_spread_off_strata.py, the `PER` input) reads and
that had no producer on disk.

RELATIONSHIP TO build_off_strata.py
-----------------------------------
That script is NOT the producer of this table and is deliberately left alone here.
Three things differ, and all three were established by reproducing the surviving file
rather than assumed:

  1. UNIT OF DETECTION. build_off_strata detects on the POOLED cortical population of
     ONE PROBE. This table detects on ONE REGION, with that region's units POOLED
     ACROSS EVERY PROBE OF THE SESSION (Arvid day1 has SSp on imec1+imec4+imec5 and the
     table carries a single SSp series per trial, which only the pooled signal
     reproduces). Hence the key is `sess`, not subject_expt_probe.

  2. THE SIGNAL. build_off_strata thresholds the FRACTION OF UNITS above
     ACTIVE_FR_THRESH_HZ. This table thresholds the region's MEAN FIRING RATE
     normalised by its own pre-stimulus mean -- a continuous quantity. The surviving
     file settles it: its `depth` column takes values like 1.75e-06 and 0.000137, which
     no fraction-of-N-units statistic can produce (those are multiples of 1/N, or of
     1/(N*smoothing window)). `depth` is reproduced EXACTLY (1e-9, 100% of 1157 Arvid
     day1 events) by min(mean_fr / mean_fr_in[-0.2, 0)) over the run, and by nothing
     else in a grid over {baseline windows} x {mean, median} x {boxcar 1,2,3,5}.

  3. THE RULE. Not one threshold but two, with hysteresis: an OFF STARTS at the first
     bin below OFF_START_FRAC and RUNS FORWARD while below OFF_CONTINUE_FRAC. Fitting
     one threshold cannot reproduce the table -- 45% of the events whose onset matched
     had the wrong duration, always because the surviving event ran on through bins
     above 0.4. The continuation threshold is bracketed to (0.5843, 0.6255) by the Arvid
     day1 events alone, and 0.6 reproduces 1157/1157 of them exactly. There is no
     gap-bridging and no smoothing; hysteresis does that job.

The detector is DELIBERATELY NOT imported from build_off_strata: nothing in it is
shared (different signal, different rule), and importing it would run that module's
top-level path/env setup as a side effect.

VINTAGE. The surviving file is dated 2026-08-27, before the 2026-09-02 stimulus-time
correction, and before Rambo was dropped from psths/ on 2026-09-15. So:
  * 38 of its 42 sessions have trial_time values that have since moved 1.6-37 ms, and a
    key merge against them mostly misses. That is the data moving, not the recipe.
    Sessions that did not move, and so can validate the recipe exactly:
    ANPIX33-Arvid_discoflow-day1, ANPIX44-Bert_discoflow-day2,
    ANPIX38-Marcus_discoflow-day1, ANPIX46-Goudacris_discoflow-day1.
  * ANPIX49-Rambo_discoflow-day1 is in the old file and cannot be rebuilt.
  * Lucius day1 and Ernie day1 were scored afterwards and are in psths/ but not in the
    old file, so a rebuild is a superset by two sessions under the default cohort.

REGIONS. The old file carries 10 cortical areas INCLUDING VISl, which regions.py
CORTEX_BASES excludes, and excluding VISrl, which has one unit in the whole cohort.
There is no minimum-unit rule to find: regions contributing a SINGLE unit are in the
table (Julius VISpm, Joker SSp, ...). So the area set is CORTEX_BASES + VISl, below.

Outputs (never into an existing path):
  <REVISION_OUT>/off_periods_by_region/
      shards/probe_signal/<subject_expt_probe>.parquet   stage 1, per probe
      shards/session_off/<sess>.parquet                  stage 2, per session
      all_animals_off_periods_rebuilt.parquet            stage 3, assembled
      run_manifest.json

Run (stage 1 is the long one; stage 2+3 take seconds):
    OMP_NUM_THREADS=4 nice -n 10 python code/preprocessing/build_off_periods_by_region.py
    DISCO_OFFREG_ASSEMBLE=1    python code/preprocessing/build_off_periods_by_region.py
Workers: DISCO_OFFREG_SHARD="i/N" takes every Nth probe file; shards are disjoint and
each worker writes only its own files, so there is no locking and no IPC.
Smoke:  DISCO_OFFREG_ONLY=ANPIX33-Arvid_discoflow-day1 ...
"""
import os, gc, glob, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # put code/ on sys.path
import config as _cfg                                          # noqa: E402
import cohort as _cohort                                       # noqa: E402
from regions import CORTEX_BASES                               # noqa: E402

# ── Paths ─────────────────────────────────────────────────────────────────────
# PSTH_DIR, not PSTH_SIBLINGS: SIBLINGS is pinned to the raw tree on purpose, so
# reading per-trial data from it would silently produce a RAW build under
# DISCO_ARTIFACT=masked.
PSTH_DIR = _cfg.PSTH_DIR
KR_GLOB  = str(PSTH_DIR / "*_perCL_trials.parquet")

# COHORT IS PART OF THE IDENTITY of both the shards and the table. Without it, a
# `published` run writes "not in cohort, skip" markers that a later `extended` run reads
# as completed work and silently skips those probes -- and the manifest then records a
# cohort the file does not have. The same bug, in the same shape, bit the responder
# timecourse producer today via DISCO_VARIANT. Cohort leaks BOTH ways, so it is tagged
# rather than merely recorded.
_COH = os.environ.get("DISCO_COHORT", "extended").strip() or "extended"
_CTAG = "" if _COH == "extended" else f"_{_COH}"

OUT_DIR = Path(os.environ.get("DISCO_OFFREG_OUT",
                              _cfg.REVISION_OUT / "off_periods_by_region"))
SHARD_SIG = OUT_DIR / f"shards{_CTAG}" / "probe_signal"
SHARD_OFF = OUT_DIR / f"shards{_CTAG}" / "session_off"
EMPTY_DIR = OUT_DIR / f"shards{_CTAG}" / "_empty"
for _d in (SHARD_SIG, SHARD_OFF, EMPTY_DIR):
    _d.mkdir(parents=True, exist_ok=True)
OUT_TABLE = OUT_DIR / f"all_animals_off_periods_rebuilt{_CTAG}.parquet"

# ── Config — every constant below is pinned by the reproduction, see docstring ─
BIN_SIZE      = 0.005
BASE_WIN      = (-0.20, 0.00)      # pre-stimulus normaliser: MEAN over these bins
DETECT_WIN    = (0.00, 0.40)       # detection is post-stimulus only: 80 bins
OFF_START_FRAC    = 0.40           # an OFF STARTS below this fraction of baseline
OFF_CONTINUE_FRAC = 0.60           # ...and RUNS ON while below this one
MIN_OFF_BINS  = 8                  # 40 ms, the observed duration floor
EVOKED_MIN_MS = 50.0               # `evoked` = onset at or after this
STATES        = ["N"]              # the table is NREM only

# CORTEX_BASES excludes VISl ("matching off_stratified.py"); this table does not.
CORTEX_AREAS = sorted(set(CORTEX_BASES) | {"VISl"})

USECOLS = ["trial_time", "cluster_ids", "bin_time", "state", "stimulus",
           "fr_hz", "region_base"]

ONLY  = os.environ.get("DISCO_OFFREG_ONLY")          # substring filter, smoke runs
_SH   = os.environ.get("DISCO_OFFREG_SHARD")
SHARD_I, SHARD_N = (int(x) for x in _SH.split("/")) if _SH else (0, 1)


# ── Detector ──────────────────────────────────────────────────────────────────
def hysteresis_runs(x, t_start, t_continue, min_bins):
    """[(start, end)) runs: enter below `t_start`, continue while below `t_continue`.

    Forward growth only. Bins before the first sub-`t_start` bin are NOT absorbed even
    when they are below `t_continue` -- verified against the surviving file, where an
    onset bin of 0.3839 is preceded by 0.4575 and the event still starts at 0.3839.
    NaN compares False, so a bin with no data ends a run rather than extending it.
    """
    out, i, n = [], 0, len(x)
    while i < n:
        if not (x[i] < t_start):
            i += 1
            continue
        j = i
        while j < n and x[j] < t_continue:
            j += 1
        if (j - i) >= min_bins:
            out.append((i, j))
        i = max(j, i + 1)
    return out


def _sep_of(fname):
    return fname.replace("_perCL_trials.parquet", "")


def _mark_empty(sep):
    (EMPTY_DIR / f"{sep}.marker").touch()


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2+3 — assemble. Pooling across probes happens HERE, which is why stage 1
# can shard per probe at all: a probe only ever contributes a partial sum.
# ══════════════════════════════════════════════════════════════════════════════
def assemble():
    sig_files = sorted(SHARD_SIG.glob("*.parquet"))
    if not sig_files:
        raise SystemExit(f"no stage-1 shards in {SHARD_SIG}")
    by_sess = {}
    for f in sig_files:
        by_sess.setdefault(f.stem.rsplit("_", 1)[0], []).append(f)
    print(f"stage 2: {len(sig_files)} probe shards -> {len(by_sess)} sessions")

    for si, (sess, files) in enumerate(sorted(by_sess.items())):
        out_f = SHARD_OFF / f"{sess}.parquet"
        if out_f.exists():
            continue
        animal = sess.split("_", 1)[0].split("-", 1)[-1]
        d = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
        # Pool this region's units across every probe of the session: summing n and
        # sfr and dividing once is the mean over the union of units.
        d = (d.groupby(["region", "stimulus", "trial_time", "bin_key"], observed=True)
               .agg(n=("n", "sum"), sfr=("sfr", "sum"), bin_time=("bin_time", "first"))
               .reset_index())

        keys = np.sort(d["bin_key"].unique())
        bt   = (d.drop_duplicates("bin_key").set_index("bin_key")["bin_time"]
                 .reindex(keys).to_numpy())
        base_m = (bt >= BASE_WIN[0]) & (bt < BASE_WIN[1])
        win_i  = np.where((bt >= DETECT_WIN[0]) & (bt < DETECT_WIN[1]))[0]
        if not base_m.any() or not len(win_i):
            out_f.touch(); continue
        t_win = bt[win_i]
        rows = []
        for (region, stim), g in d.groupby(["region", "stimulus"], observed=True):
            trials = np.sort(g["trial_time"].unique())
            ti = np.searchsorted(trials, g["trial_time"].to_numpy())
            bi = np.searchsorted(keys,   g["bin_key"].to_numpy())
            N = np.zeros((len(trials), len(keys)))
            F = np.zeros((len(trials), len(keys)))
            N[ti, bi] = g["n"].to_numpy()
            F[ti, bi] = g["sfr"].to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                R = np.where(N > 0, F / N, np.nan)
            base = np.nanmean(R[:, base_m], axis=1)
            for k, tt in enumerate(trials):
                b = base[k]
                if not np.isfinite(b) or b <= 0:
                    continue
                x = R[k, win_i] / b
                for (s, e) in hysteresis_runs(x, OFF_START_FRAC,
                                              OFF_CONTINUE_FRAC, MIN_OFF_BINS):
                    on_ms  = float(t_win[s] * 1000.0)
                    off_ms = float((t_win[e] if e < len(t_win)
                                    else t_win[-1] + BIN_SIZE) * 1000.0)
                    rows.append((sess, str(region), str(stim), float(tt), on_ms, off_ms,
                                 int(round(off_ms - on_ms)), float(np.nanmin(x[s:e])),
                                 animal, bool(on_ms >= EVOKED_MIN_MS)))
        if rows:
            pd.DataFrame(rows, columns=["sess", "region", "stimulus", "trial_time",
                                        "onset_ms", "offset_ms", "duration_ms",
                                        "depth", "animal", "evoked"]
                         ).to_parquet(out_f, compression="zstd", index=False)
        else:
            out_f.touch()
        print(f"  [{si+1}/{len(by_sess)}] {sess}: {len(rows)} OFFs", flush=True)
        del d; gc.collect()

    parts = [pd.read_parquet(f) for f in sorted(SHARD_OFF.glob("*.parquet"))
             if f.stat().st_size > 0]
    allo = (pd.concat(parts, ignore_index=True)
              .sort_values(["sess", "region", "stimulus", "trial_time", "onset_ms"])
              .reset_index(drop=True))
    allo["duration_ms"] = allo["duration_ms"].astype("int64")
    allo.to_parquet(OUT_TABLE, index=False)
    (OUT_DIR / "run_manifest.json").write_text(json.dumps(dict(
        assembled=time.strftime("%Y-%m-%d %H:%M:%S"),
        artifact=_cfg.ARTIFACT, cohort=os.environ.get("DISCO_COHORT", "extended"),
        psth_dir=str(PSTH_DIR), n_rows=int(len(allo)),
        n_sessions=int(allo.sess.nunique()), n_animals=int(allo.animal.nunique()),
        config=dict(base_win=list(BASE_WIN), detect_win=list(DETECT_WIN),
                    off_start_frac=OFF_START_FRAC,
                    off_continue_frac=OFF_CONTINUE_FRAC,
                    min_off_bins=MIN_OFF_BINS, evoked_min_ms=EVOKED_MIN_MS,
                    states=STATES, cortex_areas=CORTEX_AREAS),
    ), indent=2))
    print(f"\n{len(allo):,} rows | {allo.sess.nunique()} sessions | "
          f"{allo.animal.nunique()} animals -> {OUT_TABLE}")


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — per-probe region signal. One shard per probe, skipped if it exists.
# ══════════════════════════════════════════════════════════════════════════════
def stage1():
    files = sorted(glob.glob(KR_GLOB))
    if ONLY:
        files = [f for f in files if ONLY in Path(f).name]
        print(f"DISCO_OFFREG_ONLY={ONLY!r} -> {len(files)} file(s)")
    files = files[SHARD_I::SHARD_N]
    done = {f.stem for f in SHARD_SIG.glob("*.parquet")} | \
           {f.stem for f in EMPTY_DIR.glob("*.marker")}
    todo = [f for f in files if _sep_of(Path(f).name) not in done]
    print(f"PSTH_DIR = {PSTH_DIR}")
    print(f"Files: {len(files)} | {len(files)-len(todo)} done | {len(todo)} to do")

    t0, n_done = time.time(), 0
    for fi, fpath in enumerate(todo):
        sep = _sep_of(Path(fpath).name)
        print(f"\n[{fi+1}/{len(todo)}] {sep}  ({time.strftime('%H:%M:%S')})", flush=True)
        try:
            if not _cohort.in_cohort(sep):
                print(f"  not in cohort (DISCO_COHORT="
                      f"{os.environ.get('DISCO_COHORT','extended')}), skip")
                _mark_empty(sep); continue
            # Row-level pushdown: only NREM and only the 120 bins that are used.
            df = pq.read_table(fpath, columns=USECOLS, filters=[
                ("state", "in", STATES),
                ("bin_time", ">=", BASE_WIN[0]),
                ("bin_time", "<",  DETECT_WIN[1]),
            ]).to_pandas()
            if df.empty:
                print("  no NREM rows, skip"); _mark_empty(sep); continue
            df["stimulus"]    = df["stimulus"].astype(str).str.strip().str.lower()
            df["region_base"] = df["region_base"].astype(str).str.strip()
            # psths/ carries RAW stimulus labels: the FAST_ISI animals' 2.087 s train
            # is labelled "click" there and must not pool with the real click.
            if _cohort.split_probe_key(sep)[0] in _cohort.FAST_ISI:
                df["stimulus"] = df["stimulus"].map(
                    lambda s: _cohort.STIMULUS_RENAMES.get(s, s))
                print("  FAST_ISI animal: stimulus labels relabelled")
            df = df[df["region_base"].isin(CORTEX_AREAS)]
            if df.empty:
                print("  no cortical units, skip"); _mark_empty(sep); continue
            # Integer bin key, so pooling across probes cannot be broken by a 1e-16
            # float difference in bin_time. bin_time itself is carried through and is
            # what onset/offset are reported from.
            df["bin_key"] = np.round(df["bin_time"].to_numpy() / BIN_SIZE
                                     - 0.5).astype(np.int32)
            out = (df.groupby(["region_base", "stimulus", "trial_time", "bin_key"],
                              observed=True)
                     # count() not size(): pandas sum() SKIPS NaN while size() counts it, so a NaN
                     # fr_hz would deflate the pooled region rate by inflating its denominator.
                     .agg(n=("fr_hz", "count"), sfr=("fr_hz", "sum"),
                          bin_time=("bin_time", "first"))
                     .reset_index()
                     .rename(columns={"region_base": "region"}))
            out["n"] = out["n"].astype(np.int32)
            out.to_parquet(SHARD_SIG / f"{sep}.parquet",
                           compression="zstd", index=False)
            n_done += 1
            el = time.time() - t0
            print(f"  ✓ {len(out):,} region-bin rows, "
                  f"{out.region.nunique()} areas | elapsed {el/60:.1f}m, "
                  f"ETA {el/max(n_done,1)*(len(todo)-n_done)/60:.1f}m", flush=True)
            del df, out; gc.collect()
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback; traceback.print_exc()
            gc.collect(); continue
    print(f"\nSTAGE 1 DONE — {n_done} probes -> {SHARD_SIG}")


if __name__ == "__main__":
    if os.environ.get("DISCO_OFFREG_ASSEMBLE"):
        assemble()
    else:
        stage1()
