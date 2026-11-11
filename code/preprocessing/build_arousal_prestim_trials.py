#!/usr/bin/env python
"""Per-trial pre-stimulus and evoked population rate on REM trials, by probe x region.

RECOVERED PRODUCER for <revision>/outputs/rebuttal_cache/arousal_from_r_trials.parquet,
which was written from an inline session heredoc on 2026-08-24 and had no script on
disk. That orphan underpins three published things -- table S14 and fig S28 (via
stage_arousal_prestim_for_r.py), and model M6 of table S11 / fig 5 (via
build_fig5_for_r.py) -- and it is read from the PINNED RAW tree, so without a producer
even a masked build of S13/S27 is raw-derived at the root.

THE RECIPE, reverse-engineered from the stored values and validated against them rather
than assumed (see REPRODUCTION below for what discriminated each choice):

    pre_pop  mean fr_hz over bin centres in [-1.00, -0.05)  = 190 bins @ 5 ms,
             pooled over every unit of that region on that trial
    evk_inc  mean fr_hz over bin centres in [0.00, 0.20)    = 40 bins @ 5 ms,
             same pooling, MINUS pre_pop  -- an evoked INCREASE over the same
             pre-stimulus window, not over a separate short baseline
    n_units  number of distinct cluster_ids of that region with data on that trial
    cortex   region is one of the ten isocortical areas fig S28 panels B/C show

GRAIN. One row per (probe, region_base, stimulus, trial). Rows are NOT collapsed across
probes: fig S28 and build_fig5_for_r do that themselves (and must -- an animal with six
probes in a region would otherwise carry the comparison six times).

NO MINIMUM UNIT COUNT and NO REGION EXCLUSIONS. The oracle holds n_units == 1 rows and
keeps `root`, `fiber tracts` and AT; downstream consumers drop what they do not want
(stage_arousal_prestim_for_r drops EXCLUDE_REGIONS_ALWAYS, figS28 filters to CTX). That
is deliberate -- filtering here would silently change a published n.

ONE PROBE FILTER, and it is a real one: a probe contributes only if it carries at least
one `Arousal from R` trial. Verified against the oracle, not assumed -- of the 155
probes that were both in the pre-correction tree and in the Feb-2026
per_probe_trial_level/ inventory, oracle membership equals (n arousal trials > 0) with
zero exceptions in either direction, and 56 probes with REM trials but no arousal are
excluded. It is also the substantively right rule: an arousal-free probe would add
`asleep` rows with no `arousal` counterpart and tilt a within-probe comparison. Set
AP_ALL_REM=1 to keep every REM probe instead.

ARTIFACT, and this is MEASURED, not argued. Built twice over Bert day2, raw and masked:
  pre_pop  BIT-IDENTICAL, max|d| exactly 0.0 over all 1,365 rows. The mask edits
           [0.1975, 0.3425] s, entirely post-stimulus, and cannot reach [-1, -0.05).
           So stage_arousal_prestim_for_r.py reading this family of files from the RAW
           tree is harmless for table S14 / fig S28 / model M6, which take only pre_pop.
  evk_inc  NOT invariant: 642 of 1,365 rows change, max|d| 0.71 Hz -- 91% of click rows,
           92% of puff rows, 0% of flash. Exactly the solenoid-driven stimuli, and
           exactly one masked bin (centre 0.1975) out of the window's 40.
The script therefore follows DISCO_ARTIFACT (PSTH_DIR / REVISION_OUT, never
PSTH_SIBLINGS / SHARED_REVISION_OUT, which are pinned raw) and the masked build lands in
its own folder. No consumer currently reads evk_inc; it is emitted because the oracle
has it, and anyone who starts reading it must respect DISCO_ARTIFACT.

COHORT is in the shard AND the output filename. A cohort that is not in the filename
leaks between runs and the manifest then records a cohort the file does not have.

HOW EACH DEFINITION WAS PINNED DOWN (measured, not assumed -- the equivalent guess has
been wrong before). All on ANPIX44-Bert_discoflow-day2_imec0, 351 oracle rows:
  * windows: exhaustive grid over every 5 ms-aligned (lo, hi). [-1.00, -0.05) reproduces
    pre_pop to max|d| 4.9e-7; the RUNNER-UP window is off by 0.12 Hz, i.e. five orders
    of magnitude worse, so the window is pinned, not fitted. [0.00, 0.20) does the same
    for evk_inc at 4.4e-7 against a runner-up of 0.47 Hz.
  * evk_inc is a DIFFERENCE from that same pre window, not the raw evoked mean (off by
    14.4 Hz) and not a ratio (off by 9.5).
  * n_units counts ALL units of the region on that trial (match 1.000), not units that
    actually fired (match 0.103).
  * aggregation ORDER is NOT discriminable and does not matter: the per-probe parquet is
    a full unit x trial x bin grid (checked), so pool-all-cells, units-first and
    bins-first agree to the last bit. Pooling is used.
  * `cortex` is a pure function of region. It equals "region is one of these ten" and,
    on this data, equally "region is under Isocortex in the Allen hierarchy" -- the only
    isocortical labels present are these ten, so the two cannot be told apart here. It
    is NOT regions.CORTEX_SET, which drops VISl and adds AUD/SSs.

REPRODUCTION (--validate below). Against the oracle on the two sessions whose trial
times did NOT move in the 2026-09-02 stimulus-time correction:
  ANPIX44-Bert_discoflow-day2      1,365 vs 1,365 rows, 1,365 matched, 0 only-in-mine,
                                   0 only-in-oracle; n_units / state / cortex exact
                                   1.000000; pre_pop max|d| 2.3e-6, evk_inc max|d| 6.4e-6
  ANPIX46-Goudacris_discoflow-day1 3,686 vs 3,686, all matched, 0 / 0; exact columns
                                   1.000000; pre_pop 98.7% within 1e-5, max|d| 1.4e-2 --
                                   that tail is the 5 microsecond trial-time shift moving
                                   individual spikes across a 5 ms bin edge, not recipe.
On any other session a value mismatch is VINTAGE, not recipe. ANPIX30-Krapotkin_
discoflow-day1 (times moved up to 3.9 ms) still matches every oracle row once times are
paired, with n_units / state / cortex exact, but pre_pop drifts by a median 0.21%
(p95 1.3%, max 24%).

The oracle's probe inventory is ALSO vintage. Its 80 probes are exactly
    (probes listed in /disco-per-cl/per_probe_trial_level/, a Feb-2026 snapshot of 158)
    AND (probes present in the pre-correction tree psths/psths_beforestimtimescorr/,
         182 *_perCL_kr.csv files)
    AND (carries at least one Arousal-from-R trial)
with no exceptions. The current psths/ tree holds 218 probes, 112 of them with a REM
arousal, so a rerun legitimately covers more -- 9 probes that the Feb inventory simply
predated (Madoc d2 x6, Krapotkin d1 imec5, Krapotkin d2 imec0, Cilian d1 imec3) and 23
added after (Lucius d1, Ernie d1, and the three FAST_ISI animals, which cohort=standard
drops again). That is an INVENTORY difference, not a recipe difference, and --validate
reports it separately as only-in-mine.

Run:
    python code/preprocessing/build_arousal_prestim_trials.py                 # all probes
    AP_PROBES=ANPIX44-Bert_discoflow-day2 python ... build_arousal_prestim_trials.py
    python code/preprocessing/build_arousal_prestim_trials.py --validate      # vs oracle
Env: AP_PROBES (comma list of probe-key substrings), N_WORKERS (default 6),
     AP_FORCE=1 (rebuild shards even when present).
"""
import os
import sys
import glob
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # put code/ on path
import config as _cfg
import cohort as _cohort

# PSTH_DIR and REVISION_OUT, never PSTH_SIBLINGS / SHARED_REVISION_OUT -- those are
# pinned to the raw tree and would give a silent raw build under DISCO_ARTIFACT=masked.
PSTH_DIR = Path(_cfg.PSTH_DIR)
OUT_ROOT = Path(_cfg.REVISION_OUT)

STATES   = ["R", "Arousal from R"]
PRE_WIN  = (-1.00, -0.05)
EVK_WIN  = (0.00, 0.20)

# the ten cortical areas fig S28 panels B and C show, in the figure's own order. This is
# the oracle's `cortex` flag exactly. Numerically indistinguishable, on this data, from
# "under Isocortex in the Allen hierarchy" -- the only isocortical labels present ARE
# these ten -- but it is NOT regions.CORTEX_SET, which excludes VISl and adds AUD/SSs.
CTX = ["VISp", "VISl", "VISam", "VISa", "VISpm", "SSp", "MOp", "MOs", "ACA", "RSP"]
CORTEX = set(CTX)

COHORT    = _cohort.COHORT

N_WORKERS = int(os.environ.get("N_WORKERS", "6"))
FORCE     = os.environ.get("AP_FORCE", "").strip().lower() in ("1", "true", "yes")
ALL_REM   = os.environ.get("AP_ALL_REM", "").strip().lower() in ("1", "true", "yes")
PROBE_PAT = [s.strip() for s in os.environ.get("AP_PROBES", "").split(",") if s.strip()]

# COHORT goes in the shard dir AND the output name: a cohort that is not in the filename
# leaks between runs and the manifest then records a cohort the file does not have.
# AP_PROBES adds `__partial`, so a validation build can never be mistaken for the real
# product; the shard dir is shared, so a later full run just fills in the gaps.
TAG       = f"{COHORT}" + ("__partial" if PROBE_PAT else "")
OUT_DIR   = OUT_ROOT / f"arousal_prestim_trials_{COHORT}_shards"
OUT_PATH  = OUT_ROOT / f"arousal_prestim_trials_{TAG}.parquet"
MANIFEST  = OUT_ROOT / f"arousal_prestim_trials_{TAG}.manifest.json"

COLS = ["trial_time", "cluster_ids", "bin_time", "fr_hz", "state", "stimulus",
        "region_base", "subject_expt_probe"]
GK   = ["region_base", "stimulus", "trial_time"]

ORACLE = (Path(_cfg.SHARED_REVISION_OUT) / "rebuttal_cache" /
          "arousal_from_r_trials.parquet")


def log(m):
    print(m, flush=True)


def probe_files():
    """Per-probe trial parquets of the selected cohort, optionally narrowed by AP_PROBES."""
    files = sorted(glob.glob(str(PSTH_DIR / "*_perCL_trials.parquet")))
    out = []
    for f in files:
        probe = os.path.basename(f).replace("_perCL_trials.parquet", "")
        if not _cohort.in_cohort(probe):
            continue
        if PROBE_PAT and not any(p in probe for p in PROBE_PAT):
            continue
        out.append(f)
    return out


def one_probe(path):
    probe = os.path.basename(path).replace("_perCL_trials.parquet", "")
    shard = OUT_DIR / f"{probe}.parquet"
    if shard.exists() and not FORCE:
        return probe, -1
    try:
        d = pd.read_parquet(path, columns=COLS, filters=[
            ("state", "in", STATES),
            ("bin_time", ">=", PRE_WIN[0]), ("bin_time", "<", EVK_WIN[1])])
    except Exception as e:                       # noqa: BLE001 - report and carry on
        log(f"  SKIP {probe}: {e}")
        return probe, 0
    for c in ("state", "stimulus", "region_base", "subject_expt_probe"):
        d[c] = d[c].astype(str)
    # the one probe filter -- see the docstring; AP_ALL_REM=1 keeps every REM probe
    if d.empty or (not ALL_REM and not (d.state == "Arousal from R").any()):
        shard.parent.mkdir(parents=True, exist_ok=True)
        _empty().to_parquet(shard, index=False)
        return probe, 0

    # psths/ carries the RAW stimulus labels; psth_cache is relabelled at build time.
    # No-op outside the FAST_ISI animals, which no cohort but `extended` keeps anyway.
    d = _cfg.relabel_stimuli(d, session_col="subject_expt_probe", stim_col="stimulus")
    d["bin_time"] = np.round(d.bin_time.to_numpy(float), 6)

    pre = d[(d.bin_time >= PRE_WIN[0]) & (d.bin_time < PRE_WIN[1])]
    evk = d[(d.bin_time >= EVK_WIN[0]) & (d.bin_time < EVK_WIN[1])]
    # pandas .mean() is nan-aware, which np.mean is not: a masked tree may hold NaN in
    # the artifact bins and a bare mean would return NaN for the whole evoked window.
    g_pre = pre.groupby(GK, observed=True)
    t = pd.DataFrame({
        "pre_pop": g_pre.fr_hz.mean(),
        "n_units": g_pre.cluster_ids.nunique(),
        "state":   g_pre.state.first(),
    })
    t["evk"] = evk.groupby(GK, observed=True).fr_hz.mean()
    t = t.reset_index().rename(columns={"region_base": "region", "stimulus": "stim"})
    t["evk_inc"] = t.evk - t.pre_pop
    t["sep"] = probe
    t["cortex"] = t.region.isin(CORTEX)
    t["n_units"] = t.n_units.astype("int64")
    out = t[["sep", "region", "stim", "state", "trial_time",
             "pre_pop", "evk_inc", "n_units", "cortex"]]
    shard.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(shard, index=False)
    return probe, len(out)


def _empty():
    return pd.DataFrame({
        "sep": pd.Series(dtype=str), "region": pd.Series(dtype=str),
        "stim": pd.Series(dtype=str), "state": pd.Series(dtype=str),
        "trial_time": pd.Series(dtype=float), "pre_pop": pd.Series(dtype=float),
        "evk_inc": pd.Series(dtype=float), "n_units": pd.Series(dtype="int64"),
        "cortex": pd.Series(dtype=bool)})


def build():
    files = probe_files()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log(_cfg.describe())
    log(f"{len(files)} probes in cohort={COHORT} -> {OUT_DIR}")
    t0 = time.time()
    if N_WORKERS > 1 and len(files) > 1:
        with Pool(N_WORKERS) as p:
            res = p.map(one_probe, files)
    else:
        res = [one_probe(f) for f in files]
    built = sum(1 for _, n in res if n >= 0)
    log(f"  {built} probes built, {len(res) - built} reused  ({(time.time()-t0)/60:.1f} min)")

    shards = sorted(OUT_DIR.glob("*.parquet"))
    df = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True)
    df = df.sort_values(["sep", "region", "stim", "trial_time"]).reset_index(drop=True)
    df.to_parquet(OUT_PATH, index=False)
    n_probe, n_subj = _cfg.cohort_counts(df, session_col="sep")
    log(f"wrote {OUT_PATH}  {len(df):,} rows | {n_probe} probes | {n_subj} animals")
    MANIFEST.write_text(json.dumps({
        "artifact": _cfg.ARTIFACT, "variant": _cfg.VARIANT, "cohort": COHORT,
        "partial": bool(PROBE_PAT), "probe_filter": PROBE_PAT,
        "psth_dir": str(PSTH_DIR), "out": str(OUT_PATH),
        "states": STATES, "pre_win_s": list(PRE_WIN), "evk_win_s": list(EVK_WIN),
        "cortex_set": CTX, "n_rows": int(len(df)),
        "n_probes": int(df.sep.nunique()),
        "n_animals": int(df.sep.str.split("_discoflow").str[0].nunique()),
        "reproduces": "revision/outputs/rebuttal_cache/arousal_from_r_trials.parquet",
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))
    return df


# ── validation against the orphan ────────────────────────────────────────────
VINTAGE_SAFE = ["ANPIX44-Bert_discoflow-day2", "ANPIX46-Goudacris_discoflow-day1"]


def _pair_trial_times(mine_t, ora_t, tol):
    """Map each oracle trial_time to the nearest trial_time in this build, within `tol`.

    The oracle predates the 2026-09-02 stimulus-time correction, so on most sessions its
    trial_time moved by 1.6-37 ms. Pairing on the nearest time within an explicit
    tolerance separates that VINTAGE shift from a genuine missing/invented trial: a trial
    that pairs is the same trial under a new timestamp, a trial that does not pair is a
    real difference. Rounding the key instead silently fails whenever a shift straddles a
    rounding boundary, which is what a round(4) join did here for 38 Goudacris rows.
    """
    mt = np.sort(np.unique(mine_t)); ot = np.sort(np.unique(ora_t))
    if len(mt) == 0 or len(ot) == 0:
        return {}, np.array([])
    i = np.searchsorted(mt, ot)
    lo = np.clip(i - 1, 0, len(mt) - 1); hi = np.clip(i, 0, len(mt) - 1)
    pick = np.where(np.abs(mt[lo] - ot) <= np.abs(mt[hi] - ot), lo, hi)
    d = np.abs(mt[pick] - ot)
    ok = d <= tol
    return dict(zip(ot[ok], mt[pick][ok])), d


def validate(sessions=None, tol=1e-5, time_tol=0.05):
    """OUTER join against the oracle, both directions counted.

    An inner join would hide every row invented here and every row missed, and a match
    rate computed after one is meaningless. Trial times are paired to the nearest within
    `time_tol` first (see _pair_trial_times) so a vintage timestamp shift is reported as
    a shift, not as two unmatched rows.
    """
    sessions = sessions or VINTAGE_SAFE
    # NEVER build from here. --validate used to fall through to build() when the output
    # was missing, which turns a validation into an unannounced full-cohort run.
    src = OUT_PATH if OUT_PATH.exists() else OUT_PATH.with_name(
        f"arousal_prestim_trials_{COHORT}__partial.parquet")
    if not src.exists():
        raise SystemExit(
            f"no build to validate at {OUT_PATH} (nor its __partial sibling).\n"
            "  Build the sessions you want first, e.g.\n"
            '    AP_PROBES="ANPIX44-Bert_discoflow-day2,ANPIX46-Goudacris_discoflow-day1" \\\n'
            "      python code/preprocessing/build_arousal_prestim_trials.py")
    print(f"validating {src.name}")
    mine = pd.read_parquet(src)
    ora = pd.read_parquet(ORACLE)
    for c in ("sep", "region", "stim", "state"):
        ora[c] = ora[c].astype(str)
        mine[c] = mine[c].astype(str)
    K = ["sep", "region", "stim", "tkey"]
    for sess in sessions:
        a = mine[mine.sep.str.startswith(sess)].copy()
        b = ora[ora.sep.str.startswith(sess)].copy()
        a["tkey"] = a.trial_time
        shifts = []
        tk = np.full(len(b), np.nan)
        for sep in b.sep.unique():
            mb = b.sep.values == sep
            mp, d = _pair_trial_times(a.loc[a.sep == sep, "trial_time"].values,
                                      b.loc[mb, "trial_time"].values, time_tol)
            tk[mb] = [mp.get(t, np.nan) for t in b.loc[mb, "trial_time"].values]
            shifts.append(d)
        b["tkey"] = tk
        sh = np.concatenate(shifts) if shifts else np.array([])
        unpaired = int(b.tkey.isna().sum())
        m = a.merge(b, on=K, how="outer", suffixes=("_mine", "_ora"), indicator=True)
        both = m[m._merge == "both"]
        only_mine = int((m._merge == "left_only").sum())
        only_ora = int((m._merge == "right_only").sum())
        print(f"\n{sess}")
        print(f"  trial-time shift oracle->rebuild: max {sh.max()*1e3 if len(sh) else 0:.3f} ms, "
              f"{unpaired} oracle rows with no trial within {time_tol*1e3:.0f} ms")
        print(f"  rows: mine {len(a):,}  oracle {len(b):,}  matched {len(both):,}  "
              f"only-in-mine {only_mine}  only-in-oracle {only_ora}")
        if len(both):
            nu = (both.n_units_mine == both.n_units_ora).mean()
            cx = (both.cortex_mine == both.cortex_ora).mean()
            st = (both.state_mine == both.state_ora).mean()
            pp = np.isclose(both.pre_pop_mine, both.pre_pop_ora, rtol=0, atol=tol).mean()
            ev = np.isclose(both.evk_inc_mine, both.evk_inc_ora, rtol=0, atol=tol).mean()
            print(f"  n_units exact   {nu:.6f}   state exact {st:.6f}   cortex exact {cx:.6f}")
            print(f"  pre_pop |d|<={tol:g} {pp:.6f}   max|d| "
                  f"{np.abs(both.pre_pop_mine - both.pre_pop_ora).max():.3e}   "
                  f"median|d| {np.abs(both.pre_pop_mine - both.pre_pop_ora).median():.3e}")
            print(f"  evk_inc |d|<={tol:g} {ev:.6f}   max|d| "
                  f"{np.abs(both.evk_inc_mine - both.evk_inc_ora).max():.3e}   "
                  f"median|d| {np.abs(both.evk_inc_mine - both.evk_inc_ora).median():.3e}")


if __name__ == "__main__":
    if "--validate" in sys.argv:
        validate()
    else:
        build()
