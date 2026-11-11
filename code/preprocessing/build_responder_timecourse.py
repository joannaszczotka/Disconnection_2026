#!/usr/bin/env python
"""Per-trial, per-area timecourses POOLED OVER WAKE RESPONDERS -- the producer for the
two fig. S23 inputs that had none (all_animals_responder_tc / all_animals_wake_resp_tc).

Per session x cortical area x stimulus x trial x 5 ms bin, over the units that are
EXCITATORY RESPONDERS TO THAT STIMULUS IN WAKE:

    n      how many such units have data on the trial   (constant within sess/area/stim)
    s      sum of fr_hz over those units                -> s/n   = responders' mean rate
    nact   how many of them are above ACTIVE_HZ         -> nact/n = % of them active

Fig. S23 consumes exactly those two ratios. The NREM build is written with the target
file's column names (s / n / nact) and the wake build with its own (sr / nr / nactr); the
two are the SAME quantity in different states, which is why one script writes both.

The responder set is per neuron AND per stimulus, and it is always the WAKE set, in both
states: the question the figure asks is what happens in NREM to the units that do respond
when the animal is awake, so collapsing responder status across stimuli, or re-detecting
it within NREM, would change the measure rather than refine it.

"Active" is a FLAT 1 Hz threshold on fr_hz (ACTIVE_HZ), not the per-trial
mean + 1 SD baseline rule of build_active_timecourse.py / build_population_classes.py.
That is not an oversight: it was recovered from the file this script reproduces, by
inverting the one session x area x stimulus group whose n is 1 (Marcus day1 VISp click),
where nact is literally the indicator of that single unit being active. Its threshold is
bounded by the data at (0.9166, 1.0063] Hz on every trial, INCLUDING trials whose own
baseline is all zeros -- so the rule cannot be baseline-derived, and 1 Hz reproduces the
target bit for bit (see the validation note at the bottom).

Scope: the ten dorsal cortical areas fig. S23 draws (CORTEX), states W and N, stimuli
flash / click / puff.

Cohort: DISCO_COHORT via config.select_cohort on the probe key, applied before a probe is
read. Variant: DISCO_VARIANT via config.select_trials (so `arousal` keeps arousal trials
under their base state; `main` drops them, which is the published behaviour).
Artifact: DISCO_ARTIFACT picks the per-trial tree AND the responder lookup, which lives
in both trees. Under `masked` the five masked bins per click/puff trial are DROPPED from
the output rather than emitted as zeros: fr_hz there is NaN, a sum over NaN is 0, and a
silent 0 in a timecourse is indistinguishable from a real one.

Shards per probe, reused on restart -- this is meant to be run detached and survive being
killed. DISCO_RESPTC_FORCE=1 rebuilds them after a config change.

Inputs:
  PSTH_DIR/*_perCL_trials.parquet            (per-trial fr_hz; prep_PSTHs.py)
  PSTH_DIR/unified_responder_lookup.parquet  (detect_responders.py)
    NOT PSTH_SIBLINGS: that path is pinned to the raw tree on purpose, so reading the
    lookup from it would run clean, exit 0, and silently use RAW responders in a masked
    build. detect_responders writes the lookup into whichever tree it was run on, and
    both trees have one.

Outputs (REVISION_OUT/responder_timecourse/):
  responder_timecourse_nrem.parquet   sess region_base stimulus trial_time bin_time s  n  nact
  responder_timecourse_wake.parquet   sess region_base stimulus trial_time bin_time sr nr nactr
  shards/<probe>.parquet              per-probe, both states, crash-safe

Env: STIMS (default "flash,click,puff"), STATES (default "N,W"), N_WORKERS (default 8),
     SESSIONS (comma list of session substrings; VALIDATION ONLY -- it restricts the
     build and suffixes the output name so a partial file cannot be mistaken for a full
     one), DISCO_RESPTC_FORCE.
"""
import os, sys, glob, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # put code/ on path
import config as _cfg
import cohort as _cohort
from config import PSTH_DIR, REVISION_OUT

STIMS     = [s.strip() for s in os.environ.get("STIMS", "flash,click,puff").split(",") if s.strip()]
STATES    = [s.strip() for s in os.environ.get("STATES", "N,W").split(",") if s.strip()]
N_WORKERS = int(os.environ.get("N_WORKERS", "8"))
SESSIONS  = [s.strip() for s in os.environ.get("SESSIONS", "").split(",") if s.strip()]
FORCE     = os.environ.get("DISCO_RESPTC_FORCE", "").strip().lower() in ("1", "true", "yes")

# The ten dorsal cortical areas fig. S23 maps. AUD and SSs are in the Allen dorsal
# parcellation too but hold no units in this cohort, so including them would only ever
# add empty groups; VISl is kept (unlike build_population_classes) because the target
# file has it -- one group, Krapotkin day2 puff, n = 1.
CORTEX = ["ACA", "MOp", "MOs", "RSP", "SSp", "VISa", "VISam", "VISl", "VISp", "VISpm"]

OUT_WIN   = (-0.3, 0.4)     # bin CENTRES -0.2975 ... 0.3975 -> 140 bins of 5 ms
ACTIVE_HZ = 1.0             # a unit is "active" in a bin when fr_hz > ACTIVE_HZ

# The combined file is named for what went into it. The default (extended) cohort is the
# 31-animal superset and keeps the plain name, as the other caches do -- consumers filter
# it at read time. Any narrower cohort, or a SESSIONS subset, gets its own name, so a
# partial or narrowed run can never silently overwrite the superset with fewer rows.
# VARIANT belongs in the tag AND in the shard directory. config.REVISION_OUT branches on
# ARTIFACT but NOT on variant, so without this an `arousal` run reuses the `main` shards,
# reports "cached" for every probe, and writes main-variant data under the main name --
# or, with FORCE, overwrites the main file with arousal rows at the identical path.
_VAR     = os.environ.get("DISCO_VARIANT", "main").strip() or "main"
_TAG     = ("" if _VAR == "main" else f"_{_VAR}") + \
           ("" if _cohort.COHORT == "extended" else f"_{_cohort.COHORT}") + \
           ("_subset" if SESSIONS else "")
OUT_DIR  = Path(REVISION_OUT) / "responder_timecourse"
SHARDS   = OUT_DIR / ("shards" if _VAR == "main" else f"shards_{_VAR}")
OUT_NREM = OUT_DIR / f"responder_timecourse_nrem{_TAG}.parquet"
OUT_WAKE = OUT_DIR / f"responder_timecourse_wake{_TAG}.parquet"
# REM added 2026-11-03. STATES defaulted to "N,W", so the product carried no REM rows and
# the REM crowding bins could not be drawn on the responder-RATE measure at all -- only on
# the per-trial-threshold "% active" one, which is the measure with the threshold confound.
# Column names match the NREM file's because it is the same quantity in a third state.
OUT_REM  = OUT_DIR / f"responder_timecourse_rem{_TAG}.parquet"

COLS = ["trial_time", "cluster_ids", "bin_time", "fr_hz", "state", "stimulus",
        "region_base", "subject_expt_probe"]
SHARD_COLS = ["probe", "sess", "region_base", "stimulus", "state", "trial_time",
              "bin_time", "s", "n", "nact"]


def sess_of(probe):
    """probe key -> session key (drop the trailing _imecN), as the target file keys it."""
    return probe.rsplit("_", 1)[0]


def wake_responders(probe):
    """{(cluster_ids, stimulus)} excitatory wake responders of this probe.

    is_excitatory, NOT is_responder: inhibited units are excluded. Verified against the
    target -- is_responder (exc OR inh) overshoots n in 14 of 21 Arvid day1 groups.
    """
    lk = pd.read_parquet(PSTH_DIR / "unified_responder_lookup.parquet",
                         columns=["subject_expt_probe", "cluster_ids", "state",
                                  "stimulus", "is_excitatory"],
                         filters=[("subject_expt_probe", "==", probe),
                                  ("state", "==", "W"), ("is_excitatory", "==", True)])
    return set(zip(lk.cluster_ids.astype(int), lk.stimulus.astype(str)))


def process_probe(path):
    probe = os.path.basename(path).replace("_perCL_trials.parquet", "")
    shard = SHARDS / f"{probe}.parquet"
    if shard.exists() and not FORCE:
        return probe, -1
    try:
        resp = wake_responders(probe)
        out = []
        if resp:
            # Read the RAW stimulus labels, then relabel: in the FAST_ISI animals "click"
            # is a 2.087 s train and must not be pooled with the published click, so the
            # rename drops it from STIMS rather than mislabelling it.
            df = pd.read_parquet(path, columns=COLS, filters=[
                ("stimulus", "in", ["flash", "click", "puff"]),
                ("bin_time", ">=", OUT_WIN[0]), ("bin_time", "<", OUT_WIN[1])])
            df = df[df.region_base.astype(str).isin(CORTEX)]
            if not df.empty:
                df["stimulus"] = _cohort.rename_stimuli(
                    _cohort.split_probe_key(probe)[0],
                    df.stimulus.astype(str).str.strip().str.lower())
                df = df[df.stimulus.isin(STIMS)]
            if not df.empty:
                df = _cfg.select_trials(df)            # DISCO_VARIANT; drops arousal in `main`
                df = df[df.state.astype(str).isin(STATES)]
            if not df.empty:
                df["cluster_ids"] = df.cluster_ids.astype(int)
                df["region_base"] = df.region_base.astype(str)
                keep = [k in resp for k in zip(df.cluster_ids, df.stimulus)]
                df = df[keep]
            if not df.empty:
                # masked bins hold no measurement: drop them instead of summing NaN to 0
                art = _cfg.artifact_bins(df.stimulus.values, df.bin_time.values)
                if art.any():
                    df = df[~art]
            if not df.empty:
                # n is a row COUNT, so a NaN fr_hz would be counted as a present unit
                # while contributing nothing to s or nact -- a silently deflated rate.
                # The only NaN fr_hz in either tree is the masked artifact band, which was
                # dropped just above, so this should be unreachable; it fails the probe
                # loudly (no shard written, SKIP in the log) rather than quietly.
                if df.fr_hz.isna().any():
                    raise RuntimeError(f"{int(df.fr_hz.isna().sum())} NaN fr_hz outside "
                                       f"the artifact band -- n would be inflated")
                df["act"] = (df.fr_hz > ACTIVE_HZ).astype(np.int64)
                g = (df.groupby(["region_base", "stimulus", "state", "trial_time", "bin_time"],
                                observed=True)
                       .agg(s=("fr_hz", "sum"), n=("fr_hz", "size"), nact=("act", "sum"))
                       .reset_index())
                g.insert(0, "sess", sess_of(probe)); g.insert(0, "probe", probe)
                out.append(g)
        res = (pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=SHARD_COLS))
        res = res[SHARD_COLS]
    except Exception as e:
        print(f"  SKIP {probe}: {type(e).__name__}: {e}", flush=True)
        return probe, 0
    SHARDS.mkdir(parents=True, exist_ok=True)
    tmp = shard.with_suffix(".tmp")
    res.to_parquet(tmp, index=False, compression="zstd"); os.replace(tmp, shard)
    return probe, len(res)


def combine(probes, state, out_path, names):
    """Sum the per-probe shards to session level and write one state's file.

    Only the probes of THIS run are read, not every shard in the directory: the shard
    tree is shared across cohorts and across SESSIONS subsets (a shard is per probe, so
    reusing it is correct), and globbing it would quietly fold probes from an earlier,
    wider run into a narrower one's output.
    """
    parts = []
    for probe in probes:
        p = SHARDS / f"{probe}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p)
        d = d[d.state.astype(str) == state]
        if len(d):
            parts.append(d.drop(columns=["probe", "state"]))
    if not parts:
        print(f"  no {state} rows in any shard -- {out_path.name} not written", flush=True)
        return 0
    D = (pd.concat(parts, ignore_index=True)
           .groupby(["sess", "region_base", "stimulus", "trial_time", "bin_time"],
                    observed=True, as_index=False)[["s", "n", "nact"]].sum())
    for c in ("sess", "region_base", "stimulus"):
        D[c] = D[c].astype(str)
    D["n"] = D.n.astype("int64"); D["nact"] = D.nact.astype("int64")
    # n is the responder count of the group: it CANNOT vary within one, and nact cannot
    # exceed it. Both are true of the target file; a violation means the unit set moved
    # between trials, which no later consumer would notice.
    k = D.groupby(["sess", "region_base", "stimulus"], observed=True).n.nunique()
    assert (k == 1).all(), f"{state}: n varies within {(k > 1).sum()} group(s)"
    assert (D.nact <= D.n).all() and (D.nact >= 0).all()
    D = D.rename(columns=dict(zip(["s", "n", "nact"], names)))
    D.to_parquet(out_path, index=False, compression="zstd")
    return len(D)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True); SHARDS.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(PSTH_DIR / "*_perCL_trials.parquet")))
    files = [f for f in files
             if _cohort.in_cohort(os.path.basename(f).replace("_perCL_trials.parquet", ""))]
    if SESSIONS:
        files = [f for f in files if any(s in os.path.basename(f) for s in SESSIONS)]
    print(_cfg.describe(), flush=True)
    print(f"stims={STIMS} states={STATES} active>{ACTIVE_HZ} Hz force={FORCE}\n"
          f"probes={len(files)} workers={N_WORKERS}\nout={OUT_DIR}", flush=True)
    if SESSIONS:
        print(f"  !! SESSIONS={SESSIONS} -- PARTIAL build, written to *{_TAG}.parquet", flush=True)
    probes = [os.path.basename(f).replace("_perCL_trials.parquet", "") for f in files]
    t0 = time.time(); done = 0
    with Pool(N_WORKERS) as pool:
        for probe, n in pool.imap_unordered(process_probe, files):
            done += 1
            print(f"[{time.strftime('%H:%M:%S')}] {done}/{len(files)} {probe}: "
                  f"{'cached' if n < 0 else f'{n:,} rows'}", flush=True)
    nN = combine(probes, "N", OUT_NREM, ["s", "n", "nact"])
    nW = combine(probes, "W", OUT_WAKE, ["sr", "nr", "nactr"])
    nR = combine(probes, "R", OUT_REM, ["s", "n", "nact"]) if "R" in STATES else 0
    print(f"wrote {nN:,} NREM rows -> {OUT_NREM}\n"
          f"wrote {nW:,} wake rows -> {OUT_WAKE}\n"
          + (f"wrote {nR:,} REM rows  -> {OUT_REM}\n" if "R" in STATES else "")
          + f"in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

# ── Validation against the files this reproduces ────────────────────────────────────
# code/qc/validate_responder_timecourse.py compares this build with
# revision/outputs/all_animals_{responder,wake_resp}_tc.parquet, which are READ-ONLY
# oracles and are never written here.
#
# On the two sessions whose trial times are unchanged since those files were built
# (see below), every number is reproduced:
#
#   Arvid day1  NREM  149,940 keys  n 100%  nact 100%  s max|diff| 2.3e-13  r = 1.0000000000
#   Arvid day1  wake  166,600 keys  n 100%  nact 100%  s max|diff| 2.3e-13  r = 1.0000000000
#   Bert  day2  NREM   18,900 keys  n 100%  nact 100%  s max|diff| 1.1e-13  r = 1.0000000000
#   Bert  day2  wake    8,820 keys  n 100%  nact 100%  s max|diff| 1.1e-13  r = 1.0000000000
#
#   zero keys in one file and not the other, in any of the four.
#
# The target files are an AUGUST build, from before the 2026-09-02 stimulus-time
# correction (psths/psths_beforestimtimescorr/ARCHIVED_2026-09-02.txt). On 38 of the 42
# sessions in them every trial_time has since moved by 1.6-37 ms, so a key merge against
# a fresh build returns rows that are near-matches, not matches, and on Madoc day2 /
# Russell day2 the trial SET itself changed. That is a property of the inputs, not of the
# recipe: the four sessions whose trial times did NOT move (Arvid day1 and Bert day2
# exactly; Marcus day1 and Goudacris day1 to 5e-6 s) reproduce exactly, as above.
# Rebuilding the two files from this producer therefore CHANGES them, by the amount the
# stimulus-time correction changed everything else.
