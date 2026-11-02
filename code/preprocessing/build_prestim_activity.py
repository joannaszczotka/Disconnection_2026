"""Pre-stimulus cortical activity across the window before each stimulus.

WHY THIS EXISTS. The REM exogeneity panel (01_causal_framework/rem_endogenous_randomization
.ipynb) asks whether endogenous activity is distributed uniformly through the pre-stimulus
window, i.e. whether the stimulus clock samples it blindly. It has been running on two
cached arrays — run_onset_rose.npz and run_onset_metrics.npz — that HAVE NO PRODUCER
anywhere in the tree, and whose upstream csv (psths/spontaneous_runs/spontaneous_runs_v2.csv)
no longer exists. main_scripts/spont_runs.py does not restore them: it saves run durations
and counts, never onsets, builds trials by positional concat of ephys_stimulus_times.csv
with sscoring.csv (the merge build_trial_table.py exists to replace), and assumes a 10 s
stimulus-free pre-period.

That last point is what makes it unusable for the question at hand. At the 2.09 s
isochronous interval of the FAST_ISI animals, a 10 s pre-window contains ~4.8 preceding
stimuli, so "spontaneous" activity there is mostly evoked. This script therefore measures
activity in a SHORT window that fits inside any interval in the cohort, which makes the
jittered and train animals directly comparable.

WHAT IT MEASURES. Two quantities per (trial, bin), so the result does not rest on a
threshold choice:

  fr_mean  mean firing rate across simultaneously recorded cortical units. THRESHOLD-FREE,
           and the primary measure — it is directly "how much activity is present when the
           stimulus arrives", which is what the crowding account is about.
  af       fraction of those units above ACT_HZ. Kept because 0.5 Hz is the convention the
           OFF analyses already use (build_off_strata.ACTIVE_FR_THRESH_HZ, and the
           off_truncation_aligned run manifests), so the two are comparable — but it is a
           choice, and reporting it beside fr_mean makes the choice checkable rather than
           load-bearing. DISCO_PRESTIM_ACT_HZ sweeps it.

    revision/outputs/prestim_activity.parquet
        subject, experiment, trial_idx, state, stimulus, bin_time, fr_mean, af, n_units

Usage:
    python code/preprocessing/build_prestim_activity.py                    # whole cohort
    DISCO_PRESTIM_SUBJECTS=ANPIX58-Waxey,ANPIX59-Dua python ...            # a subset
    DISCO_PRESTIM_WIN=-1.0,0.0 DISCO_PRESTIM_BIN=0.025 python ...
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code"))
import cohort                                                        # noqa: E402

import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import PSTH_DIR, PSTH_SIBLINGS, REVISION_OUT   # DISCO_ARTIFACT switches these

DATA_ROOT = Path(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3"))

OUT_DIR   = REVISION_OUT
OUT_PATH  = OUT_DIR / "prestim_activity.parquet"
META_PATH = OUT_DIR / "prestim_activity.meta.json"

# Cortex only: the crowding claim is about cortical activation, and the pooled active
# fraction needs simultaneously recorded units from one structure class.
CORTEX = {"VISp","VISpm","VISa","VISam","VISl","VISrl","SSp","SSs",
          "MOp","MOs","AUD","ACA","RSP"}
ACT_HZ   = float(os.environ.get("DISCO_PRESTIM_ACT_HZ", "0.5"))
BIN      = float(os.environ.get("DISCO_PRESTIM_BIN", "0.025"))
_w       = os.environ.get("DISCO_PRESTIM_WIN", "-1.0,0.0")
WIN      = tuple(float(x) for x in _w.split(","))
MIN_UNITS = int(os.environ.get("DISCO_PRESTIM_MIN_UNITS", "5"))
STATES   = ["W", "N", "R"]


def subjects():
    env = os.environ.get("DISCO_PRESTIM_SUBJECTS")
    if env:
        return [s.strip() for s in env.split(",") if s.strip()]
    return list(cohort.SUBJECTS)


_src_lo = []          # earliest bin_time seen in any source parquet, for the coverage check


def one_session(subject, experiment):
    """Pooled cortical active fraction per (trial, bin) for one session."""
    files = sorted(glob.glob(str(PSTH_DIR / f"{subject}_{experiment}_*_perCL_trials.parquet")))
    if not files:
        return None
    acc = None
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(
                batch_size=2_000_000,
                columns=["cluster_ids","bin_time","fr_hz","trial_idx","state","region_base"]):
            d = b.to_pandas()
            d["region_base"] = d.region_base.astype(str).str.strip()
            d = d[d.region_base.isin(CORTEX)]
            if not len(d):
                continue
            # Record what the SOURCE can actually supply before filtering. A requested
            # window wider than the parquets' pre-stimulus extent used to be truncated
            # silently while meta.json still reported the request, so a 2 s window was
            # claimed on 1 s of data.
            _src_lo.append(float(d.bin_time.min()))
            d = d[(d.bin_time >= WIN[0]) & (d.bin_time < WIN[1])]
            if not len(d):
                continue
            # bin to the requested resolution; the parquets are 5 ms
            d["bin_time"] = (np.floor(d.bin_time / BIN) * BIN).round(4)
            # NOTE the denominator. Coarsening 5 ms source bins to BIN puts
            # BIN/0.005 rows PER CLUSTER in each output bin, so `act` and `fr_sum`
            # are sums over unit x sub-bin while `tot` counts units only. Dividing
            # one by the other inflated both measures by exactly that ratio (5x at
            # BIN=25 ms) and let `af` exceed 1. Divide by the row count; keep `tot`
            # solely as the unit count for MIN_UNITS and the n_units column.
            g = (d.assign(act=(d.fr_hz > ACT_HZ).astype(np.int32))
                   .groupby(["trial_idx", "bin_time"], observed=True)
                   .agg(act=("act", "sum"), fr_sum=("fr_hz", "sum"),
                        n_rows=("fr_hz", "size"),
                        tot=("cluster_ids", "nunique")))
            acc = g if acc is None else acc.add(g, fill_value=0)
    if acc is None:
        return None
    A = acc.reset_index()
    A["af"] = A.act / A.n_rows              # true fraction in [0, 1]
    A["fr_mean"] = A.fr_sum / A.n_rows      # mean rate per unit; threshold-free, primary
    if A.tot.max() < MIN_UNITS:
        return None

    ti = pd.read_csv(DATA_ROOT / experiment / subject / "trial_info.csv")
    base = (ti.state.astype(str)
              .str.replace(r"^Arousal from\s+", "", regex=True).str.upper().str.strip())
    ti = ti.assign(state_base=base)[["trial_idx", "state_base", "stimulus"]]
    A = A.merge(ti, on="trial_idx", how="left")
    A = A[A.state_base.isin(STATES)]
    return pd.DataFrame(dict(
        subject=subject, experiment=experiment,
        trial_idx=A.trial_idx.astype(np.int32), state=A.state_base,
        stimulus=A.stimulus.astype(str), bin_time=A.bin_time.astype(np.float32),
        fr_mean=A.fr_mean.astype(np.float32),   # primary: threshold-free
        af=A.af.astype(np.float32),             # secondary: the 0.5 Hz convention
        n_units=A.tot.astype(np.int16)))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subs = subjects()
    print(f"window {WIN} s | bin {BIN*1e3:.0f} ms | active > {ACT_HZ} Hz | {len(subs)} subjects")
    out, skipped, t0 = [], [], time.time()
    for i, s in enumerate(subs, 1):
        for e in cohort.EXPERIMENTS:
            if (s, e) in getattr(cohort, "SPURIOUS_BOUNDARIES", set()):
                continue
            r = one_session(s, e)
            if r is None:
                skipped.append(f"{s}/{e}")
                continue
            out.append(r)
        if i % 5 == 0:
            print(f"  [{i}/{len(subs)}] {(time.time()-t0)/60:.1f} min", flush=True)
    if not out:
        raise SystemExit("nothing built — check DISCO_PRESTIM_SUBJECTS and the psths inventory")
    res = pd.concat(out, ignore_index=True)
    res.to_parquet(OUT_PATH, index=False, compression="zstd")

    n_sess = res.groupby(["subject", "experiment"]).ngroups
    # Report the window actually delivered, not the one asked for.
    actual = [float(res.bin_time.min()), float(res.bin_time.max() + BIN)]
    if _src_lo and min(_src_lo) > WIN[0] + 1e-9:
        print(f"\n  WARNING: requested window {tuple(WIN)} s exceeds the source parquets, "
              f"which start at {min(_src_lo):+.3f} s.\n"
              f"           delivered window is {tuple(round(a, 4) for a in actual)} s. "
              f"A wider pre-stimulus window needs a source with more pre-stimulus data.")
    meta = dict(built=time.strftime("%Y-%m-%d %H:%M:%S"),
                window_s=actual, window_s_requested=list(WIN),
                window_truncated=bool(_src_lo and min(_src_lo) > WIN[0] + 1e-9),
                source_earliest_bin_s=(min(_src_lo) if _src_lo else None),
                bin_s=BIN, act_hz=ACT_HZ,
                primary_measure="fr_mean (threshold-free); af is the 0.5 Hz convention",
                states=STATES, cortex=sorted(CORTEX),
                n_sessions=int(n_sess), n_subjects=int(res.subject.nunique()),
                n_trials=int(res.groupby(["subject","experiment","trial_idx"]).ngroups),
                skipped=skipped)
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"\nwrote {OUT_PATH}")
    print(f"  {len(res):,} rows | {n_sess} sessions | {res.subject.nunique()} subjects | "
          f"{meta['n_trials']:,} trials")
    print(f"  skipped {len(skipped)} sessions (no cortical units in window)")
    print(f"  meta -> {META_PATH}")


if __name__ == "__main__":
    main()
