#!/usr/bin/env python
"""Per-trial "delta neurons active (%)" — the measure Fig. 5 panels C and H now plot.

WHY THIS EXISTS. Panels C and H used to plot reach_per_trial, which counts RECRUITED
REGIONS: `ns` is 3 to 7 per trial, so "delta cortical reach" was a 0-7 region count being
read as a population measure. They were replaced with a genuine population measure:

    per trial, the % of that trial's cortical units crossing 1 SD above their own
    baseline at any point in 0-190 ms, MINUS the same count over the 190 ms BEFORE
    the stimulus, so each trial carries its own chance level.

reach_per_trial has no producer and is a DEAD input: nothing here reproduces it.

REFERENCE IMPLEMENTATION. `_active_measures` / `dose_measure` / `dose_measure_rem`, in
notebooks/revision_reply/15_mechanism_figure/mechanism_figure.ipynb (the panel-D-candidates
cell and the composite cell). This script is that code, lifted verbatim and made
config-aware; the arithmetic is not re-derived. Four measures are staged, not one, because
the notebook shows all four side by side and only `cum_ch` is the one the figure uses:

    cum        cumulative, raw        % of units that crossed at any point 0-190 ms
    cum_ch     cumulative - chance    cum minus pcum2 at -12.5 ms, i.e. the same count
                                      over the 190 ms ending just before the stimulus
                                      <-- THIS IS THE FIGURE'S MEASURE (KEY = "cum_ch")
    snap       snapshot               % above threshold at an average moment in 0-190 ms
    snap_pre   snapshot - own pre     snap minus that trial's own -200..0 ms level

190 ms, not 200: the click/puff offset-artifact mask starts at 195 ms, so every bin used
here is before it. ACT_T = 0.1875 is the centre of the last 5 ms bin before 195 ms.
2 consecutive bins above threshold are required (cum2/pcum2), not 1.

REM became possible only on 2026-11-02, when build_active_timecourse.py gained
STATES = ["W","N","R"]; it carried W and N before, so panel H could not have used this.

COHORT IS BAKED IN, DELIBERATELY. The cohort filter must be applied at PROBE level, before
the probes of a session are summed into one trial-level count — filtering afterwards would
leave another animal's units in the denominator. So this product cannot be a read-time-
filtered superset like psth_cache, and the cohort goes in the FILENAME instead, where a
mismatched DISCO_COHORT cannot pick it up silently.

Reads:  <revision_out>/active_timecourse.parquet              (flash)
        <revision_out>/active_timecourse_click-puff.parquet    (click, puff)
        produced by code/preprocessing/build_active_timecourse.py
Writes: <revision_out>/rebuttal_cache/neurons_active_per_trial_<cohort>.parquet
        <revision_out>/rebuttal_cache/neurons_active_per_trial_<cohort>.meta.json

Env: DISCO_ARTIFACT, DISCO_COHORT.

Run: DISCO_ARTIFACT=masked DISCO_COHORT=standard \
     python code/preprocessing/stage_neurons_active_per_trial.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # put code/ on path
import config as _cfg
import cohort as _cohort

ACT_DIR = Path(_cfg.REVISION_OUT)
ACT_FILES = ["active_timecourse.parquet", "active_timecourse_click-puff.parquet"]
ACT_T = 0.1875          # centre of the last 5 ms bin before 195 ms -> "active by 190 ms"
MIN_UNITS = 5           # trials with fewer than 5 cortical units are dropped

COLS = ["probe", "stimulus", "state", "trial_time", "bin_time",
        "n_all", "n_above", "cum2", "pcum2"]

OUT_DIR = Path(_cfg.REVISION_OUT) / "rebuttal_cache"
OUT = OUT_DIR / f"neurons_active_per_trial_{_cohort.COHORT}.parquet"
META = OUT_DIR / f"neurons_active_per_trial_{_cohort.COHORT}.meta.json"


def active_measures():
    """One row per session x stimulus x state x trial, all four measures.

    Verbatim from `_active_measures` in the mechanism-figure notebook.
    """
    A = pd.concat([pd.read_parquet(ACT_DIR / f, columns=COLS,
                                   filters=[("bin_time", "<", 0.19)])
                   for f in ACT_FILES], ignore_index=True)
    print(f"read {len(A):,} probe-region-trial-bin rows from {ACT_DIR}")
    A = _cfg.select_cohort(A, "probe")
    print(f"  cohort {_cohort.COHORT}: {len(A):,} rows, "
          f"{A.probe.astype(str).nunique()} probes")

    A["sess"] = A.probe.astype(str).str.rsplit("_", n=1).str[0]
    A["tt"] = A.trial_time.round(1)
    A["stimulus"] = A.stimulus.astype(str)
    A["state"] = A.state.astype(str)
    A["bt"] = A.bin_time.astype(float).round(4)

    k = ["sess", "stimulus", "state", "tt"]
    last = A[A.bt == round(ACT_T, 4)].groupby(k)[["cum2", "n_all"]].sum()
    chan = A[A.bt == round(ACT_T - .2, 4)].groupby(k)[["pcum2", "n_all"]].sum()
    post = A[A.bt > 0].groupby(k)[["n_above", "n_all"]].sum()
    pre = A[A.bt < 0].groupby(k)[["n_above", "n_all"]].sum()

    T = pd.DataFrame({"cum": 100 * last.cum2 / last.n_all,
                      "snap": 100 * post.n_above / post.n_all})
    T["cum_ch"] = T.cum - 100 * chan.pcum2 / chan.n_all
    T["snap_pre"] = T.snap - 100 * pre.n_above / pre.n_all
    T["n_units"] = last.n_all
    T = T[last.n_all >= MIN_UNITS].reset_index()
    return T


def main():
    print(_cfg.describe())
    missing = [f for f in ACT_FILES if not (ACT_DIR / f).exists()]
    if missing:
        raise SystemExit(f"missing active_timecourse input(s) under {ACT_DIR}: {missing}\n"
                         "build them with code/preprocessing/build_active_timecourse.py")

    T = active_measures()
    T["subject"] = T.sess.str.split("_discoflow").str[0]
    T["trial_time"] = T.tt            # trial key, rounded to 0.1 s (the join grain)
    T = T[["subject", "sess", "state", "stimulus", "trial_time", "tt",
           "n_units", "cum", "cum_ch", "snap", "snap_pre"]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        raise SystemExit(f"REFUSING to overwrite {OUT} — revision outputs are read-only "
                         "for existing files; move it aside yourself to rebuild.")
    T.to_parquet(OUT, index=False)

    print(f"\nwrote {OUT}")
    print(f"  {len(T):,} session x stimulus x state x trial rows | "
          f"{T.subject.nunique()} animals")
    print("\n  per state (the figure's measure, cum_ch):")
    for st, g in T.groupby("state"):
        print(f"    {st:2s}  n={len(g):6,}  animals={g.subject.nunique():2d}  "
              f"cum_ch mean={g.cum_ch.mean():+6.2f}  cum mean={g.cum.mean():6.2f}")
    print("\n  per stimulus:", T.stimulus.value_counts().to_dict())

    META.write_text(json.dumps({
        "artifact": _cfg.ARTIFACT,
        "cohort": _cohort.COHORT,
        "inputs": [str(ACT_DIR / f) for f in ACT_FILES],
        "act_t_s": ACT_T,
        "window_ms": [0, 190],
        "min_units": MIN_UNITS,
        "figure_measure": "cum_ch",
        "measures": {
            "cum": "100 * cum2 / n_all at bin 187.5 ms (>=2 consecutive bins above thr)",
            "cum_ch": "cum minus 100 * pcum2 / n_all at bin -12.5 ms (own chance level)",
            "snap": "100 * sum(n_above) / sum(n_all) over bins 0 < t < 190 ms",
            "snap_pre": "snap minus the same over bins -200 <= t < 0 ms",
        },
        "n_rows": int(len(T)), "n_animals": int(T.subject.nunique()),
        "states": sorted(T.state.unique()),
        "reference": ("notebooks/revision_reply/15_mechanism_figure/mechanism_figure.ipynb "
                      "_active_measures / dose_measure / dose_measure_rem"),
    }, indent=2))
    print(f"wrote {META}")


if __name__ == "__main__":
    main()
