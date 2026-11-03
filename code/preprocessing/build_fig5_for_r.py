"""
build_fig5_for_r.py — per-TRIAL inputs for the Fig 5 mechanism models.

The Fig 5 paragraph makes six single-trial claims. This stages one tidy CSV per model
family so `code/analysis/12_fig5_mechanism_lmm.R` can fit them with the same random
structure the rest of the paper uses (subject -> session -> sep -> region).

  NREM, OFF timing   tau_ms, cos_win ~ off_onset_ms   fig5_cos_off.csv
                     d_active_pct    ~ off_onset_ms   fig5_neurons_active.csv  (state N)
  REM, crowding      tau_ms, cos_win ~ frac50         fig5_cos_crowd.csv
                     d_active_pct    ~ frac50         fig5_neurons_active.csv  (state R)
  arousal            aroused         ~ swa_log (N)    fig5_arousal.csv
                     aroused         ~ pre_rate (R)   fig5_arousal.csv

OUTCOME CHANGE, 2026-11-02 -- M2 and M4 no longer fit "cortical reach".
Panels C and H used to plot reach_per_trial, which counts RECRUITED REGIONS (ns is 3 to 7
per trial), so a 0-7 region count was being modelled as a population measure. The outcome
is now `d_active_pct` = "delta neurons active (%)": per trial, the % of that trial's
cortical units crossing 1 SD above their own baseline at any point in 0-190 ms, minus the
same count over the 190 ms BEFORE the stimulus, so each trial carries its own chance level.
It is staged by code/preprocessing/stage_neurons_active_per_trial.py from
active_timecourse (the notebook's `cum_ch`), and reach_per_trial.parquet is a DEAD input
that nothing in this chain reads any more. M2/M4 numbers are NOT comparable to the old ones.

tau_ms is the SAME quantity as in build_cos_for_r.py -- time from peak to the first
crossing below half-peak -- applied per trial rather than per averaged curve. It is the
measure the text's "how long the pattern lasts" claim needs; a mean cosine over a fixed
0-200 ms window cannot express persistence and is flat against OFF onset.

Cosine is scored against the WAKE template throughout (cosine_hybrid_per_trial_wtemplate),
so NREM and REM rows are commensurable.

Outputs: <r_stats>/fig5/inputs/*.csv          (artifact-aware; see config.R_STATS)
         <r_stats>/fig5/inputs/PROVENANCE.json   which tree each cache came from
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import config as cfg
import cohort as _cohort
sys.path.insert(0, str(ROOT / "notebooks"))
from nbpaths import R_STATS, PSTH_DIR, REVISION_OUT

WT    = Path(PSTH_DIR) / "cosine_hybrid_per_trial_wtemplate"
OFFP  = Path(R_STATS) / "off_qf/off_lmm/inputs/off_truncation_aligned/per_trial.csv"
CACHE = Path(REVISION_OUT) / "rebuttal_cache"
RAW_CACHE = Path(cfg.SHARED_REVISION_OUT) / "rebuttal_cache"
OUT   = Path(R_STATS) / "fig5" / "inputs"
OUT.mkdir(parents=True, exist_ok=True)
CHUNK = 200_000

# rebuttal_cache is MIXED: most products exist only in the raw tree. A bare
# CACHE/<name> therefore resolves to a nearly empty directory under
# DISCO_ARTIFACT=masked, and a bare RAW path would silently feed raw data into a run
# labelled masked. _cache() prefers the masked build where one exists, falls back to raw
# where none does, and RECORDS which -- so the fallback is visible in PROVENANCE.json
# rather than implied by the flag. Same pattern as the mechanism-figure notebook.
PROV = {}


def _cache(name):
    m, r = CACHE / name, RAW_CACHE / name
    if m.exists():
        PROV[name] = "masked" if m != r else "raw"
        return m
    if not r.exists():
        raise FileNotFoundError(f"{name} missing from both {CACHE} and {RAW_CACHE}")
    PROV[name] = "raw (NO masked build)"
    return r


def time_to_half_peak(t_ms, y):
    """Identical definition to build_cos_for_r.time_to_half_peak."""
    pk = int(np.argmax(y))
    if y[pk] <= 0:
        return np.nan
    post, t_post = y[pk:], t_ms[pk:]
    below = np.where(post <= y[pk] / 2.0)[0]
    if len(below) == 0:
        return np.nan
    fb = below[0]
    if fb == 0:
        return 0.0
    y0, y1 = post[fb - 1], post[fb]
    t0, t1 = t_post[fb - 1], t_post[fb]
    frac = 0.0 if y0 == y1 else (y0 - y[pk] / 2.0) / (y0 - y1)
    return float(t0 + frac * (t1 - t0) - t_ms[pk])


def per_trial_cosine():
    """Stream the 284 MB wake-template table, returning per region-trial tau and cos_win."""
    tg = pd.read_csv(WT / "time_grid.csv")
    cols = [f"cos_{i}" for i in tg.time_bin_idx]
    t_ms = tg.time_s.values * 1e3
    win = np.array([(0 <= t < 200) for t in t_ms])
    keep = ["subject", "experiment", "subject_expt_probe", "region",
            "state", "stimulus", "trial_time"]
    out = []
    for ch in pd.read_csv(WT / "per_trial_cosine.csv", usecols=keep + cols,
                          chunksize=CHUNK):
        ch = ch[ch.state.isin(["N", "R", "W"])]
        if ch.empty:
            continue
        Y = ch[cols].to_numpy(float)
        ch = ch[keep].copy()
        ch["cos_win"] = np.nanmean(Y[:, win], axis=1)
        ch["tau_ms"] = [time_to_half_peak(t_ms, row) for row in Y]
        out.append(ch)
    d = pd.concat(out, ignore_index=True)
    d["sess"] = d.subject + "_" + d.experiment
    d["tt"] = d.trial_time.round(1)
    return d


def off_onsets():
    o = pd.read_csv(OFFP, usecols=["subject", "experiment", "stimulus", "state",
                                   "trial_time", "has_truncating_off_5_200",
                                   "first_off_onset_ms_5_200"])
    o = o[o.state == "N"]
    g = (o.groupby(["subject", "experiment", "stimulus", "trial_time"], observed=True)
           .agg(has=("has_truncating_off_5_200", "max"),
                off_onset_ms=("first_off_onset_ms_5_200", "median")).reset_index())
    g = g[g.has.astype(bool) & g.off_onset_ms.notna()]
    g["sess"] = g.subject + "_" + g.experiment
    g["tt"] = g.trial_time.round(1)
    return g[["sess", "stimulus", "tt", "off_onset_ms"]]


def main():
    print("reading per-trial cosine (wake template) ...", flush=True)
    cos = per_trial_cosine()
    print(f"  {len(cos):,} region-trials | tau finite: {cos.tau_ms.notna().mean():.1%}")

    off = off_onsets()
    crowd = pd.read_parquet(_cache("crowding_per_trial.parquet"))
    crowd["state"] = crowd.state.astype(str); crowd["tt"] = crowd.trial_time.round(1)

    # "delta neurons active (%)" replaces reach_per_trial as the M2/M4 outcome. The
    # cohort is baked into the filename because it must be applied at PROBE level,
    # before probes are summed into one trial-level count (see the staging script).
    try:
        act = pd.read_parquet(_cache(f"neurons_active_per_trial_{_cohort.COHORT}.parquet"))
    except FileNotFoundError as e:
        raise SystemExit(
            f"{e}\n\nStage it first:\n"
            f"  DISCO_ARTIFACT={cfg.ARTIFACT} DISCO_COHORT={_cohort.COHORT} \\\n"
            "      python code/preprocessing/stage_neurons_active_per_trial.py\n"
            "which needs active_timecourse*.parquet under REVISION_OUT. Those exist only "
            "under artifact_masked today (build_active_timecourse.py has not been run on "
            "the raw tree), so a DISCO_ARTIFACT=raw run of this chain stops here. Do NOT "
            "point it at the masked copy to get past this.")
    act["state"] = act.state.astype(str); act["tt"] = act.trial_time.round(1)

    ID = ["subject", "experiment", "subject_expt_probe", "region", "stimulus", "trial_time"]

    a = (cos[cos.state == "N"].merge(off, on=["sess", "stimulus", "tt"], how="inner"))
    a[ID + ["off_onset_ms", "tau_ms", "cos_win"]].to_csv(OUT / "fig5_cos_off.csv", index=False)
    print(f"fig5_cos_off.csv      {len(a):,} region-trials  "
          f"{a.subject.nunique()} subjects")

    b = (cos[cos.state == "R"].merge(crowd[crowd.state == "R"][["sess", "stimulus", "tt", "frac50"]],
                                     on=["sess", "stimulus", "tt"], how="inner"))
    b[ID + ["frac50", "tau_ms", "cos_win"]].to_csv(OUT / "fig5_cos_crowd.csv", index=False)
    print(f"fig5_cos_crowd.csv    {len(b):,} region-trials  {b.subject.nunique()} subjects")

    # M2 / M4. Joins mirror dose_measure / dose_measure_rem exactly: NREM on
    # (sess, stimulus, tt) against OFF onset, REM on the same key against crowding
    # frac50, one row per trial after drop_duplicates.
    an = (act[act.state == "N"].merge(off, on=["sess", "stimulus", "tt"], how="inner")
          .drop_duplicates(["sess", "stimulus", "tt"])
          .assign(predictor=lambda x: x.off_onset_ms, pred_name="off_onset_ms"))
    ar = (act[act.state == "R"].merge(crowd[crowd.state == "R"][["sess","stimulus","tt","frac50"]],
                                      on=["sess", "stimulus", "tt"], how="inner")
          .drop_duplicates(["sess", "stimulus", "tt"])
          .assign(predictor=lambda x: x.frac50, pred_name="frac50"))
    R = pd.concat([an, ar], ignore_index=True)
    R["experiment"] = R.sess.str.split("_", n=1).str[1]
    # NAMED d_active_pct, never "reach": the outcome is a % of UNITS, not a count of
    # regions, and a column still called reach_bs would read as the old 0-7 region count.
    R[["subject", "experiment", "sess", "state", "stimulus", "trial_time",
       "pred_name", "predictor", "n_units", "cum_ch", "cum"]] \
        .rename(columns={"cum_ch": "d_active_pct", "cum": "active_pct_raw"}) \
        .to_csv(OUT / "fig5_neurons_active.csv", index=False)
    print(f"fig5_neurons_active.csv {len(R):,} trials  "
          + ", ".join(f"{k}={v:,}" for k, v in R.state.value_counts().items())
          + f"  | {R.subject.nunique()} subjects")

    d = pd.read_parquet(_cache("prestim_delta_windows.parquet"))
    d["swa_log"] = np.log10(d.abs_w4) - np.log10(d.groupby("subject").abs_w4.transform("median"))
    An = d.rename(columns={"arousal": "aroused"})[["subject", "sess", "trial_time",
                                                   "aroused", "swa_log"]].copy()
    An["state"] = "N"; An["predictor"] = An.swa_log; An["pred_name"] = "swa_log"

    # NO PRODUCER anywhere in the tree (built 2026-08-24, 15 animals); _cache() falls
    # back to the raw copy and records that, so M6 cannot be claimed as a masked fit.
    pop = pd.read_parquet(_cache("arousal_from_r_trials.parquet"))
    for c in ("sep", "region", "state"):
        pop[c] = pop[c].astype(str)
    pop["subject"] = pop.sep.str.split("_discoflow").str[0]
    CTX = ["VISp", "VISl", "VISam", "VISa", "VISpm", "SSp", "MOp", "MOs", "ACA", "RSP"]
    ev = (pop[pop.region.isin(CTX) & pop.state.isin(["R", "Arousal from R"])]
          .groupby(["subject", "sep", "trial_time", "state"], observed=True)
          .pre_pop.mean().reset_index())
    ev = (ev.groupby(["subject", "trial_time", "state"], observed=True)
            .pre_pop.mean().reset_index())
    ev["aroused"] = (ev.state == "Arousal from R").astype(int)
    ev["sess"] = ev.subject
    Ar = ev.rename(columns={"pre_pop": "predictor"})[["subject", "sess", "trial_time",
                                                      "aroused", "predictor"]].copy()
    Ar["state"] = "R"; Ar["pred_name"] = "pre_rate_hz"; Ar["swa_log"] = np.nan
    A2 = pd.concat([An, Ar], ignore_index=True)
    A2.to_csv(OUT / "fig5_arousal.csv", index=False)
    print(f"fig5_arousal.csv      {len(A2):,} trials  "
          + ", ".join(f"{k}={v:,}" for k, v in A2.state.value_counts().items()))
    import json
    (OUT / "PROVENANCE.json").write_text(json.dumps({
        "artifact": cfg.ARTIFACT, "cohort": _cohort.COHORT,
        "psth_dir": str(PSTH_DIR), "r_stats": str(R_STATS),
        "cache_sources": PROV,
        "m2_m4_outcome": "d_active_pct (delta neurons active, %) -- NOT cortical reach",
        "reach_per_trial": "DEAD INPUT, not read by this chain any more",
    }, indent=2))
    print("\ncache provenance: " + ", ".join(f"{k}={v}" for k, v in sorted(PROV.items())))
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
