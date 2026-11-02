"""
build_fig5_for_r.py — per-TRIAL inputs for the Fig 5 mechanism models.

The Fig 5 paragraph makes six single-trial claims. This stages one tidy CSV per model
family so `code/analysis/12_fig5_mechanism_lmm.R` can fit them with the same random
structure the rest of the paper uses (subject -> session -> sep -> region).

  NREM, OFF timing          tau_ms, cos_win  ~ off_onset_ms      fig5_cos_off.csv
                            reach_bs         ~ off_onset_ms      fig5_reach.csv  (state N)
  REM, crowding             tau_ms, cos_win  ~ frac50            fig5_cos_crowd.csv
                            reach_bs         ~ frac50            fig5_reach.csv  (state R)
  arousal                   aroused          ~ swa_log (N)       fig5_arousal.csv
                            aroused          ~ pre_rate (R)      fig5_arousal.csv

tau_ms is the SAME quantity as in build_cos_for_r.py -- time from peak to the first
crossing below half-peak -- applied per trial rather than per averaged curve. It is the
measure the text's "how long the pattern lasts" claim needs; a mean cosine over a fixed
0-200 ms window cannot express persistence and is flat against OFF onset.

Cosine is scored against the WAKE template throughout (cosine_hybrid_per_trial_wtemplate),
so NREM and REM rows are commensurable.

Outputs: data/r_stats/fig5/inputs/*.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import config as cfg
sys.path.insert(0, str(ROOT / "notebooks"))
from nbpaths import R_STATS, PSTH_DIR, REVISION_OUT

WT    = Path(PSTH_DIR) / "cosine_hybrid_per_trial_wtemplate"
OFFP  = Path(R_STATS) / "off_qf/off_lmm/inputs/off_truncation_aligned/per_trial.csv"
CACHE = Path(REVISION_OUT) / "rebuttal_cache"
OUT   = Path(R_STATS) / "fig5" / "inputs"
OUT.mkdir(parents=True, exist_ok=True)
CHUNK = 200_000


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
    crowd = pd.read_parquet(CACHE / "crowding_per_trial.parquet")
    crowd["state"] = crowd.state.astype(str); crowd["tt"] = crowd.trial_time.round(1)
    reach = pd.read_parquet(CACHE / "reach_per_trial.parquet")
    reach["state"] = reach.state.astype(str); reach["tt"] = reach.trial_time.round(1)

    ID = ["subject", "experiment", "subject_expt_probe", "region", "stimulus", "trial_time"]

    a = (cos[cos.state == "N"].merge(off, on=["sess", "stimulus", "tt"], how="inner"))
    a[ID + ["off_onset_ms", "tau_ms", "cos_win"]].to_csv(OUT / "fig5_cos_off.csv", index=False)
    print(f"fig5_cos_off.csv      {len(a):,} region-trials  "
          f"{a.subject.nunique()} subjects")

    b = (cos[cos.state == "R"].merge(crowd[crowd.state == "R"][["sess", "stimulus", "tt", "frac50"]],
                                     on=["sess", "stimulus", "tt"], how="inner"))
    b[ID + ["frac50", "tau_ms", "cos_win"]].to_csv(OUT / "fig5_cos_crowd.csv", index=False)
    print(f"fig5_cos_crowd.csv    {len(b):,} region-trials  {b.subject.nunique()} subjects")

    rn = (reach[reach.state == "N"].merge(off, on=["sess", "stimulus", "tt"], how="inner")
          .assign(predictor=lambda x: x.off_onset_ms, pred_name="off_onset_ms"))
    rr = (reach[reach.state == "R"].merge(crowd[crowd.state == "R"][["sess","stimulus","tt","frac50"]],
                                          on=["sess", "stimulus", "tt"], how="inner")
          .assign(predictor=lambda x: x.frac50, pred_name="frac50"))
    R = pd.concat([rn, rr], ignore_index=True)
    R["subject"] = R.sess.str.split("_discoflow").str[0]
    R["experiment"] = R.sess.str.split("_", n=1).str[1]
    R[["subject", "experiment", "sess", "state", "stimulus", "trial_time",
       "pred_name", "predictor", "p_bs"]].rename(columns={"p_bs": "reach_bs"}) \
        .to_csv(OUT / "fig5_reach.csv", index=False)
    print(f"fig5_reach.csv        {len(R):,} trials  "
          + ", ".join(f"{k}={v:,}" for k, v in R.state.value_counts().items()))

    d = pd.read_parquet(CACHE / "prestim_delta_windows.parquet")
    d["swa_log"] = np.log10(d.abs_w4) - np.log10(d.groupby("subject").abs_w4.transform("median"))
    An = d.rename(columns={"arousal": "aroused"})[["subject", "sess", "trial_time",
                                                   "aroused", "swa_log"]].copy()
    An["state"] = "N"; An["predictor"] = An.swa_log; An["pred_name"] = "swa_log"

    pop = pd.read_parquet(CACHE / "arousal_from_r_trials.parquet")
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
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
