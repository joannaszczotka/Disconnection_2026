# %% ═══════ Stage per-trial pre-OFF cosine against OFF onset ═══════════════
"""
Stages the input for the OFF-precedence control panel (fig. S22e).

The question it serves: fig. S20 shows that a later OFF period goes with a
longer-lived evoked pattern. Two causal accounts predict that -- the OFF period
truncates the response, or the trial was already weak and that produced both. They
differ only BEFORE the OFF period, so this table pairs, for every NREM trial,

    the peak cosine over 0-80 ms          (a window that closes before the OFF)
    the latency of that trial's OFF       (from the staged off_qf labelling)

Both cosine templates are stored: the wake template (what fig. S20 and the S22
controls are about) and the within-state template.

WHY 0-80 ms. An OFF period is declared when the active fraction crosses a threshold,
and that fall takes tens of ms, so a window ending immediately before the onset is
already on the descending limb and correlates with onset by construction. Restricting
downstream use to trials with onset >= 100 ms leaves >= 20 ms of clearance.

WHY THE OFF ONSET COMES FROM off_qf. The producer's own first_off_onset_ms_5_200 is
capped at 200 ms, which truncates the outcome variable and leaves it almost no range.
off_qf is restage_off_window.py run at 0-600 ms on quantile_fixed -- the detector the
Methods describe -- so first_off_onset_ms there is the usable onset.

Cosine grids are PEAK-ALIGNED: stored time is relative to the template peak, so each
trial's grid is shifted by its own mean_t_peak to recover stimulus time.

Inputs
  <psths>/cosine_hybrid_per_trial_wtemplate/{per_trial_cosine,time_grid}.csv
  <psths>/cosine_hybrid_per_trial/{per_trial_cosine,time_grid}.csv
  <r_stats>/off_qf/off_lmm/inputs/off_truncation_aligned/per_trial.csv

Output
  <r_stats>/off_qf/off_lmm/inputs/precedence/peak_cosine_pre_off.csv

Run: DISCO_ARTIFACT=masked python code/preprocessing/stage_precedence_cosine.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code"))
import config as _cfg

W_HI = 80.0                      # measurement window, ms post-stimulus
MIN_REGIONS = 2                  # kept as a column too, so it stays a read-time filter
KEY = ["subject", "experiment", "stimulus", "trial_time"]


def peak_in_window(dirname: str, tag: str) -> pd.DataFrame:
    base = _cfg.PSTH_DIR / dirname
    tg = pd.read_csv(base / "time_grid.csv")
    T = tg.time_s.to_numpy() * 1e3                       # relative to template peak
    CC = [f"cos_{i}" for i in tg.time_bin_idx]
    c = pd.read_csv(base / "per_trial_cosine.csv",
                    usecols=["subject", "experiment", "state", "stimulus",
                             "trial_time", "region", "mean_t_peak"] + CC)
    c = c[c.state == "N"]
    agg = {cc: (cc, "mean") for cc in CC}                # average regions within a trial
    t = (c.groupby(KEY, observed=True)
           .agg(n_regions=("region", "nunique"), tpk=("mean_t_peak", "mean"), **agg)
           .reset_index())
    Y = t[CC].to_numpy(float)
    ST = T[None, :] + t.tpk.to_numpy()[:, None] * 1e3    # -> stimulus time
    m = (ST > 0) & (ST <= W_HI)
    peak = np.where(m.sum(1) >= 4, np.nanmax(np.where(m, Y, -np.inf), axis=1), np.nan)
    peak = np.where(np.isfinite(peak), peak, np.nan)
    return t[KEY + ["n_regions"]].assign(**{f"peak_cos_{tag}": peak})


def main():
    wt = peak_in_window("cosine_hybrid_per_trial_wtemplate", "wake")
    ws = peak_in_window("cosine_hybrid_per_trial", "within")
    cos = wt.merge(ws.drop(columns="n_regions"), on=KEY, how="outer")

    off_path = (_cfg.R_STATS / "off_qf" / "off_lmm" / "inputs"
                / "off_truncation_aligned" / "per_trial.csv")
    off = pd.read_csv(off_path, usecols=["subject", "experiment", "subject_expt_probe",
                                         "stimulus", "state", "trial_time",
                                         "first_off_onset_ms", "ongoing_at_stim",
                                         "n_offs_total", "detector"])
    off = off[off.state == "N"].drop_duplicates(KEY)

    out = off.merge(cos, on=KEY, how="inner").rename(
        columns={"first_off_onset_ms": "off_onset_ms"})
    out = out[out.n_regions >= MIN_REGIONS]

    dst = _cfg.R_STATS / "off_qf" / "off_lmm" / "inputs" / "precedence"
    dst.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst / "peak_cosine_pre_off.csv", index=False)

    (dst / "PROVENANCE.txt").write_text(
        f"peak_cosine_pre_off.csv -- staged by code/preprocessing/stage_precedence_cosine.py\n"
        f"Peak cosine over 0-{W_HI:.0f} ms post-stimulus, per NREM trial, both templates.\n"
        f"OFF onset from {off_path.relative_to(REPO)} (detector "
        f"{sorted(off.detector.unique())}, 0-600 ms labelling window).\n"
        f"Trials require >= {MIN_REGIONS} cortical regions; n_regions is kept as a column.\n"
        f"PSTH tree: {_cfg.PSTH_DIR}\n")

    n = out[(~out.ongoing_at_stim.astype(bool)) & (out.off_onset_ms >= 100)]
    print(f"  wrote {dst/'peak_cosine_pre_off.csv'}")
    print(f"  {len(out):,} NREM trials | {out.subject.nunique()} animals")
    print(f"  usable (not ongoing, onset >= 100 ms): {len(n):,} trials, "
          f"{n.subject.nunique()} animals")
    print(f"  onset median {n.off_onset_ms.median():.0f} ms, "
          f"IQR {n.off_onset_ms.quantile(.25):.0f}-{n.off_onset_ms.quantile(.75):.0f}")
    print(f"  n_regions >= 3 would keep {out[out.n_regions>=3].subject.nunique()} animals")


if __name__ == "__main__":
    main()
