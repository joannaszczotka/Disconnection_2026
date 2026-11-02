"""
Build cosine similarity CSVs for R LMM + ad-hoc plotting (Fig 4 cosine panels).

Reads two source cosine curve CSVs (one row per probe-region-stim-state):
  - Within-state hybrid:    cosine_hybrid/cosine_curves.csv
  - Wake-template crosstate: cosine_wake_template_crossstate/cosine_curves.csv

Produces two CSVs:
  - cosine_summary.csv      one row per (probe, region, stim, state, analysis)
                            with tau_ms, peak_cos, auc — input to R LMM
  - cosine_curves_long.csv  one row per (probe, region, stim, state, analysis,
                            time_bin) — for ad-hoc plotting

Inputs:  $DISCOFLOW_DATA_ROOT/disco-per-cl/psths/cosine_hybrid/{cosine_curves,time_grid}.csv
         $DISCOFLOW_DATA_ROOT/disco-per-cl/psths/cosine_wake_template_crossstate/{cosine_curves,time_grid}.csv
Outputs: data/r_stats/cosine/cosine_summary.csv
         data/r_stats/cosine/cosine_curves_long.csv
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3"))


import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import PSTH_DIR, PSTH_SIBLINGS, R_STATS   # DISCO_ARTIFACT switches these
WS_CURVES = PSTH_DIR / "cosine_hybrid" / "cosine_curves.csv"
WS_TIME = PSTH_DIR / "cosine_hybrid" / "time_grid.csv"
WT_CURVES = PSTH_DIR / "cosine_wake_template_crossstate" / "cosine_curves.csv"
WT_TIME = PSTH_DIR / "cosine_wake_template_crossstate" / "time_grid.csv"

OUT_DIR = R_STATS / "cosine"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_SUMMARY = OUT_DIR / "cosine_summary.csv"
OUT_LONG = OUT_DIR / "cosine_curves_long.csv"

AUC_WIN = (0.0, 200.0)  # ms


# ─── Curve metrics ──────────────────────────────────────────────────────────
def time_to_half_peak(t_ms, y):
    """Time from peak to first crossing below half-peak, in ms.

    Linear interpolation between flanking bins. NaN if peak <= 0 or curve
    never drops below half-peak.
    """
    peak_idx = int(np.argmax(y))
    peak_val = y[peak_idx]
    if peak_val <= 0:
        return np.nan
    half_val = peak_val / 2.0
    post = y[peak_idx:]
    below = np.where(post <= half_val)[0]
    if len(below) == 0:
        return np.nan
    fb = below[0]
    if fb == 0:
        return 0.0
    t_post = t_ms[peak_idx:]
    y_above, y_below = post[fb - 1], post[fb]
    t_above, t_below = t_post[fb - 1], t_post[fb]
    if y_above == y_below:
        t_cross = t_above
    else:
        frac = (y_above - half_val) / (y_above - y_below)
        t_cross = t_above + frac * (t_below - t_above)
    return float(t_cross - t_ms[peak_idx])


def compute_auc(t_ms, y, win):
    """Trapezoidal AUC in a time window."""
    mask = (t_ms >= win[0]) & (t_ms <= win[1])
    if mask.sum() < 2:
        return np.nan
    return float(np.trapz(y[mask], t_ms[mask]))


# ─── Per-dataset processing ─────────────────────────────────────────────────
def process_dataset(curves_csv, time_csv, analysis_type):
    """Returns (summary_rows, long_rows) for one cosine source."""
    df = pd.read_csv(curves_csv)
    tg = pd.read_csv(time_csv)

    cos_cols = sorted(
        [c for c in df.columns if c.startswith("cos_")],
        key=lambda c: int(c.split("_")[1]),
    )
    sem_cols = sorted(
        [c for c in df.columns if c.startswith("sem_")],
        key=lambda c: int(c.split("_")[1]),
    )
    t_ms = tg["time_s"].values * 1000.0
    if len(cos_cols) != len(t_ms):
        raise ValueError(f"{curves_csv}: {len(cos_cols)} cos cols vs {len(t_ms)} time bins")

    if "subject" not in df.columns:
        df["subject"] = df["subject_expt_probe"].str.split("_discoflow").str[0]

    state_col = "measure_state" if "measure_state" in df.columns else "state"

    summary_rows, long_rows = [], []
    for _, r in df.iterrows():
        y = r[cos_cols].values.astype(float)
        s = (r[sem_cols].values.astype(float)
             if sem_cols else np.full(len(y), np.nan))

        # Summary
        summary_rows.append({
            "subject":            r.get("subject", ""),
            "experiment":         r.get("experiment", ""),
            "probe":              r.get("probe", ""),
            "subject_expt_probe": r["subject_expt_probe"],
            "region":             r["region"],
            "stimulus":           r["stimulus"],
            "state":              r[state_col],
            "analysis_type":      analysis_type,
            "n_units":            r.get("n_units", np.nan),
            "n_trials":           r.get("n_trials", np.nan),
            "tau_ms":             time_to_half_peak(t_ms, y),
            "peak_cos":           float(np.nanmax(y)),
            "auc":                compute_auc(t_ms, y, AUC_WIN),
        })

        # Long
        for ti in range(len(t_ms)):
            long_rows.append({
                "subject":            r.get("subject", ""),
                "subject_expt_probe": r["subject_expt_probe"],
                "region":             r["region"],
                "stimulus":           r["stimulus"],
                "state":              r[state_col],
                "analysis_type":      analysis_type,
                "time_ms":            float(t_ms[ti]),
                "cos_mean":           float(y[ti]),
                "cos_sem":            float(s[ti]),
                "n_trials":           r.get("n_trials", np.nan),
                "n_units":            r.get("n_units", np.nan),
            })

    return summary_rows, long_rows


def main():
    print(f"DATA_ROOT: {DATA_ROOT}")

    print("\nProcessing within-state...")
    ws_summary, ws_long = process_dataset(WS_CURVES, WS_TIME, "within_state")
    print(f"  {len(ws_summary)} summary rows, {len(ws_long)} long rows")

    print("\nProcessing wake template...")
    wt_summary, wt_long = process_dataset(WT_CURVES, WT_TIME, "wake_template")
    print(f"  {len(wt_summary)} summary rows, {len(wt_long)} long rows")

    summary_df = pd.DataFrame(ws_summary + wt_summary)
    summary_df.to_csv(OUT_SUMMARY, index=False)
    print(f"\nSummary: {OUT_SUMMARY} ({len(summary_df)} rows)")

    long_df = pd.DataFrame(ws_long + wt_long)
    long_df.to_csv(OUT_LONG, index=False)
    print(f"Long:    {OUT_LONG} ({len(long_df)} rows)")

    print("\n── Sanity check ──")
    for atype in ["within_state", "wake_template"]:
        sub = summary_df[summary_df["analysis_type"] == atype]
        print(f"  {atype}:")
        for st in ["W", "N", "R"]:
            ss = sub[sub["state"] == st]
            if len(ss) == 0:
                continue
            print(f"    {st}: n={len(ss)}  "
                  f"tau={ss['tau_ms'].mean():.1f}±{ss['tau_ms'].std():.1f}ms  "
                  f"peak={ss['peak_cos'].mean():.3f}±{ss['peak_cos'].std():.3f}  "
                  f"auc={ss['auc'].mean():.1f}±{ss['auc'].std():.1f}")


if __name__ == "__main__":
    main()