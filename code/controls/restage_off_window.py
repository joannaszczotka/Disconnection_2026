# %% ═══════ Re-derive has_truncating_off at an arbitrary post-stimulus window ══
"""
Revision utility. Rebuilds the OFF stratification at a DIFFERENT post-stimulus window
without re-running detection, using per_off.csv (every detected OFF in every trial).

Why this exists: POST_STIM_OFF_WIN = (0.05, 0.20) was inherited from the original
off_stratified.py and labels only 26% of NREM trials -- 4.6% of all detected OFFs fall
inside it. It is not a free parameter in the producer, because has_truncating_off is the
stratification variable for figS18b, figS19 and 11_OFF_class_BH_slope_lmm.R. Now that
every onset is stored, the window is a read-time choice and alternatives can be run
SIDE BY SIDE rather than by overwriting.

Two changes vs the producer's labelling:

  1. The window is a parameter (--lo/--hi, default 0-600 ms).
  2. Trials whose OFF was ALREADY ONGOING at stimulus onset are held out as their own
     category (`ongoing_at_stim`) instead of being counted as truncated. The response in
     those trials never had an intact population to start from, so they are pre-empted,
     not truncated -- folding them in conflates two different things.

Writes a staged input tree for one DISCO_VARIANT so the R model can be re-fitted at the
new window while the published 50-200 ms staging stays untouched:

    data/r_stats/<variant>/off_lmm/inputs/
        off_truncation_aligned/{per_trial,time_courses,time_grid}.csv   <- relabelled
        cosine_hybrid_per_trial/...                                     <- copied
        population_classes_v14_200ms_per_trial/...                      <- copied

Run: python code/controls/restage_off_window.py --lo 0 --hi 600 --variant off0600
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code"))
import config as _cfg

KEY = ["subject_expt_probe", "stimulus", "state", "trial_idx"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="quantile_fixed")
    ap.add_argument("--lo", type=float, default=0.0, help="window start, ms")
    ap.add_argument("--hi", type=float, default=600.0, help="window end, ms")
    ap.add_argument("--variant", default="off0600")
    ap.add_argument("--psth-dir", default="/Volumes/npx_nfs/shared_s3/disco-per-cl/psths")
    args = ap.parse_args()

    src = Path(args.psth_dir) / f"off_truncation_aligned__{args.detector}_v2"
    per_trial = pd.read_csv(src / "per_trial.csv")
    per_off   = pd.read_csv(src / "per_off.csv")
    print(f"  source   {src.name}")
    print(f"  per_trial {len(per_trial):,} rows | per_off {len(per_off):,} OFFs")

    # OFF detection is on the pooled population, so per_off has no region column; the
    # labels broadcast across every region row of the same trial.
    win = per_off[(per_off.onset_ms >= args.lo) & (per_off.onset_ms < args.hi)]
    trunc = win[~win.ongoing_at_stim]
    lab = (trunc.sort_values("onset_ms").groupby(KEY)
                .agg(first_off_onset_ms_win=("onset_ms", "first"),
                     n_offs_win=("onset_ms", "size")).reset_index())
    ong = (per_off[per_off.ongoing_at_stim].groupby(KEY).size()
                 .rename("n_ongoing").reset_index())

    out = per_trial.merge(lab, on=KEY, how="left").merge(ong, on=KEY, how="left")
    out["n_offs_win"] = out.n_offs_win.fillna(0).astype(int)
    out["ongoing_at_stim"] = out.n_ongoing.fillna(0).astype(int) > 0
    out = out.drop(columns=["n_ongoing"])

    # Preserve the producer's columns; overwrite the two the model reads.
    out["has_truncating_off_5_200"] = out["has_truncating_off"]
    out["has_truncating_off"] = out.n_offs_win > 0
    out["first_off_onset_ms_5_200"] = out["first_off_onset_ms"]
    out["first_off_onset_ms"] = out["first_off_onset_ms_win"]
    out = out.drop(columns=["first_off_onset_ms_win"])

    print(f"\n  window {args.lo:.0f}-{args.hi:.0f} ms, ongoing-at-stim held out separately:")
    t = out.groupby("state").agg(
        n=("has_truncating_off", "size"),
        pct_off_new=("has_truncating_off", lambda s: 100 * s.mean()),
        pct_off_old=("has_truncating_off_5_200", lambda s: 100 * s.mean()),
        pct_ongoing=("ongoing_at_stim", lambda s: 100 * s.mean()))
    print(t.round(1).to_string())

    # ── stage ────────────────────────────────────────────────────────────
    rs = _cfg.REPO / "data" / "r_stats"
    dst = rs / args.variant / "off_lmm" / "inputs"
    (dst / "off_truncation_aligned").mkdir(parents=True, exist_ok=True)
    out.to_csv(dst / "off_truncation_aligned" / "per_trial.csv", index=False)
    for f in ("time_courses.csv", "time_grid.csv"):
        shutil.copy2(src / f, dst / "off_truncation_aligned" / f)

    main_in = rs / "off_lmm" / "inputs"
    for sub in ("cosine_hybrid_per_trial", "population_classes_v14_200ms_per_trial"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
        for f in (main_in / sub).glob("*.csv"):
            shutil.copy2(f, dst / sub / f.name)

    (dst / "off_truncation_aligned" / "PROVENANCE.txt").write_text(
        f"Re-derived from {src}/per_off.csv by code/controls/restage_off_window.py\n"
        f"Post-stimulus window: {args.lo:.0f}-{args.hi:.0f} ms "
        f"(producer default is 50-200 ms, kept as has_truncating_off_5_200).\n"
        f"Detector: {args.detector}. Trials with an OFF already ongoing at stimulus onset\n"
        f"are flagged `ongoing_at_stim` and are NOT counted as truncating.\n"
        f"Detection itself is unchanged -- only the labelling window differs.\n")
    print(f"\n  staged -> {dst}")


if __name__ == "__main__":
    main()
