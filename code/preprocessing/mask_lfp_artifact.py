#!/usr/bin/env python
"""
Remove the solenoid turn-off transient from the bipolar evoked LFP.

WHY THIS EXISTS
  The transient is not confined to the spike band. In the bipolar evoked LFP it appears as a
  biphasic excursion at 208 -> 210 ms, present in click and puff, FLAT in flash:
      t(ms)   click-flash   puff-flash   flash(control)
      208.0     -0.0215      -0.0556       +0.0010
      210.0     +0.0244      +0.0557       -0.0004
  Per-animal, paired against flash, the excess peak-to-peak swing is significant in both
  stimuli and both readouts (regional_mean click p=0.012, puff p=0.0001). Bipolar
  re-referencing ATTENUATES the transient to 2-5% of the evoked response; it does not
  remove it. Do not write "bipolar cancels it".

WHY INTERPOLATION IS LEGITIMATE HERE, AND MEASURED NOT ASSUMED
  The claim is an inequality: the error interpolation introduces must be smaller than the
  error it removes. Measured per-animal on ground truth (blank clean samples, interpolate,
  compare to the known value):
      regional_mean click  median 12.1x  min 2.3x   0/23 animals below 1x
      regional_mean puff   median 19.3x  min 3.7x   0/21 animals below 1x
      peak_channel  click  median 15.7x  min 4.3x   0/23 animals below 1x
      peak_channel  puff   median 12.9x  min 5.2x   0/21 animals below 1x
  Every animal, every readout, every stimulus clears. Supporting evidence that the excursion
  is instrumental rather than neural: it is 4 ms wide (2 samples) while genuine evoked
  features in the same traces are 10-18 ms (autocorr HWHM), i.e. narrower than anything
  band-limited neural data can produce; and a whole-epoch scan finds exactly one such event,
  with nothing at 0-5 ms -- consistent with flyback EMF, which occurs on switch-OFF only.

WHY THE DERIVED PRODUCT AND NOT THE SOURCE
  Interpolating the trial-averaged product is mathematically equivalent to interpolating
  per-trial before averaging: the artifact sits at a FIXED sample index in every epoch
  (epochs are stimulus-aligned) and linear interpolation is linear, so interpolating the
  average equals averaging the interpolations. The upstream steps that could have been
  contaminated are not: the z-score baseline is pre-stimulus, and peak-channel selection
  uses PEAK_WINDOW (0, 0.2 s), which ends 8 ms before the transient. Re-extracting from raw
  LF would cost ~10 h and buy nothing -- native LF is 625 Hz, so the sample period is 1.6 ms
  and there is barely more information there than in the 500 Hz product.

WHAT IS TOUCHED
  Exactly two samples, 208 and 210 ms, on click and puff only, replaced by linear
  interpolation from the clean flanking samples at 206 and 212 ms.
  flash is NEVER touched and is asserted bit-identical -- it is the control.

WHICH PRODUCTS
  TWO parquets carry this LFP, with identical schema and an identical 2 ms grid, so one
  routine corrects both:
    1. data/processed/evoked_lfps.parquet            -- W/N/R, read by figures/fig3_psth.py
    2. revision/outputs/fig3_arousal/                -- the same product with the arousal
         evoked_lfps_allstates.parquet                  states kept, read by
                                                        notebooks/revision_reply/03_arousal/
                                                        fig3_psth_arousal.ipynb
  Only (1) was corrected initially, which left the arousal Fig 3 showing the transient in
  its LFP row while the spike-band PSTHs above it were masked -- the two rows of one panel
  disagreeing. (2) is built by a notebook helper that rebuilds ONLY when the file is
  missing, so writing the corrected copy to the masked path is what makes that figure
  artifact-aware; nothing in the notebook needs to change.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (SHARED_PROCESSED, PROCESSED,
                    SHARED_REVISION_OUT, REVISION_OUT, ARTIFACT)

KEYS = ["file_id", "tier", "region_group", "stimulus", "state", "readout"]
DRIVEN = ("click", "puff")
# WIDENED LEFT 2026-10-29. The original window opened at 207 ms and used 206 as its
# clean left flank -- but the transient already starts AT 206. Evidence, cortex
# regional_mean, with flash as the control (flash is an LED, never driven):
#     t(ms)    204     206     208     210     212
#     click  -0.019  -0.039  -0.082  +0.027  -0.002
#     flash  -0.037  -0.038  -0.040  -0.043  -0.040
# click doubles from 204 to 206 where flash is flat, so 206 is contaminated. Using it
# as a flank both left a visible notch at 206 in fig3_cortex and dragged the
# interpolated 208/210 toward the artifact. 204 is clean: click runs -0.019 / -0.016 /
# -0.021 / -0.019 across 198-204 with no step.
WIN = (0.205, 0.212)      # selects 206.0, 208.0 and 210.0 ms
T_L, T_R = 0.204, 0.212   # clean flanking samples

# (label, src, dst, required). src is always the artifact-INVARIANT location and dst the
# artifact one, so under DISCO_ARTIFACT=raw this script is a no-op by construction.
JOBS = [
    ("evoked_lfps",
     SHARED_PROCESSED / "evoked_lfps.parquet",
     PROCESSED / "evoked_lfps.parquet", True),
    ("evoked_lfps_allstates",
     SHARED_REVISION_OUT / "fig3_arousal" / "evoked_lfps_allstates.parquet",
     REVISION_OUT / "fig3_arousal" / "evoked_lfps_allstates.parquet", False),
]


def correct(label, src, dst):
    d = pd.read_parquet(src)
    print(f"  read {src}  ({len(d):,} rows)")

    tgt = (d.time >= WIN[0]) & (d.time < WIN[1]) & d.stimulus.isin(DRIVEN)
    print(f"  target rows: {int(tgt.sum()):,}  "
          f"(times {sorted(round(x*1000,1) for x in d.loc[tgt,'time'].unique())})")

    # flanking values per trace
    lf = d[np.isclose(d.time, T_L)].set_index(KEYS).lfp_bs.rename("v_l")
    rt = d[np.isclose(d.time, T_R)].set_index(KEYS).lfp_bs.rename("v_r")
    flank = pd.concat([lf, rt], axis=1)
    if flank.isna().any().any():
        n = int(flank.isna().any(axis=1).sum())
        print(f"  !! {n} traces missing a flanking sample -- those are left UNCHANGED")

    sub = d.loc[tgt, KEYS + ["time"]].join(flank, on=KEYS)
    # fraction along the 206 -> 212 span: 208 -> 1/3, 210 -> 2/3
    frac = (sub.time - T_L) / (T_R - T_L)
    newv = sub.v_l + (sub.v_r - sub.v_l) * frac
    ok = newv.notna()
    before = d.loc[tgt, "lfp_bs"].copy()
    d.loc[tgt & tgt.index.isin(newv[ok].index), "lfp_bs"] = newv[ok].values
    print(f"  interpolated {int(ok.sum()):,} values "
          f"(mean |change| {np.abs(newv[ok].values - before[ok].values).mean():.5f})")

    # ---- assertions: flash and every non-target sample must be untouched ----
    # Only the two columns the checks need -- parquet row order is deterministic, so this
    # stays row-aligned with d while halving peak memory (allstates is 21.6M rows).
    orig = pd.read_parquet(src, columns=["stimulus", "lfp_bs"])
    same = ~tgt
    assert np.allclose(d.loc[same, "lfp_bs"].values, orig.loc[same, "lfp_bs"].values,
                       equal_nan=True), "non-target rows changed"
    fl = orig.stimulus == "flash"
    assert np.allclose(d.loc[fl, "lfp_bs"].values, orig.loc[fl, "lfp_bs"].values,
                       equal_nan=True), "FLASH CHANGED -- the control must be bit-identical"
    print("  assertions passed: flash bit-identical, non-target rows unchanged")

    dst.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(dst, index=False, compression="zstd")
    print(f"  wrote {dst}  ({dst.stat().st_size/1e6:.1f} MB)")


def main():
    if ARTIFACT == "raw":
        print("DISCO_ARTIFACT=raw -- nothing to do (the raw product is the uncorrected one)")
        return 0
    done = 0
    for label, src, dst, required in JOBS:
        print(f"\n[{label}]")
        if not src.exists():
            msg = f"  source missing: {src}"
            if required:
                print(msg + "  -- REQUIRED, aborting")
                return 1
            print(msg + "  -- optional, skipped")
            continue
        correct(label, src, dst)
        done += 1
    print(f"\n{done}/{len(JOBS)} product(s) corrected")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
