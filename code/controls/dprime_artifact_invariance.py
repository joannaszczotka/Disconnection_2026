#!/usr/bin/env python
# %% ═══ CONTROL — is the empirical d' product affected by the stimulus-artifact mask? ═══
"""Proof that empirical_dprime_full.parquet is artifact-INVARIANT.

WHY THIS EXISTS. `_shared_builds.py` resolves seven inputs through `_art()`, and only two
of them have a masked twin. empirical_dprime_full.parquet is one of the five that do not,
so a DISCO_ARTIFACT=masked run silently falls back to the raw tree and every d' figure is
raw under a masked label. The obvious remedy -- build a masked twin -- is the wrong one if
the mask cannot reach the windows d' integrates: it would ship two parquets that differ
only in their name, and nobody downstream could tell which drew the figure.

THE CLAIM. build_empirical_dprime.py integrates

    pre = [-0.15, 0.0)      evk = [0.02, 0.15)

while the stimulus-offset mask edits ~[0.1975, 0.2200]. The nearest edge is 45 ms away, so
the mask cannot enter d'. That is an argument, not a measurement: psths_post_artifact is
masked AND re-smoothed, and a kernel re-applied after the edit spreads it outside the
masked band. This script measures the spread instead of assuming it is small.

MEASURED (2026-10-30, 30 probes): max|diff| in the d' windows is EXACTLY 0.0 -- not small,
zero -- while the edit itself spans [0.1975, 0.3425] on every probe. The re-smoothing
bleeds ~120 ms FORWARD and not at all backward, so the 45 ms margin is never tested.

  CONSEQUENCE: d' needs no masked build. It is computed from the raw per-trial tree on
  purpose and written to SHARED_REVISION_OUT, which does not fork under DISCO_ARTIFACT --
  the same treatment build_ei_labels_ccg.py gets for the same reason.

  NOT invariant, and not covered by this proof: anything integrating past ~197 ms. The
  recruitment metric in _shared_builds._SRC_DPR uses evk = [0, 0.2) and so takes one bin
  inside the edited range; the REM heatmaps span to 0.4 s and are affected throughout.

  python code/controls/dprime_artifact_invariance.py            # 30 probes
  N_PROBES=218 python code/controls/dprime_artifact_invariance.py

Writes: <SHARED_REVISION_OUT>/dprime_artifact_invariance.csv
"""
import os, sys, glob
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as _cfg

RAW = Path(_cfg.PSTH_SIBLINGS)                       # artifact-invariant raw per-trial tree
MSK = RAW.parent / "psths_post_artifact"
N_PROBES = int(os.environ.get("N_PROBES", "30"))
OUT = Path(_cfg.SHARED_REVISION_OUT) / "dprime_artifact_invariance.csv"

# must track build_empirical_dprime.py
PRE_LO, PRE_HI = -0.15, 0.0
EVK_LO, EVK_HI = 0.02, 0.15
COLS = ["cluster_ids", "bin_time", "fr_hz", "trial_idx", "state", "stimulus"]
KEY = ["cluster_ids", "trial_idx", "state", "stimulus", "bin_time"]


def main():
    files = sorted(glob.glob(str(RAW / "*_perCL_trials.parquet")))[:N_PROBES]
    print(f"raw {RAW}\nmasked {MSK}\ncomparing {len(files)} probes\n", flush=True)
    rows = []
    for i, fp in enumerate(files, 1):
        name = os.path.basename(fp)
        mp = MSK / name
        if not mp.exists():
            print(f"  [{i}/{len(files)}] {name}: no masked twin -- skipped"); continue
        a = pd.read_parquet(fp, columns=COLS).set_index(KEY).sort_index()
        b = pd.read_parquet(mp, columns=COLS).set_index(KEY).sort_index()
        if not a.index.equals(b.index):
            print(f"  [{i}/{len(files)}] {name}: INDEX DIFFERS -- not comparable"); continue
        bt = a.index.get_level_values("bin_time").values
        win = ((bt >= PRE_LO) & (bt < PRE_HI)) | ((bt >= EVK_LO) & (bt < EVK_HI))
        d = np.abs(a.fr_hz.values - b.fr_hz.values)
        hit = d > 1e-12
        rows.append(dict(probe=name.replace("_perCL_trials.parquet", ""),
                         n_window_bins=int(win.sum()),
                         max_diff_window=float(np.nanmax(d[win])) if win.any() else np.nan,
                         n_diff_window=int((hit & win).sum()),
                         max_diff_any=float(np.nanmax(d)),
                         edit_lo=float(bt[hit].min()) if hit.any() else np.nan,
                         edit_hi=float(bt[hit].max()) if hit.any() else np.nan))
        r = rows[-1]
        print(f"  [{i}/{len(files)}] {r['probe']}: window max|diff| {r['max_diff_window']:.3e} "
              f"({r['n_diff_window']} bins) | edit spans "
              f"[{r['edit_lo']:.4f}, {r['edit_hi']:.4f}]", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(OUT, index=False)
    bad = int((R.n_diff_window > 0).sum())
    print("\n" + "=" * 72)
    print(f"probes compared      : {len(R)}")
    print(f"max|diff| in d' windows across all probes : {R.max_diff_window.max():.3e}")
    print(f"probes with ANY differing window bin      : {bad}")
    print(f"edit extent (min lo, max hi)              : "
          f"[{R.edit_lo.min():.4f}, {R.edit_hi.max():.4f}]")
    print("=" * 72)
    print("VERDICT: d' is artifact-INVARIANT" if bad == 0 else
          "VERDICT: d' IS affected -- a masked build is required")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
