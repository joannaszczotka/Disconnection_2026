#!/usr/bin/env python
"""Pre-stimulus delta power per NREM trial, over 1 / 2 / 4 s windows.

HARVESTED from manuscript/revision/build_prestim_delta_windows.py (untracked scratch),
which resolved its output through a fixed path and therefore always read AND wrote the RAW tree. The
numerics are unchanged; only the paths and the reporting are.

WHY THREE WINDOWS. 0.95 s at 100 Hz resolves nothing below ~1.05 Hz, so the 0.5-1 Hz
slow oscillation was absent from a band nominally starting at 0.5 Hz, and the
delta -> arousal relationship came out with the wrong sign. ISI is ~16 s, so longer
windows are free. abs_w4 / rel_w4 are the ones to use (see the prestim-delta memo);
w1 and w2 are kept so the window dependence stays inspectable.

    abs_w*   integrated 0.5-4 Hz power over that window
    rel_w*   the same, divided by integrated 0.5-40 Hz power

ARTIFACT INVARIANCE -- read this before comparing a raw and a masked build.
The measurement window is PRE-stimulus (-4 .. -0.05 s) and the signal is the scoring
LFP zarr on the NFS, which DISCO_ARTIFACT does not touch: the solenoid-offset transient
masked by mask_offset_artifact.py sits at ~197-220 ms POST onset, in the per-probe spike
PSTHs. So a masked build of this product is expected to be numerically IDENTICAL to the
raw one, trial for trial. It is still written under REVISION_OUT/artifact_masked so the
fig5 chain can run end to end inside one artifact tree without silently reaching into
the raw tree for one of its six inputs.

COHORT. Written as a SUPERSET, unfiltered, following the repo convention that cohort is
a read-time filter (config.select_cohort / DISCO_COHORT) and never a second cache. The
per-cohort trial counts are printed so what a downstream filter will keep is visible.

Reads:  <revision_out>/rebuttal_cache/prestim_delta_abs_rel.parquet  (trial list +
        arousal label; NO PRODUCER in the repo -- falls back to the raw tree, and says so)
        <nobak>/<day>/<subject>/scoring_lfp.zarr                     (the LFP itself)
Writes: <revision_out>/rebuttal_cache/prestim_delta_windows.parquet
        <revision_out>/rebuttal_cache/prestim_delta_windows.meta.json

Env: DISCO_ARTIFACT, DISCO_COHORT (reporting only), DISCOFLOW_NOBAK_ROOT.

Run: DISCO_ARTIFACT=masked python code/preprocessing/build_prestim_delta_windows.py
"""
import glob
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xarray as xr
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # put code/ on path
import config as _cfg

# The scoring LFP lives on a DIFFERENT NFS root from the per-CL PSTHs, so it gets its
# own env var rather than being hung off DISCOFLOW_DATA_ROOT.
NOBAK = Path(os.environ.get("DISCOFLOW_NOBAK_ROOT", "/Volumes/npx_nfs/nobak/discoflow"))

WINS = {"w1": (-1.0, -0.05), "w2": (-2.0, -0.05), "w4": (-4.0, -0.05)}
DB, TB = (0.5, 4.0), (0.5, 40.0)

OUT_DIR = Path(_cfg.REVISION_OUT) / "rebuttal_cache"
OUT = OUT_DIR / "prestim_delta_windows.parquet"
META = OUT_DIR / "prestim_delta_windows.meta.json"


def _trial_list():
    """The NREM trial list + arousal label. Masked copy if one exists, else raw."""
    name = "prestim_delta_abs_rel.parquet"
    here = Path(_cfg.REVISION_OUT) / "rebuttal_cache" / name
    raw = Path(_cfg.SHARED_REVISION_OUT) / "rebuttal_cache" / name
    if here.exists():
        return pd.read_parquet(here), str(here), ("masked" if here != raw else "raw")
    if not raw.exists():
        raise FileNotFoundError(
            f"{name} is missing from BOTH {here.parent} and {raw.parent}. It has no "
            "producer in the repo; it is the trial list this script needs.")
    return pd.read_parquet(raw), str(raw), "raw (no masked build; file has no producer)"


def main():
    print(_cfg.describe())
    if OUT.exists():
        raise SystemExit(
            f"REFUSING to overwrite an existing product: {OUT}\n"
            "Existing files under the revision outputs tree are read-only by policy. "
            "Move it aside yourself if a rebuild is genuinely wanted.")

    T, src, prov = _trial_list()
    print(f"\ntrial list: {src}\n  provenance: {prov}\n  {len(T):,} trials, "
          f"{T.subject.nunique()} animals")

    rows, missing = [], []
    for sess, g in T.groupby("sess"):
        sub, day = sess.rsplit("_", 1)[0], sess.rsplit("_", 1)[1]
        zp = glob.glob(str(NOBAK / day / sub / "scoring_lfp.zarr"))
        if not zp:
            missing.append(sess)
            continue
        s = xr.open_zarr(zp[0])
        sig = list(s["signal"].values)
        ci = next((i for i, n in enumerate(sig) if "Deep" in str(n)), 0)
        da = s["lfp"] if "lfp" in s else s[list(s.data_vars)[0]]
        x = (da[ci].values if da.dims[0] == "signal" else da[:, ci].values).astype(np.float64)
        ts = s["time"].values.astype(np.float64)
        fs = 1.0 / np.median(np.diff(ts[:1000]))
        for tt, ar in zip(g.trial_time.values, g.arousal.values):
            r = {"sess": sess, "subject": sub, "trial_time": float(tt), "arousal": int(ar)}
            ok = True
            for k, (a, b) in WINS.items():
                seg = x[np.searchsorted(ts, tt + a):np.searchsorted(ts, tt + b)]
                if len(seg) < 32 or not np.isfinite(seg).all():
                    ok = False
                    break
                f, p = welch(seg, fs=fs, nperseg=len(seg))
                dm = (f >= DB[0]) & (f < DB[1])
                tm = (f >= TB[0]) & (f < TB[1])
                d = np.trapz(p[dm], f[dm])
                tot = np.trapz(p[tm], f[tm])
                if not (np.isfinite(d) and np.isfinite(tot) and tot > 0):
                    ok = False
                    break
                r[f"abs_{k}"] = d
                r[f"rel_{k}"] = d / tot
            if ok:
                rows.append(r)
        print(f"  {sess:42s} {len(rows):,}", flush=True)

    R = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    R.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT}")
    print("trials", len(R), "animals", R.subject.nunique())
    if missing:
        print(f"no scoring_lfp.zarr for {len(missing)} sessions: {sorted(missing)}")

    # what a downstream DISCO_COHORT filter would keep -- the cache itself stays a superset
    kept = _cfg.select_cohort_by(R, subject_col="subject")
    import cohort as _co
    print(f"cohort {_co.COHORT}: {len(kept):,} of {len(R):,} trials, "
          f"{kept.subject.nunique()} of {R.subject.nunique()} animals")

    META.write_text(json.dumps({
        "artifact": _cfg.ARTIFACT,
        "trial_list_source": src,
        "trial_list_provenance": prov,
        "lfp_root": str(NOBAK),
        "windows": {k: list(v) for k, v in WINS.items()},
        "delta_band_hz": list(DB), "total_band_hz": list(TB),
        "n_trials": int(len(R)), "n_animals": int(R.subject.nunique()),
        "sessions_without_lfp": sorted(missing),
        "artifact_invariant": True,
        "note": ("pre-stimulus window on the scoring LFP; DISCO_ARTIFACT masks a "
                 "post-stimulus transient in the spike PSTHs and cannot change this "
                 "product. A masked build is expected to equal the raw one."),
    }, indent=2))
    print(f"wrote {META}")

    # the window-dependence check the original script printed, kept verbatim
    from scipy.stats import wilcoxon
    print("\n%-10s %-6s  Q1     Q2     Q3     Q4    | n  pos  p" % ("window", "meas"))
    for k in WINS:
        for meas in ["abs", "rel"]:
            c = f"{meas}_{k}"
            R["q"] = R.groupby("subject")[c].transform(
                lambda s_: pd.qcut(s_, 4, labels=[1, 2, 3, 4], duplicates="drop"))
            t = R.groupby(["subject", "q"], observed=True).arousal.agg(["mean", "size"]).reset_index()
            piv = t[t["size"] >= 15].pivot(index="subject", columns="q", values="mean").dropna()
            w = wilcoxon(piv[1], piv[4])
            print("%-10s %-6s %.3f  %.3f  %.3f  %.3f | %2d  %2d  %.4g" % (
                k, meas, piv[1].mean(), piv[2].mean(), piv[3].mean(), piv[4].mean(),
                len(piv), int((piv[4] > piv[1]).sum()), w.pvalue))


if __name__ == "__main__":
    main()
