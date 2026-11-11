"""Spontaneous (pre-stimulus) firing rate per brainstem neuron per state.

Half of the R1.4 test: the CCG says what KIND of cell each brainstem neuron is
(excitatory / inhibitory), this says HOW FAST it fires with nothing being presented, in
each state. Joining the two asks whether inhibitory brainstem neurons ramp their
spontaneous rate in REM, which is what the active-inhibition account predicts.

    revision/outputs/brainstem_baseline_fr.parquet
        subject_expt_probe, cluster_ids, region, state, fr

WHY THIS SCRIPT EXISTS. The parquet it writes had no producer anywhere in the tree - it
was made ad hoc and then read by two notebooks for a result that went into the reviewer
response. The copy it replaces was dated 2026-08-19, which is BEFORE the 2026-09-01/02
prep_PSTHs regeneration, so it was computed on superseded PSTHs as well as on the old
24-animal cohort.

METHOD (matches the Fig. S9 definition of spontaneous rate):
  mean `fr_hz` over the pre-stimulus window [-1, 0) s, per (neuron, state), pooled over
  stimuli. Pooling is UNWEIGHTED because *_perCL_avg.parquet carries no trial-count
  column; that choice reproduces the previous file to a median of 0.003 Hz, so the two
  are comparable. For true trial weighting the source would have to be
  *_perCL_trials.parquet instead - heavier, and not what the published figure used.

Regions come from regions.BRAINSTEM_SET (SC INCLUDED), which is what the previous file
contained. The CCG uses the same single BRAINSTEM_SET (SC included), so a join against
the E/I labels silently drops SC - that is expected, not a bug.

Usage:
    python code/preprocessing/build_brainstem_baseline_fr.py
    DISCO_BASELINE_WIN=-0.5,0 python code/preprocessing/build_brainstem_baseline_fr.py
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code"))
import cohort                                                    # noqa: E402
from regions import BRAINSTEM_SET                                # noqa: E402

DATA_ROOT = Path(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3"))

import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import PSTH_DIR, PSTH_SIBLINGS, REVISION_OUT   # DISCO_ARTIFACT switches these
AVG_GLOB  = str(PSTH_DIR / "*_perCL_avg.parquet")
OUT_DIR   = REVISION_OUT
OUT_PATH  = OUT_DIR / "brainstem_baseline_fr.parquet"
META_PATH = OUT_DIR / "brainstem_baseline_fr.meta.json"

_win = os.environ.get("DISCO_BASELINE_WIN", "-1.0,0.0")
BASE_WIN = tuple(float(x) for x in _win.split(","))
STATES = ["W", "N", "R"]          # the previous file held exactly these
COLS = ["cluster_ids", "region_base", "state", "bin_time", "fr_hz"]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(AVG_GLOB))
    if not files:
        raise SystemExit(f"no avg parquets at {AVG_GLOB}")

    print(f"{len(files)} probes | baseline window {BASE_WIN} s | states {STATES}")
    print(f"brainstem regions: {len(BRAINSTEM_SET)} labels (SC included)")

    out, skipped, t0 = [], [], time.time()
    for i, f in enumerate(files, 1):
        sep = os.path.basename(f).replace("_perCL_avg.parquet", "")
        subject = sep.split("_")[0]
        # vet against cohort.py so an excluded animal cannot enter unnoticed
        prov = cohort.provenance(subject)
        if prov in ("excluded", "unknown"):
            skipped.append((sep, prov))
            continue
        d = pq.read_table(f, columns=COLS).to_pandas()
        d["region_base"] = d["region_base"].astype(str).str.strip()
        d = d[d["region_base"].isin(BRAINSTEM_SET)]
        d = d[d["state"].astype(str).str.strip().isin(STATES)]
        d = d[(d["bin_time"] >= BASE_WIN[0]) & (d["bin_time"] < BASE_WIN[1])]
        if d.empty:
            continue
        g = (d.groupby(["cluster_ids", "state"], observed=True)
               .agg(fr=("fr_hz", "mean"), region=("region_base", "first"))
               .reset_index())
        g.insert(0, "subject_expt_probe", sep)
        out.append(g)
        if i % 50 == 0:
            print(f"  [{i}/{len(files)}] {(time.time()-t0)/60:.1f} min")

    res = pd.concat(out, ignore_index=True)[
        ["subject_expt_probe", "cluster_ids", "state", "fr", "region"]]
    res.to_parquet(OUT_PATH, index=False)

    n_neurons = res.groupby(["subject_expt_probe", "cluster_ids"]).ngroups
    subs = {s.split("_")[0] for s in res.subject_expt_probe.unique()}
    meta = {
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
        "baseline_window_s": list(BASE_WIN),
        "states": STATES,
        "pooling": "unweighted mean of fr_hz over stimuli x bins in the window",
        "regions": "regions.BRAINSTEM_SET (SC included)",
        "n_probes": int(res.subject_expt_probe.nunique()),
        "n_neurons": int(n_neurons),
        "n_subjects": len(subs),
        "n_added_animals": len(subs & set(cohort.SUBJECTS_ADDED)),
        "skipped": [{"insertion": s, "why": w} for s, w in skipped],
    }
    META_PATH.write_text(json.dumps(meta, indent=2))

    print(f"\nwrote {OUT_PATH}")
    print(f"  {len(res):,} rows | {n_neurons:,} neurons | "
          f"{res.subject_expt_probe.nunique()} probes | {len(subs)} animals")
    print(f"  added animals: {sorted(s.split('-')[-1] for s in subs & set(cohort.SUBJECTS_ADDED))}")
    if skipped:
        print(f"  skipped {len(skipped)}: {skipped[:4]}")
    print(f"  median fr by state: "
          f"{res.groupby('state').fr.median().round(2).to_dict()}")
    print(f"  meta -> {META_PATH}")


if __name__ == "__main__":
    main()
