#!/usr/bin/env python
# %% ═══ CONTROL — E/I labels under Lozano's ABSOLUTE significance thresholds ═══
"""Is the brainstem E/I balance an artefact of using a PERCENTILE threshold?

HARVESTED INTO THE REPO. Provenance: revision/rev_B_ccg_lozano_v3.py.

THE CONCERN. build_ei_labels_ccg.py sets the significance cut at the 99th percentile of
our own jitter-corrected peak distribution, which lands at +19.44 / -9.68. Lozano et al.
report +7.04 / -5.00. A percentile rule fixes the FRACTION of pairs that pass (1% per
tail) whatever the data look like, so our connection yield is not an independent quantity
and cannot be compared with theirs. This control applies their numbers directly.

READ THE THRESHOLD NOTE IN build_ei_labels_ccg.py BEFORE INTERPRETING THIS. Two of our
remaining deviations from Lozano inflate the percentile threshold (one peak per pair
rather than one per sign; the +/-6 ms cut applied before the percentile rather than
after). So the +19.44/-9.68 vs +7.04/-5.00 gap is partly OUR construction and not purely
a property of the data -- which makes this control a useful bracket on the answer, not a
verdict on whose number is right.

Nothing is recomputed: pass 1 (the jitter-corrected CCG for every qualifying pair) is
threshold-independent and already stored as *_corr_<regkey>.parquet. This is a pure
reclassification of those stored peaks, so it runs in minutes rather than hours. All the
other Lozano criteria (lag <=6 ms and non-zero, inhibitory half-width >=1.5 ms, excitatory
common-input ratio <=0.25) are applied unchanged, by importing classify() from the repo
producer rather than restating it.

  python code/controls/ccg_absolute_thresholds.py                 # +7.04 / -5.00
  THR_POS=7.04 THR_NEG=5.0 python code/controls/ccg_absolute_thresholds.py

Writes: <SHARED_REVISION_OUT>/brainstem_ei_lozano_v3/
"""
import os, sys, glob, time, pickle
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]              # code/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "preprocessing"))
import config as _cfg
import build_ei_labels_ccg as B          # has a __main__ guard: importing runs nothing

THR_POS = float(os.environ.get("THR_POS", "7.04"))
THR_NEG = float(os.environ.get("THR_NEG", "5.00"))
OUT_DIR = Path(os.environ.get("EI_V3_OUT_DIR",
                              _cfg.SHARED_REVISION_OUT / "brainstem_ei_lozano_v3"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
V2_DIR  = B.OUT_DIR                                     # wherever the producer writes
CENSUS  = B.CENSUS                                      # one definition, from the producer
T0 = time.time()


def main():
    cen = pd.read_csv(CENSUS)
    keep = set(cen.loc[cen.n_brainstem_units >= B.MIN_CENSUS_UNITS, "insertion"])
    corr_files = sorted(V2_DIR.glob(f"*_corr_{B._REGKEY}.parquet"))
    print(f"regkey {B._REGKEY} | {len(corr_files)} stored corr files | "
          f"thresholds +{THR_POS} / -{THR_NEG}\n", flush=True)

    done = miss = 0
    for f in corr_files:
        sep = f.name.replace(f"_corr_{B._REGKEY}.parquet", "")
        if sep not in keep:
            continue
        cache = Path(B.CACHE_DIR) / f"{sep}_spikes_{B._REGKEY}.pkl"
        if not cache.exists():
            miss += 1; continue
        data = pickle.load(open(cache, "rb")); data["sep"] = sep
        corr = pd.read_parquet(f)
        B.OUT_DIR, saved = OUT_DIR, B.OUT_DIR          # steer classify()'s writes
        try:
            B.classify(data, corr, THR_POS, THR_NEG)
        finally:
            B.OUT_DIR = saved
        done += 1

    labs = [pd.read_csv(p) for p in sorted(glob.glob(str(OUT_DIR / "*_neuron_labels.csv")))
            if os.path.basename(p) != "ALL_neuron_labels.csv"]
    if labs:
        A = pd.concat(labs, ignore_index=True)
        A.to_csv(OUT_DIR / "ALL_neuron_labels.csv", index=False)
        ne = int((A.ei == "excitatory").sum()); ni = int((A.ei == "inhibitory").sum())
        na = int((A.ei == "ambiguous").sum())
        print(f"\nabsolute +{THR_POS}/-{THR_NEG}: {ne} exc, {ni} inh, {na} ambiguous "
              f"-> {100*ni/max(ne+ni,1):.0f}% inh   [percentile run: 394/574 = 59% inh]")
    print(f"{done} insertions classified, {miss} missing cache, {(time.time()-T0)/60:.1f}m")


if __name__ == "__main__":
    main()
