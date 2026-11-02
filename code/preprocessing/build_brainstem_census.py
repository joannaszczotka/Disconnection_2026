# %% ═══════════ Which insertions carry brainstem units, and how many ═════════
"""Census of brainstem units per insertion. Hard prerequisite of the CCG E/I build.

HARVESTED INTO THE REPO. Provenance: revision/rev_B_brainstem_census.py.

build_ei_labels_ccg.py gates on this file (MIN_CENSUS_UNITS), so without it the E/I
producer cannot run at all -- yet it lived only in revision/, an untracked scratch tree.
That is the same breakage that killed the 2026-09-18 CCG run when regions.py was still
scratch-only, so it is fixed the same way: the producer moves into the repo.

Reads region_base from the per-probe AVG parquets. An earlier version globbed
`*_perCL_kr.csv`, a legacy CSV export that no longer exists in psths/ -- the glob returned
nothing, so the census could not be regenerated at all.

One brainstem definition, from regions.BRAINSTEM_SET -- superior colliculus included.
"SC" alone never matches: region_base leaves subcortical labels uncollapsed, so the
colliculus appears as SCig/SCiw/SCdg/... See regions.py.

COHORT: deliberately none. The census is a pure inventory of what was recorded, and the
E/I analysis that consumes it pools all cohorts on purpose (Lozano et al. do the same,
because the coupled-pair yield is <1%). Cohort filtering happens downstream, on the
per-neuron labels.

ARTIFACT: invariant. region_base and cluster identity do not move with the stimulus-time
mask, so this reads the shared psths/ tree and writes outside the artifact fork.

Writes: <SHARED_REVISION_OUT>/brainstem_census.csv
        (insertion, n_brainstem_units, n_pons, n_medulla, regions)

Run: python code/preprocessing/build_brainstem_census.py
"""
import os, glob, sys
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # code/ on path
import config as _cfg
from regions import BRAINSTEM_SET, PONS_SET, MEDULLA_SET

SET   = BRAINSTEM_SET
# PSTH_SIBLINGS, not PSTH_DIR: artifact-invariant, so always the shared psths/ tree.
GLOB  = os.environ.get("DISCO_PSTH_GLOB",
                       str(_cfg.PSTH_SIBLINGS / "*_perCL_avg.parquet"))
OUT   = Path(os.environ.get("EI_CENSUS",
                            _cfg.SHARED_REVISION_OUT / "brainstem_census.csv"))
OUT.parent.mkdir(parents=True, exist_ok=True)

def main():
    files = sorted(glob.glob(GLOB))
    if not files:
        raise SystemExit(f"no parquets matched {GLOB}")
    print(f"scanning {len(files)} insertions | ({len(SET)} region labels)\n", flush=True)

    rows = []
    for i, f in enumerate(files, 1):
        name = os.path.basename(f).replace("_perCL_avg.parquet", "")
        d = pq.read_table(f, columns=["cluster_ids", "region_base"]).to_pandas()
        d = d.drop_duplicates("cluster_ids")
        d["region_base"] = d["region_base"].astype(str).str.strip()
        bs = d[d["region_base"].isin(SET)]
        rows.append(dict(insertion=name, n_brainstem_units=int(len(bs)),
                         n_pons=int(d["region_base"].isin(PONS_SET).sum()),
                         n_medulla=int(d["region_base"].isin(MEDULLA_SET).sum()),
                         regions=",".join(sorted(bs["region_base"].unique()))))
        if i % 40 == 0: print(f"  [{i}/{len(files)}]", flush=True)

    res = pd.DataFrame(rows).sort_values("n_brainstem_units", ascending=False)
    res.to_csv(OUT, index=False)
    tot = int(res.n_brainstem_units.sum())
    print(f"\nwrote {OUT}")
    print(f"TOTAL brainstem units: {tot:,} across {int((res.n_brainstem_units>0).sum())} insertions")
    print(f"  pons {int(res.n_pons.sum()):,} | medulla {int(res.n_medulla.sum()):,}")
    print(f"  insertions with >=10 (the CCG gate): {int((res.n_brainstem_units>=10).sum())}")
    print(f"\nTop 12:\n{res.head(12)[['insertion','n_brainstem_units','n_pons','n_medulla']].to_string(index=False)}")


if __name__ == "__main__":
    main()
