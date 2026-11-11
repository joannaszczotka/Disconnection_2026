"""Per-unit region inventory: one row per (probe, cluster, histology label).

Feeds fig S3 panel B (code/figures/figS3_recording_coverage.py), which counts the
insertions, sessions and subjects covering each region. Nothing else reads it.

Built from the RAW psths/ tree and written to the SHARED (unforked) revision outputs,
because which region a unit sits in is an ANATOMY fact: the stimulus-offset mask edits
firing rates in a 200-340 ms window and cannot move a unit to a different structure.
The notebook this came from said exactly that in a comment but still wrote through the
artifact-forked REVISION_OUT, which only ever worked because it happened to run under
DISCO_ARTIFACT=raw. Fixed here: the comment and the path now agree.

NO COHORT FILTER IS APPLIED. The inventory is the full superset and cohort selection is
a read-time choice made by the consumer -- figS3_recording_coverage.py applies
cohort.in_cohort itself. Filtering here would bake one cohort into a cache that outlives
the decision.

Harvested 2026-10-31 from notebooks/revision_reply/13_cohort_coverage/
figS3_recording_coverage.ipynb, cell 1.

Inputs:
  <psths>/*_perCL_avg.parquet   (columns subject_expt_probe, cluster_ids, histology only)

Outputs:
  <revision>/figS3_region_inventory.parquet

Run: python code/preprocessing/build_figS3_region_inventory.py [--force]
"""
import argparse
import glob
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as _cfg

OUT = _cfg.SHARED_REVISION_OUT / "figS3_region_inventory.parquet"
COLS = ["subject_expt_probe", "cluster_ids", "histology"]


def build(force=False):
    if OUT.exists() and not force:
        print(f"exists, not rebuilding: {OUT}  (--force to override)")
        return pd.read_parquet(OUT)
    files = sorted(glob.glob(f"{_cfg.PSTH_SIBLINGS}/*_perCL_avg.parquet"))
    if not files:
        raise SystemExit(f"no *_perCL_avg.parquet under {_cfg.PSTH_SIBLINGS}")
    inv = pd.concat([pq.read_table(f, columns=COLS).to_pandas().drop_duplicates()
                     for f in files], ignore_index=True).drop_duplicates()
    inv["histology"] = inv.histology.astype(str).str.strip()
    inv["subject_expt_probe"] = inv.subject_expt_probe.astype(str)
    inv["subject"] = inv.subject_expt_probe.str.split("_").str[0]
    inv["session"] = inv.subject_expt_probe.str.rsplit("_", n=1).str[0]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    inv.to_parquet(OUT, index=False)
    print(f"built from {len(files)} probe files -> {OUT}")
    return inv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    inv = build(ap.parse_args().force)
    print(f"{len(inv):,} units  {inv.subject_expt_probe.nunique()} insertions  "
          f"{inv.session.nunique()} sessions  {inv.subject.nunique()} subjects  "
          f"{inv.histology.nunique()} raw histology labels")
