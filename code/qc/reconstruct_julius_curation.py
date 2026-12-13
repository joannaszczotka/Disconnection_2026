"""Rebuild ANPIX27-Julius's lost curation labels from the published PSTH output.

WHY
---
Julius's `cluster_group.tsv` is header-only for all 6 probes, and `cluster_info.tsv`'s
`group` column is entirely NaN, so SpikeInterface exposes `quality` as all-NaN. Because
`refine_clusters(..., include_nans=True)` filters "only when the property has a valid
value", an all-NaN column silently converts {"quality": {"good"}} into "keep everything":
imec0 yields 342 clusters instead of the published 54. The only signal is a buried numpy
FutureWarning. Julius is the sole affected animal — 177 of 183 probes have populated
curation; the 6 empty ones are all his, all dated 2023-04-25, which suggests his sorting
directory was restored from an older uncurated copy after the published run (2026-03-14).

The sorting itself is intact: every one of the 826 published cluster IDs still exists in
the current sorting, with unchanged numbering. So the published output IS the surviving
record of which clusters passed curation, and we can rebuild a usable label file from it.

HONEST LIMITATION
-----------------
The published set is (quality == "good") AND (firing_rate > 0.05 Hz). We cannot separate
those two conditions after the fact, so a cluster that was curated "good" but fell below
the rate threshold is written here as "mua". The reconstructed labels are therefore NOT
identical to the original curation — but the SELECTION they produce is identical, which is
what reproducibility requires. KSLabel is not a substitute: it agrees with only 36 of
imec0's 54 published clusters.

Writes the TSVs into the repo, not into the data tree. Installing them into the sorting
directories is a separate, deliberate step.

Run:  python code/qc/reconstruct_julius_curation.py
      Writes the rebuilt cluster_group.tsv files and reconstruction_manifest.csv.
"""
import os
from pathlib import Path

import pandas as pd

DATA_ROOT = Path(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3"))
PUBLISHED = DATA_ROOT / "disco-per-cl" / "psths" / "psths_beforestimtimescorr"
REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "code" / "reconstructed_curation"

SUBJECT, EXPERIMENT = "ANPIX27-Julius", "discoflow-day1"
PROBES = ["imec0", "imec1", "imec2", "imec3", "imec4", "imec5"]


def sorter_output(probe):
    return (DATA_ROOT / EXPERIMENT / "full" / SUBJECT / f"sorting.{probe}"
            / "si_output" / "sorter_output")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for probe in PROBES:
        pub_f = PUBLISHED / f"{SUBJECT}_{EXPERIMENT}_{probe}_perCL_avg.csv"
        info_f = sorter_output(probe) / "cluster_info.tsv"
        if not (pub_f.exists() and info_f.exists()):
            print(f"[skip] {probe}: missing published output or cluster_info.tsv")
            continue

        published = set(pd.read_csv(pub_f, usecols=["cluster_ids"]).cluster_ids.unique())
        info = pd.read_csv(info_f, sep="\t")
        all_ids = info.cluster_id.tolist()

        missing = published - set(all_ids)
        if missing:
            raise SystemExit(f"{probe}: {len(missing)} published clusters absent from the "
                             f"current sorting — numbering has changed, cannot reconstruct")

        # EVERY cluster must appear: one omitted here would come back as NaN quality and
        # be kept by include_nans, defeating the whole point.
        out = pd.DataFrame({
            "cluster_id": all_ids,
            "group": ["good" if c in published else "mua" for c in all_ids],
        })
        dest = OUT / f"{SUBJECT}_{EXPERIMENT}_{probe}_cluster_group.tsv"
        out.to_csv(dest, sep="\t", index=False)

        n_good = int((out.group == "good").sum())
        assert n_good == len(published), f"{probe}: {n_good} good vs {len(published)} published"
        rows.append((probe, len(all_ids), n_good, len(published)))
        print(f"  {probe}: {len(all_ids):5d} clusters -> {n_good:4d} good "
              f"(published {len(published)})  {dest.name}")

    man = pd.DataFrame(rows, columns=["probe", "n_clusters", "n_good", "n_published"])
    man.to_csv(OUT / "reconstruction_manifest.csv", index=False)
    print(f"\ntotal good: {man.n_good.sum()} (published {man.n_published.sum()})")
    print(f"wrote {len(rows)} files + reconstruction_manifest.csv to {OUT}")


if __name__ == "__main__":
    main()
