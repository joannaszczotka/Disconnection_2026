#!/usr/bin/env python
# %% ═══════ Stage the CCG E/I products into the repo tree ═══════════════════
"""Put the brainstem E/I labels where a fresh checkout can actually read them.

THE PROBLEM THIS FIXES. build_ei_labels_ccg.py writes into revision/outputs/, which is a
SIBLING of this repository, untracked by any git and absent from the GIN data repo. Four
notebooks in the public repo read ALL_neuron_labels.csv from there by absolute path, so
the E/I analysis could not be reproduced by anyone but the author -- the same failure
class as regions.py and build_brainstem_census.py, one level up: the data product rather
than the code.

SINGLE SOURCE, DELIBERATELY. This stages brainstem_ei_lozano_v2 and NOTHING else. The
notebooks previously globbed `brainstem_ei_lozano_v2*/ALL_neuron_labels.csv`, whose
trailing `*` also matched brainstem_ei_lozano_v2_snr -- pooling the retired SNr variant
with the main run, duplicating 118 of its 135 rows (3 with a CONFLICTING E/I label), all
of them in MRN/VTA/RN/APN/MB, the reticular nuclei the REM-ramp claim rests on. SNr and
SNc are in BRAINSTEM_SET since 2026-09-17, so the main run types them anyway: filter on
`region`, and keep reporting SNr separately from the reticular nuclei (regions.py header).

ARTIFACT-INVARIANT. E/I comes from whole-recording spike trains, so this writes to
SHARED_PROCESSED, not PROCESSED -- a DISCO_ARTIFACT=masked run must not fork a second copy.

COHORT: none, deliberately. Lozano et al. pool all cohorts because coupled-pair yield is
<1%. Labels are keyed (sep, source), so a downstream merge filters by cohort naturally.

Writes: data/processed/ei_labels_ccg.parquet       one row per CCG-typed neuron
        data/processed/ei_connections_ccg.parquet  one row per significant connection
        data/processed/ei_labels_ccg.PROVENANCE.txt

Run: python code/preprocessing/stage_ei_labels.py
"""
import sys, glob, os, time
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as _cfg

SRC  = Path(os.environ.get("EI_OUT_DIR", _cfg.SHARED_REVISION_OUT / "brainstem_ei_lozano_v2"))
DEST = _cfg.SHARED_PROCESSED
LAB  = DEST / "ei_labels_ccg.parquet"
CONN = DEST / "ei_connections_ccg.parquet"
PROV = DEST / "ei_labels_ccg.PROVENANCE.txt"


def main():
    src_all = SRC / "ALL_neuron_labels.csv"
    if not src_all.exists():
        raise SystemExit(f"no pooled labels at {src_all} -- run build_ei_labels_ccg.py first")
    lab = pd.read_csv(src_all)

    # The pooled file is assembled from the per-sep files of ONE run; re-check here rather
    # than trust it, because this is the copy that ships.
    dup = lab.duplicated(["sep", "source"]).sum()
    if dup:
        raise SystemExit(f"{dup} duplicated (sep, source) rows in {src_all} -- refusing to "
                         f"stage. Rebuild the pooled file from a single run's per-sep files.")

    conns = []
    for f in sorted(glob.glob(str(SRC / "*_connections.csv"))):
        try:
            conns.append(pd.read_csv(f))
        except pd.errors.EmptyDataError:
            continue                        # insertions with zero significant connections
    conn = pd.concat(conns, ignore_index=True) if conns else pd.DataFrame()

    DEST.mkdir(parents=True, exist_ok=True)
    lab.to_parquet(LAB, index=False)
    conn.to_parquet(CONN, index=False)

    ne = int((lab.ei == "excitatory").sum()); ni = int((lab.ei == "inhibitory").sum())
    na = int((lab.ei == "ambiguous").sum())
    PROV.write_text(
        f"ei_labels_ccg.parquet / ei_connections_ccg.parquet\n"
        f"staged {time.strftime('%Y-%m-%d %H:%M')} by code/preprocessing/stage_ei_labels.py\n\n"
        f"source      {SRC}\n"
        f"producer    code/preprocessing/build_ei_labels_ccg.py\n"
        f"gate        code/preprocessing/build_brainstem_census.py (>=10 brainstem units)\n\n"
        f"{len(lab)} CCG-typed neurons across {lab.sep.nunique()} insertions\n"
        f"  excitatory {ne} | inhibitory {ni} | ambiguous {na}  ({100*ni/max(ne+ni,1):.1f}% inh)\n"
        f"{len(conn)} significant connections\n\n"
        f"Thresholds are the 99th percentile of the pooled jitter-corrected peak\n"
        f"prominences (+19.44 / -9.68). See the threshold note in the producer for the two\n"
        f"documented deviations from Lozano et al.'s percentile construction, the measured\n"
        f"size of each, and why the inhibitory majority is not an artefact of either.\n\n"
        f"ONE RUN ONLY -- brainstem_ei_lozano_v2. Do NOT pool with brainstem_ei_lozano_v2_snr\n"
        f"(retired, redundant since SNr/SNc entered BRAINSTEM_SET) or with\n"
        f"brainstem_ei_lozano_v3 (a control at Lozano's absolute thresholds).\n")

    print(f"wrote {LAB}\n      {CONN}\n      {PROV}")
    print(f"{len(lab)} neurons ({ne} exc / {ni} inh / {na} amb), {len(conn)} connections, "
          f"{lab.sep.nunique()} insertions")


if __name__ == "__main__":
    main()
