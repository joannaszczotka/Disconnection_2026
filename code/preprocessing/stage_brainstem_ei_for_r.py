"""Stage the brainstem E/I spontaneous-firing table for 17_brainstem_ei_lmm.R.

THE QUESTION THIS EXISTS TO ANSWER. The manuscript states that inhibitory brainstem
neurons show no preferential increase in firing during REM sleep -- neither relative to
wake nor relative to excitatory neurons -- across individual brainstem nuclei. Until now
that claim rested on reading fig. S26 by eye: figS26_brainstem_ei_states.py runs no
inference, and nothing in code/analysis/ touched ei_labels_ccg. This stager plus
17_brainstem_ei_lmm.R put a fitted model behind it.

It is a NULL claim, so the model has to be able to report an interval, not just a
non-significant p. The R script does that; this file only has to produce an input that
cannot bias it.

WHY THIS ONE IS NOT CIRCULAR. 16_snr_rem_direction_lmm.R carries a long warning because
its groups are DEFINED by sign(REM - Wake), so every R-vs-W contrast is circular by
construction. Nothing of the kind applies here: the E/I label comes from monosynaptic
peaks and troughs in cross-correlograms (build_ei_labels_ccg.py), which is a property of
spike TIMING between pairs, not of either neuron's rate in any state. The grouping
variable and the outcome are measured independently, so the state x type interaction is
a clean test.

INPUTS
  data/processed/ei_labels_ccg.parquet          (stage_ei_labels.py)
      986 rows, one per CCG-typed neuron: source (cluster id), sep (subject_expt_probe),
      region, ei in {excitatory, inhibitory, ambiguous}, n_exc, n_inh.
  <revision>/brainstem_baseline_fr.parquet      (build_brainstem_baseline_fr.py)
      27,580 rows: subject_expt_probe, cluster_ids, state in {W,N,R}, fr, region.
      Spontaneous rate, measured away from stimuli, one value per neuron per state.

OUTPUT
  <r_stats>/brainstem_ei/inputs/per_neuron_state.csv

COHORT. Filtered here AND re-filtered in R, matching the pattern in
stage_snr_rem_direction.py: the R-side pass is a no-op that catches a CSV staged under a
different DISCO_COHORT than the run asks for. Note that figS26 deliberately does NOT
filter -- its census of 986 is the unfiltered count, which is defensible for a
classification census but means this table and that figure count different populations.
The printout below states both so the difference is never silent.

ARTIFACT. Spontaneous firing away from stimuli is not touched by the stimulus-offset
mask, which edits only 0.1975-0.3425 s AFTER a stimulus. The output still forks on
DISCO_ARTIFACT so it sits beside every other r_stats input, but raw and masked builds of
this table are expected to be identical.

Usage:
  DISCO_ARTIFACT=masked DISCO_COHORT=standard python code/preprocessing/stage_brainstem_ei_for_r.py
"""

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code"))
import config as _cfg  # noqa: E402

# SHARED_PROCESSED, not PROCESSED, and deliberately: a CCG label is a property of spike
# TIMING between a pair of neurons, computed over the whole recording rather than in any
# stimulus-locked window. The stimulus-offset mask edits only 0.1975-0.3425 s after a
# stimulus, so it cannot change a type call. There is only one build of this file and it
# lives in the shared tree; reading it here is the correct read, not an artifact leak.
EI_PATH = Path(_cfg.SHARED_PROCESSED) / "ei_labels_ccg.parquet"
FR_PATH = Path(_cfg.SHARED_REVISION_OUT) / "brainstem_baseline_fr.parquet"
OUT_DIR = Path(_cfg.R_STATS) / "brainstem_ei" / "inputs"
OUT = OUT_DIR / "per_neuron_state.csv"

STATES = ["W", "N", "R"]


def _split_sep(s):
    """'ANPIX27-Julius_discoflow-day1_imec2' -> (subject, experiment, probe).

    Split from the RIGHT for the probe: both the subject and the experiment contain
    hyphens but no underscores, so the only reliable separators are the two underscores.
    """
    head, probe = str(s).rsplit("_", 1)
    subject, experiment = head.split("_", 1)
    return subject, experiment, probe


def main():
    for p in (EI_PATH, FR_PATH):
        if not p.exists():
            raise SystemExit(f"missing input: {p}")

    ei = pd.read_parquet(EI_PATH)
    fr = pd.read_parquet(FR_PATH)
    print(f"[in] ei_labels_ccg      {len(ei):,} typed neurons  "
          f"({ei.ei.value_counts().to_dict()})")
    print(f"[in] brainstem_baseline {len(fr):,} neuron-state rows")

    ei = ei.rename(columns={"sep": "subject_expt_probe", "source": "cluster_ids"})
    ei["cluster_ids"] = ei.cluster_ids.astype(str)
    fr["cluster_ids"] = fr.cluster_ids.astype(str)

    # region: keep the E/I table's own region. build_brainstem_baseline_fr carries a
    # coarser label (its 'V' rows are not brainstem at all), and the CCG table's region
    # is the one figS26 reports, so the two must not be allowed to disagree.
    d = ei.merge(fr[["subject_expt_probe", "cluster_ids", "state", "fr"]],
                 on=["subject_expt_probe", "cluster_ids"], how="inner")
    print(f"[join] {d.subject_expt_probe.nunique()} probes, "
          f"{len(d):,} neuron-state rows, "
          f"{d.groupby(['subject_expt_probe', 'cluster_ids']).ngroups:,} neurons")

    d = d[d.state.astype(str).isin(STATES)].copy()

    parts = d.subject_expt_probe.map(_split_sep)
    d["subject"] = [p[0] for p in parts]
    d["experiment"] = [p[1] for p in parts]
    d["probe"] = [p[2] for p in parts]
    d["neuron_uid"] = d.subject_expt_probe + "|" + d.cluster_ids

    n_all = d.groupby(["subject_expt_probe", "cluster_ids"]).ngroups
    a_all = d.subject.nunique()

    n0 = len(d)
    d = _cfg.select_cohort_by(d, "subject", "experiment")
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    print(f"[cohort] {n0:,} -> {len(d):,} rows  "
          f"({n_all:,} -> {d.groupby(['subject_expt_probe', 'cluster_ids']).ngroups:,} neurons, "
          f"{a_all} -> {d.subject.nunique()} animals)")
    print("         figS26's published census is the UNFILTERED 986; this table is the "
          "cohort-filtered subset and the two are expected to differ.")

    # Only neurons with all three states can carry a within-neuron state contrast.
    full = (d.groupby("neuron_uid").state.nunique() == len(STATES))
    keep = set(full[full].index)
    n_drop = d.neuron_uid.nunique() - len(keep)
    d = d[d.neuron_uid.isin(keep)].copy()
    if n_drop:
        print(f"[states] dropped {n_drop:,} neurons without all of W/N/R")

    out = d[["subject", "experiment", "probe", "neuron_uid", "region", "ei",
             "state", "fr"]].rename(columns={"fr": "firing_rate"})
    out = out.sort_values(["subject", "probe", "neuron_uid", "state"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    w = out[out.state == "W"]
    print(f"\n[out] {OUT}")
    print(f"      {len(out):,} rows | {w.neuron_uid.nunique():,} neurons | "
          f"{out.subject.nunique()} animals | {out.region.nunique()} nuclei")
    print("      by type: " + ", ".join(
        f"{k} {v:,}" for k, v in w.ei.value_counts().items()))
    per = (w.groupby("region").ei.value_counts().unstack(fill_value=0)
             .assign(n=lambda t: t.sum(axis=1)).sort_values("n", ascending=False))
    print("\n      per nucleus (wake rows, so one per neuron):")
    print(per.head(15).to_string())


if __name__ == "__main__":
    main()
