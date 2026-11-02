"""Stage the phasic/tonic per-neuron-trial table for the R mixed models.

WHY THIS EXISTS. fig S26 printed a P value on every panel computed from
scipy.stats.ttest_1samp over animal-level differences: nine tests, no random effects,
no FDR. The paper's framework (Statistical methods, "General framework") is mixed
models that respect the nesting, fitted in R, with BH-FDR within a pre-specified
family. This writes the long table those models need; the fitting is
code/analysis/13_phasic_tonic_lmm.R, and figS26 reads the contrasts back.

GRAIN. One row per neuron x labelled REM trial -- the grain the comparison is actually
made at. The previous approach collapsed to one value per animal before testing, which
is conservative but discards the within-animal structure the framework is built to use.

Outcomes staged:
  log2_pre   log2 pre-stimulus rate (+FLOOR), the panel B-F baseline measure
  increment  evoked minus pre-stimulus rate, the panel A "evoked increment"
  is_ongoer / is_newcomer / is_persister   binary, for binomial GLMMs

FAMILY assignment mirrors figS26's GROUP_REGIONS exactly, including pooling the
superior and inferior colliculus layers (SC*, IC*), which are one structure sampled at
different depths. Regions outside those lists are dropped and counted, not silently
discarded.

Reads:  <revision>/rem_pt_classes.parquet   (code/preprocessing/build_rem_pt_classes.py)
Writes: data/r_stats/phasic_tonic/inputs/per_neuron_trial.csv

Run: python code/preprocessing/stage_phasic_tonic_for_r.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as _cfg

FLOOR = 0.01            # matches the baseline-rate floor used elsewhere in the paper

GROUP_REGIONS = {
    "CORTEX":       ["VISp","VISpm","VISa","VISam","VISl","SSp","SSs","MOp","MOs","AUD",
                     "ACA","RSP"],
    "THALAMUS":     ["LP","PO","LD","MD","PF","VM","RT","CL","CM","LG","LGd","MG","MGv",
                     "TH","VPM","VPL","VPLpc","VAL","PCN","PVT"],
    "HIPPOCAMPUS":  ["CA","CA1","CA2","CA3","DG","SUB","POST","HPF","ProS","PrOS"],
    "BASAL_GANGLIA":["CP","LS","LSc","GP","GPe","PAL","SF","SNr","SNc","STR"],
    "BRAINSTEM":    ["SC","SCsg","SCop","SCig","SCiw","SCdg","SCdw","SCzo","MRN","PAG",
                     "MB","APN","NOT","NPC","IC","ZI","RN","PPT","VTA","CS","CUN","RPF",
                     "P","PRNc","INC"],
}
R2G = {r: g for g, rs in GROUP_REGIONS.items() for r in rs}


def pool_colliculi(r):
    r = str(r)
    if r.startswith("SC"):
        return "SC"
    if r.startswith("IC"):
        return "IC"
    return r


def main():
    src = _cfg.REVISION_OUT / "rem_pt_classes.parquet"
    if not src.exists():
        src = _cfg.SHARED_REVISION_OUT / "rem_pt_classes.parquet"
    k = pd.read_parquet(src)
    print(f"read {len(k):,} neuron-trials from {src}")

    k["region"] = k.region.map(pool_colliculi)
    k["family"] = k.region.map(R2G)
    dropped = k.family.isna()
    print(f"  dropped {int(dropped.sum()):,} rows in {k.loc[dropped,'region'].nunique()} "
          f"regions outside the figure's families")
    k = k[~dropped].copy()

    k["subject"] = k.probe.astype(str).str.split("_").str[0]
    k["neuron_uid"] = k.probe.astype(str) + "|" + k.cluster_ids.astype(str)
    k["log2_pre"] = np.log2(k["pre"].astype(float) + FLOOR)
    k["increment"] = k["evk"].astype(float) - k["pre"].astype(float)

    # 0/1, not Python's True/False: R reads those as character and glmer(binomial)
    # fails on a character response -- which is exactly how the ongoer model failed first
    # time round, silently, as a "FAILED" row rather than an error.
    for c in ("is_ongoer", "is_newcomer", "is_persister"):
        k[c] = k[c].astype(bool).astype(int)

    cols = ["subject", "sess", "probe", "neuron_uid", "region", "family", "stimulus",
            "rem_class", "log2_pre", "increment",
            "is_ongoer", "is_newcomer", "is_persister"]
    out_dir = _cfg.R_STATS / "phasic_tonic" / "inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "per_neuron_trial.csv"
    k[cols].to_csv(out, index=False)

    print(f"wrote {out}")
    print(f"  {len(k):,} rows | {k.neuron_uid.nunique():,} neurons | "
          f"{k.subject.nunique()} subjects | {k.family.nunique()} families")
    print(k.groupby(["family", "rem_class"]).size().unstack().to_string())


def stage_auroc():
    """Panel A's AUROC measure, which lives in a different table and a different grain.

    rem_pt_dprime_table_pt4 holds one row per neuron with AUROC computed in wake, tonic
    and phasic REM at MATCHED trial counts -- the matching is why it is a separate
    product and why it is far smaller than the per-trial table. Staged long so the model
    is the same shape as the others: one row per neuron per sub-state.
    """
    src = _cfg.SHARED_REVISION_OUT / "rem_pt_dprime_table_pt4.parquet"
    if not src.exists():
        print(f"  (no {src.name}; AUROC not staged)")
        return
    t = pd.read_parquet(src)
    t["neuron_uid"] = t.probe.astype(str) + "|" + t.cluster_ids.astype(str)
    t["subject"] = t.probe.astype(str).str.split("_").str[0]
    t["sess"] = t.probe.astype(str).str.rsplit("_", n=1).str[0]
    long = pd.concat([
        t.assign(rem_class="tonic",  auroc=t.aucT),
        t.assign(rem_class="phasic", auroc=t.aucP),
    ], ignore_index=True)
    long = long[np.isfinite(long.auroc)]
    cols = ["subject", "sess", "probe", "neuron_uid", "region", "tier", "rem_class",
            "auroc", "n_match"]
    out = _cfg.R_STATS / "phasic_tonic" / "inputs" / "auroc_per_neuron.csv"
    long[cols].to_csv(out, index=False)
    print(f"wrote {out}")
    print(f"  {len(long):,} rows | {long.neuron_uid.nunique():,} neurons | "
          f"{long.subject.nunique()} subjects | median matched trials "
          f"{long.n_match.median():.0f}")


if __name__ == "__main__":
    main()
    stage_auroc()
