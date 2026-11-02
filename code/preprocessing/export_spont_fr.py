"""
export_baseline_fr.py

Per-neuron baseline (pre-stimulus) firing rate by state, for the Fig S8 stats.
Replicates the figure's data prep
exactly -- same baseline window, same cortical-FSI exclusion, same min-filters --
so the LMM (lmm_baseline_fr.R) runs on identical neurons.

Reads:  data/processed/psth_cache/{cortex,subcort}/group_*.parquet
        data/processed/fsi_clusters.json
Writes: data/r_stats/baseline_fr.csv
        columns: subject, session, neuron_uid, region, family, state, firing_rate
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import R_STATS, PSTH_CACHE        # DISCO_ARTIFACT switches these

REPO_ROOT  = Path(__file__).resolve().parents[2]
# PSTH_CACHE now comes from config (artifact-aware). Hardcoded, a masked run read the
# RAW cache. Under DISCO_ARTIFACT=raw it resolves to the same path as before.
FSI_PATH   = REPO_ROOT / "data" / "processed" / "fsi_clusters.json"
OUT_PATH   = R_STATS / "baseline_fr.csv"

STATE_ORDER = ["W", "N", "R"]
MIN_INSERTIONS, MIN_CLUSTERS = 3, 20

CORTEX = ["VISp","VISpm","VISa","VISam","VISl","SSp","SSs","MOp","MOs","AUD","ACA","RSP"]
THAL   = ["LP","PO","LD","MD","PF","VM","RT","CL","CM","LG","MG","TH","VPM","VPL","VAL","PCN","PVT"]
HIPPO  = ["CA1","CA2","CA3","DG","SUB","POST","HPF","PrOS"]
BG     = ["CP","LS","GP","PAL","SF","SNr","SNc","STR"]
BS     = ["SC","MRN","PAG","MB","APN","NOT","NPC","IC","ZI","RN","PPT","VTA","CS","CUN","RPF","P","PRNc"]
REGION_TO_GROUP = {}
for grp, regs in [("CORTEX",CORTEX),("THALAMUS",THAL),("HIPPOCAMPUS",HIPPO),
                  ("BASAL_GANGLIA",BG),("BRAINSTEM",BS)]:
    for r in regs: REGION_TO_GROUP[r] = grp


def load_baseline():
    dfs = []
    for tier in ("cortex", "subcort"):
        tdir = PSTH_CACHE / tier
        if not tdir.exists():
            print(f"  warning: missing {tdir}"); continue
        for f in sorted(tdir.glob("group_*.parquet")):
            region = f.stem.replace("group_", "")
            df = pd.read_parquet(f, columns=["subject_expt_probe","cluster_ids",
                                             "state","bin_time","fr_hz"])
            df = df[(df["bin_time"] >= -1.0) & (df["bin_time"] < 0.0)]
            df = df[df["state"].isin(STATE_ORDER)]
            if df.empty: continue
            df["region"] = region
            dfs.append(df.groupby(["subject_expt_probe","cluster_ids","state","region"],
                                  as_index=False)["fr_hz"].mean())
    if not dfs: raise RuntimeError(f"No parquets under {PSTH_CACHE}")
    big = pd.concat(dfs, ignore_index=True).rename(columns={"fr_hz": "firing_rate"})
    big = big[big["region"].astype(str) != ""].copy()
    big["firing_rate"] = big["firing_rate"].clip(lower=1e-4)
    big["unique_cluster"] = big["subject_expt_probe"].astype(str) + "_" + big["cluster_ids"].astype(str)
    big["group"] = big["region"].map(REGION_TO_GROUP.get)
    return big.dropna(subset=["group"])


def drop_cortical_fsis(df):
    if not FSI_PATH.exists():
        print(f"  warning: {FSI_PATH} not found, no FSI exclusion"); return df
    raw = json.load(open(FSI_PATH))
    fsi = {(sep, int(c)) for sep, ids in raw.items() for c in ids}
    keys = list(zip(df["subject_expt_probe"].astype(str), df["cluster_ids"].astype(int)))
    is_fsi = pd.Series([k in fsi for k in keys], index=df.index)
    is_ctx = df["group"] == "CORTEX"
    return df[~(is_ctx & is_fsi)].reset_index(drop=True)


def apply_min_filters(df):
    ins = df.groupby("region")["subject_expt_probe"].nunique()
    df = df[df["region"].isin(set(ins[ins >= MIN_INSERTIONS].index))].copy()
    clu = df[df["state"] == "W"].groupby("region")["unique_cluster"].nunique()
    return df[df["region"].isin(set(clu[clu >= MIN_CLUSTERS].index))].copy()


df = apply_min_filters(drop_cortical_fsis(load_baseline()))
out = pd.DataFrame({
    "subject":   df["subject_expt_probe"].astype(str).str.split("_").str[0],
    "session":   df["subject_expt_probe"].astype(str),
    "neuron_uid": df["unique_cluster"].astype(str),
    "region":    df["region"].astype(str),
    "family":    df["group"].astype(str),
    "state":     df["state"].astype(str),
    "firing_rate": df["firing_rate"].astype(float),
})
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT_PATH, index=False)
print(f"wrote {len(out):,} neuron x state rows -> {OUT_PATH}")
print(f"  {out['neuron_uid'].nunique():,} neurons, {out['subject'].nunique()} subjects, "
      f"{out['family'].nunique()} families")
print("  neurons per family (wake):")
for fam, g in out[out['state']=='W'].groupby('family'):
    print(f"    {fam:14s} {g['neuron_uid'].nunique():5d}  ({g['subject'].nunique()} subjects)")