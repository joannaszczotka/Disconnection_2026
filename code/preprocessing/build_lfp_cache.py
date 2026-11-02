"""
Build a single processed evoked-LFP parquet from the raw evoked_lfps_*.csv files.

For each recording (file_id), maps the `structure` label to either a cortical
or subcortical region group (using the same rules as build_psth_cache.py),
filters to the relevant stimuli and states, and baseline-subtracts the LFP
using a fixed pre-stimulus window. The result is one parquet that the figure
script reads instead of looping through the per-recording CSVs at render time.

Inputs:
    DATA_ROOT/disco-per-cl/psths/evoked_lfps_bipolar/evoked_lfps_*.csv

Output:
    data/processed/evoked_lfps.parquet
        Columns: file_id, tier, region_group, stimulus, state, time, lfp_bs

DATA_ROOT can be overridden via DISCOFLOW_DATA_ROOT.
"""

import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ─── Paths ────────────────────────────────────────────────────────────────
DATA_ROOT = Path(os.environ.get(
    "DISCOFLOW_DATA_ROOT",
    "/Volumes/npx_nfs/shared_s3",
))
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import PSTH_DIR, PSTH_SIBLINGS, SHARED_PROCESSED   # DISCO_ARTIFACT switches these
# The per-probe bipolar LFP is produced once, from the LF band, and the spike-band
# mask does not touch it -- so it is read from PSTH_SIBLINGS (always the raw psths/
# tree) rather than from PSTH_DIR.
LFP_BASE_DIR = PSTH_SIBLINGS / "evoked_lfps_bipolar"
LFP_GLOB = str(LFP_BASE_DIR / "evoked_lfps_*.csv")

REPO_ROOT = Path(__file__).resolve().parents[2]
# This is the RAW staging, hence SHARED_PROCESSED rather than PROCESSED.
#
# NB "artifact-invariant" was the old justification for that choice and it is WRONG --
# the solenoid turn-off transient IS present in the bipolar evoked LFP (biphasic at
# 208 -> 210 ms, significant per-animal in click and puff, flat in flash; bipolar
# attenuates it to 2-5% of the evoked response but does not remove it). The corrected
# copy under PROCESSED/artifact_masked/ is made from THIS file by
# preprocessing/mask_lfp_artifact.py, so the order is: build_lfp_cache -> mask_lfp_artifact.
# Re-running this script alone leaves the masked copy stale.
OUTPUT_PATH = SHARED_PROCESSED / "evoked_lfps.parquet"

# ─── Constants ────────────────────────────────────────────────────────────
STATES = ["W", "N", "R"]
STIMS = ("flash", "click", "puff")

# Time range to keep (saves disk; figure window is (-0.2, 0.6))
TIME_MIN, TIME_MAX = -0.5, 1.0

# Pre-stimulus window for baseline subtraction
BASELINE_WIN = (-0.20, -0.05)

# LFP column candidates (auto-detected; first match wins)
LFP_COL_CANDIDATES = ["zscore_LFP", "mean_LFP"]

# ─── Region rules — must match build_psth_cache.py ────────────────────────
# Duplicated rather than imported because keeping each preprocessing script
# self-contained makes them easier to read independently. If you change one,
# change the other.
CORTEX_RULES = {
    "VISpm": [r"^VISpm"],
    "VISam": [r"^VISam"],
    "VISp":  [r"^VISp"],
    "VISa":  [r"^VISa"],
    "VISl":  [r"^VISl"],
    "VISrl": [r"^VISrl"],
    "RSP":   [r"^RSP"],
    "MOp":   [r"^MOp"],
    "MOs":   [r"^MOs"],
    "ACA":   [r"^ACA"],
    "SSp":   [r"^SSp"],
}

SUBCORT_RULES = {
    "CA1":  [r"^CA1"],   "CA2":  [r"^CA2"],   "CA3":  [r"^CA3"],
    "DG":   [r"^DG"],    "HPF":  [r"^HPF"],   "SUB":  [r"^SUB"],
    "POST": [r"^POST"],
    "CP":   [r"^CP"],    "SNr":  [r"^SNr"],   "SNc":  [r"^SNc"],
    "LS":   [r"^LS"],    "STR":  [r"^STR"],   "GP":   [r"^GP"],
    "PAL":  [r"^PAL"],   "SF":   [r"^SF$"],
    "MB":   [r"^MB"],    "VTA":  [r"^VTA"],   "SC":   [r"^SC(?!O)"],
    "MRN":  [r"^MRN"],   "IC":   [r"^IC"],    "APN":  [r"^APN"],
    "PPT":  [r"^PPT"],   "RN":   [r"^RN"],    "RPF":  [r"^RPF"],
    "PAG":  [r"^PAG"],   "NOT":  [r"^NOT"],   "NPC":  [r"^NPC"],
    "CS":   [r"^CS$"],   "PRNc": [r"^PRNc"],  "P":    [r"^P$"],
    "CUN":  [r"^CUN"],
    "LP":   [r"^LP$"],   "MD":   [r"^MD$"],   "VAL":  [r"^VAL"],
    "PO":   [r"^PO$"],   "LG":   [r"^LG"],    "MG":   [r"^MG"],
    "VPM":  [r"^VPM"],   "VPL":  [r"^VPL"],   "LD":   [r"^LD$"],
    "RT":   [r"^RT$"],   "VM":   [r"^VM$"],   "CL":   [r"^CL$"],
    "CM":   [r"^CM$"],   "PF":   [r"^PF$"],   "PCN":  [r"^PCN"],
    "PVT":  [r"^PVT"],
    "CUL":  [r"^CUL"],   "CENT": [r"^CENT"],  "CB":   [r"^CB"],
    "ZI":   [r"^ZI"],    "LH":   [r"^LH$"],   "MH":   [r"^MH$"],
}


# ─── Region assignment ────────────────────────────────────────────────────
def map_structure(label, rules):
    """Return matching region group, or None."""
    if pd.isna(label):
        return None
    s = str(label).strip()
    for grp, pats in rules.items():
        if any(re.match(p, s) for p in pats):
            return grp
    return None


def assign_tier_and_group(structure_series):
    """Assign each row to (tier, region_group); both None if no match."""
    tiers = []
    groups = []
    for label in structure_series:
        cx = map_structure(label, CORTEX_RULES)
        if cx is not None:
            tiers.append("cortex")
            groups.append(cx)
            continue
        sb = map_structure(label, SUBCORT_RULES)
        if sb is not None:
            tiers.append("subcort")
            groups.append(sb)
            continue
        tiers.append(None)
        groups.append(None)
    return tiers, groups


# ─── LFP column detection ─────────────────────────────────────────────────
def detect_lfp_column(path):
    cols = pd.read_csv(path, nrows=0).columns.tolist()
    for c in LFP_COL_CANDIDATES:
        if c in cols:
            return c, cols
    fallback = [c for c in cols if "LFP" in c.upper()]
    if fallback:
        return fallback[0], cols
    return None, cols


# ─── Main ─────────────────────────────────────────────────────────────────
def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    paths = sorted(glob.glob(LFP_GLOB))
    if not paths:
        raise RuntimeError(f"No LFP files found at: {LFP_GLOB}")
    print(f"Found {len(paths)} LFP files")

    chunks = []
    for i, p in enumerate(paths, 1):
        vcol, cols = detect_lfp_column(p)
        if vcol is None:
            print(f"  SKIP {os.path.basename(p)}: no LFP column")
            continue

        usecols = [c for c in ["structure", "stimulus", "state", "time",
                               "readout", vcol]
                   if c in cols]
        if len(usecols) < 6:
            print(f"  SKIP {os.path.basename(p)}: missing required columns "
                  f"(found {usecols})")
            continue

        fn = os.path.basename(p)
        m = re.match(r"evoked_lfps_(.+)\.csv$", fn)
        file_id = m.group(1) if m else fn.replace(".csv", "")

        df = pd.read_csv(p, usecols=usecols)
        df["stimulus"] = df["stimulus"].astype(str).str.strip().str.lower()
        df["state"] = df["state"].astype(str).str.strip()
        df["time"] = pd.to_numeric(df["time"], errors="coerce")
        df[vcol] = pd.to_numeric(df[vcol], errors="coerce")
        df = df[np.isfinite(df["time"]) & np.isfinite(df[vcol])]
        df = df[df["stimulus"].isin(STIMS) & df["state"].isin(STATES)]
        df = df[(df["time"] >= TIME_MIN) & (df["time"] <= TIME_MAX)]
        if df.empty:
            continue

        tiers, groups = assign_tier_and_group(df["structure"])
        df["tier"] = tiers
        df["region_group"] = groups
        df = df.dropna(subset=["region_group"]).copy()
        if df.empty:
            continue

        df = df.rename(columns={vcol: "lfp"})
        df["file_id"] = file_id
        df["time"] = df["time"].round(4)

        # Aggregate any duplicate (file × region × stim × state × readout × time)
        # rows (averaged across recording sites within one probe per readout)
        df = df.groupby(
            ["file_id", "tier", "region_group", "stimulus", "state",
             "readout", "time"],
            as_index=False,
        )["lfp"].mean()

        chunks.append(df)

        if i % 20 == 0:
            print(f"  {i}/{len(paths)} files processed")

    if not chunks:
        raise RuntimeError("No usable LFP data found.")

    lfp = pd.concat(chunks, ignore_index=True)
    print(f"\nMerged: {len(lfp):,} rows from {lfp['file_id'].nunique()} recordings")
    print(f"  Tiers: {lfp.groupby('tier').size().to_dict()}")
    print(f"  Regions: {lfp['region_group'].nunique()}")

    # Per-recording baseline (within file × region × stim × state × readout)
    base = (
        lfp[(lfp["time"] >= BASELINE_WIN[0]) & (lfp["time"] <= BASELINE_WIN[1])]
        .groupby(["file_id", "tier", "region_group", "stimulus", "state",
                  "readout"], as_index=False)["lfp"]
        .mean()
        .rename(columns={"lfp": "baseline"})
    )

    lfp = lfp.merge(
        base,
        on=["file_id", "tier", "region_group", "stimulus", "state", "readout"],
        how="left",
    )
    lfp["lfp_bs"] = lfp["lfp"] - lfp["baseline"]

    # Keep only the baseline-subtracted column (smaller file)
    out = lfp[[
        "file_id", "tier", "region_group", "stimulus", "state", "readout",
        "time", "lfp_bs",
    ]].copy()
    out.to_parquet(OUTPUT_PATH, index=False)

    print(f"\nSaved: {OUTPUT_PATH}")
    print(f"  {len(out):,} rows, {out.memory_usage(deep=True).sum() / 1e6:.1f} MB in-memory")


if __name__ == "__main__":
    main()