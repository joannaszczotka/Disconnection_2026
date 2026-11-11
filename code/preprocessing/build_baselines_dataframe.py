"""
Build baseline-firing-rate dataframes for the LMM analysis (Fig S10, Table S3).

For each (state, stimulus) combination:
    - Computes 1-s pre-stimulus baseline firing rate per cluster from the
      *_perCL_avg.parquet files
    - Maps each cluster's histology label to one of six anatomical families
      (Cortex, Thalamus, Hippocampus, Basal_Ganglia, Brainstem, Cerebellum)
    - Excludes FSI clusters from all families *except* Thalamus
    - Merges with the unified responder lookup to tag is_responder
    - Saves a CSV to data/r_stats/baseline/

Also produces a pooled "all" variant per state, where a cluster is flagged
as a responder if it responded to *any* stimulus.

Inputs:
    DATA_ROOT/disco-per-cl/psths/*_perCL_avg.parquet
    DATA_ROOT/disco-per-cl/psths/unified_responder_lookup.parquet
    DATA_ROOT/disco-per-cl/psths/fsi_clusters.json

Outputs:
    data/r_stats/baseline/baseline_fr_{state}_{stim}.csv     (3 states x 3 stims)
    data/r_stats/baseline/baseline_fr_{state}_all.csv        (3 states, pooled)

Schema:
    subject, session, cluster_id, region, family,
    baseline_hz, is_responder, state, stimulus

DATA_ROOT can be overridden via DISCOFLOW_DATA_ROOT.
"""

import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ─── Paths ──────────────────────────────────────────────────────────────────
DATA_ROOT = Path(os.environ.get(
    "DISCOFLOW_DATA_ROOT",
    "/Volumes/npx_nfs/shared_s3",
))
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import PSTH_DIR, PSTH_SIBLINGS, R_STATS   # DISCO_ARTIFACT switches these

# ── responder variant selection ───────────────────────────────────────────────
# detect_responders.py writes one lookup per variant, suffixed the same way:
#   DISCO_SIGNAL = fr_hz (default) | spike_count      -> "" | "_raw"
#   DISCO_FDR    = bh    (default) | none             -> "" | "_nofdr"
# Without this the three robustness variants have no consumer at all. Outputs are
# suffixed to match, so variants never overwrite the primary result.
_SIGNAL = os.environ.get("DISCO_SIGNAL", "fr_hz").lower()
_FDR    = os.environ.get("DISCO_FDR", "bh").lower()
_SUFFIX = ("" if _SIGNAL == "fr_hz" else "_raw") + ("" if _FDR == "bh" else "_nofdr")

RESPONDERS_PQ = PSTH_DIR / f"unified_responder_lookup{_SUFFIX}.parquet"
AVG_GLOB = str(PSTH_DIR / "*_perCL_avg.parquet")
FSI_PATH = PSTH_SIBLINGS / "fsi_clusters.json"   # static input, not regenerated

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = R_STATS / "baseline"

# ─── Constants ──────────────────────────────────────────────────────────────
STATES = ["W", "N", "R", "Arousal from N", "Arousal from R"]   # SUPERSET: keep native arousal states
STIMS = ["flash", "click", "puff"]

# 1-s pre-stimulus window for baseline FR
BASE_LO = -1.0
BASE_HI = 0.0

# ─── Region → family rules ──────────────────────────────────────────────────
# Coarser grouping than the region_group rules used elsewhere — these collapse
# the canonical region groups into 6 anatomical families for the LMM analysis.
FAMILY_RULES = {
    "Cortex": [
        r"^VISp", r"^VISpm", r"^VISam", r"^VISa", r"^VISl",
        r"^RSP", r"^MOp", r"^MOs", r"^ACA", r"^SSp",
    ],
    "Thalamus": [
        r"^LP$", r"^MD$", r"^VAL", r"^PO$", r"^LG", r"^MG",
        r"^VPM", r"^VPL", r"^LD$", r"^RT$", r"^VM$", r"^CL$",
        r"^CM$", r"^PF$", r"^PCN", r"^PVT",
    ],
    "Hippocampus": [r"^CA1", r"^CA2", r"^CA3", r"^DG", r"^SUB", r"^POST", r"^HPF"],
    "Basal_Ganglia": [r"^CP", r"^SNr", r"^SNc", r"^LS", r"^GP", r"^PAL", r"^SF$"],
    "Brainstem": [
        r"^MB", r"^SC(?!O)", r"^MRN", r"^IC", r"^APN", r"^PPT",
        r"^RN", r"^RPF", r"^PAG", r"^NOT", r"^NPC", r"^VTA",
        r"^CS$", r"^PRNc", r"^P$", r"^CUN",
    ],
    "Cerebellum": [r"^CUL", r"^CENT", r"^CB"],
}
THALAMUS_FAMILY = "Thalamus"


def assign_family(label):
    if not isinstance(label, str):
        return None
    label = label.strip()
    for fam, pats in FAMILY_RULES.items():
        if any(re.match(p, label) for p in pats):
            return fam
    return None


# ─── Helpers ────────────────────────────────────────────────────────────────
def coerce_to_bool(series):
    s = series.copy()
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).astype(float).astype(int).astype(bool)
    return (
        s.astype(str).str.strip().str.lower()
         .isin({"true", "1", "t", "yes", "y"}).astype(bool)
    )


def load_fsi_sets(path):
    with open(path) as f:
        raw = json.load(f)
    return {str(k): {int(x) for x in v} for k, v in raw.items()}


def exclude_fsi(df, fsi_sets,
                sep_col="subject_expt_probe",
                cid_col="cluster_ids",
                family_col="family"):
    """Remove FSI clusters from all families except Thalamus."""
    n_before = len(df)
    mask_fsi = pd.Series(False, index=df.index)
    for sep, g in df.groupby(sep_col, sort=False):
        fsi_set = fsi_sets.get(str(sep))
        if not fsi_set:
            continue
        is_fsi = g[cid_col].astype(int).isin(fsi_set)
        is_thal = g[family_col] == THALAMUS_FAMILY
        mask_fsi.loc[g.index] = is_fsi & ~is_thal
    df_out = df.loc[~mask_fsi].copy()
    print(f"  FSI exclusion: {n_before - len(df_out):,} rows dropped "
          f"({n_before:,} -> {len(df_out):,})")
    return df_out


# ─── Per-cluster baseline FR ────────────────────────────────────────────────
def compute_baseline_fr(avg_files):
    """Compute mean FR in [BASE_LO, BASE_HI) per (probe, cluster, state)."""
    print(f"Computing baseline FR over [{BASE_LO}, {BASE_HI}) s "
          f"from {len(avg_files)} avg files...")
    chunks = []
    cols = ["subject_expt_probe", "cluster_ids", "state",
            "bin_time", "fr_hz", "histology"]

    for i, path in enumerate(avg_files, 1):
        try:
            df = pd.read_parquet(path, columns=cols)
            df["state"] = df["state"].astype(str).str.strip()
            df["bin_time"] = pd.to_numeric(df["bin_time"], errors="coerce")
            df["fr_hz"] = pd.to_numeric(df["fr_hz"], errors="coerce")

            bl = df[(df["bin_time"] >= BASE_LO) & (df["bin_time"] < BASE_HI)]
            bl_mean = (
                bl.groupby(["subject_expt_probe", "cluster_ids", "state"],
                           observed=True)
                  .agg(baseline_hz=("fr_hz", "mean"))
                  .reset_index()
            )

            hist = (df[["subject_expt_probe", "cluster_ids", "histology"]]
                    .drop_duplicates(["subject_expt_probe", "cluster_ids"]))
            bl_mean = bl_mean.merge(
                hist, on=["subject_expt_probe", "cluster_ids"], how="left"
            )

            chunks.append(bl_mean)
        except Exception as e:
            print(f"  skip {os.path.basename(path)}: {e}")

        if i % 50 == 0:
            print(f"  {i}/{len(avg_files)} files processed")

    bl_all = pd.concat(chunks, ignore_index=True)
    bl_all = bl_all.drop_duplicates(
        subset=["subject_expt_probe", "cluster_ids", "state"]
    )
    bl_all["baseline_hz"] = pd.to_numeric(bl_all["baseline_hz"], errors="coerce")
    bl_all = bl_all[np.isfinite(bl_all["baseline_hz"])].copy()
    bl_all["histology"] = bl_all["histology"].astype(str).str.strip()
    bl_all["family"] = bl_all["histology"].map(assign_family)
    bl_all = bl_all[bl_all["family"].notna()].copy()
    bl_all["subject"] = bl_all["subject_expt_probe"].str.extract(
        r"^(ANPIX\d+-\w+)"
    )
    bl_all = bl_all.dropna(subset=["subject"]).copy()
    return bl_all


# ─── Responders ─────────────────────────────────────────────────────────────
def load_responders():
    if not RESPONDERS_PQ.exists():
        raise SystemExit(f"Missing {RESPONDERS_PQ}\n"
                         f"Run detect_responders.py with DISCO_SIGNAL={_SIGNAL} "
                         f"DISCO_FDR={_FDR} first.")
    print("Loading responders...")
    r = pd.read_parquet(RESPONDERS_PQ)
    r["stimulus"] = r["stimulus"].astype(str).str.strip().str.lower()
    r["state"] = r["state"].astype(str).str.strip()
    r = r[r["state"].isin(STATES) & r["stimulus"].isin(STIMS)].copy()
    for c in ["is_excitatory", "is_inhibitory"]:
        r[c] = coerce_to_bool(r[c])
    r["is_responder"] = r["is_excitatory"] | r["is_inhibitory"]
    r["subject"] = r["subject_expt_probe"].str.extract(r"^(ANPIX\d+-\w+)")
    r = r.dropna(subset=["subject"]).copy()
    print(f"  {len(r)} rows, {r['subject'].nunique()} subjects")
    return r


# ─── Per-(state, stim) and pooled exports ───────────────────────────────────
OUT_COLS = [
    "subject", "session", "cluster_id", "region", "family",
    "baseline_hz", "is_responder",
]


def merge_and_export(bl_all, resp_subset, state, stim):
    bl = bl_all[bl_all["state"] == state][[
        "subject", "subject_expt_probe", "cluster_ids",
        "baseline_hz", "family", "histology",
    ]].copy()

    merged = bl.merge(
        resp_subset, on=["subject_expt_probe", "cluster_ids"], how="inner"
    )
    merged = merged[np.isfinite(merged["baseline_hz"])].copy()

    out = merged[[
        "subject", "subject_expt_probe", "cluster_ids",
        "histology", "family", "baseline_hz", "is_responder",
    ]].copy()
    out.columns = OUT_COLS
    out["state"] = state
    out["stimulus"] = stim

    fname = f"baseline_fr_{state.replace(chr(32), chr(95))}_{stim}.csv"   # spaces->_ (no-op for W/N/R)
    out_path = OUTPUT_DIR / fname
    out.to_csv(out_path, index=False)
    print(f"  {state} {stim}: {len(out):>7,} rows -> {fname}")


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading FSI lookup from {FSI_PATH.name}...")
    fsi_sets = load_fsi_sets(FSI_PATH)
    n_fsi = sum(len(v) for v in fsi_sets.values())
    print(f"  {len(fsi_sets)} sessions, {n_fsi} FSI clusters total")

    resp = load_responders()

    avg_files = sorted(glob.glob(AVG_GLOB))
    if not avg_files:
        raise RuntimeError(f"No avg files found at: {AVG_GLOB}")
    bl_all = compute_baseline_fr(avg_files)
    print(f"  {len(bl_all):,} baseline entries before FSI exclusion")

    bl_all = exclude_fsi(bl_all, fsi_sets)
    print(f"  {len(bl_all):,} entries after FSI exclusion, "
          f"{bl_all['family'].nunique()} families")

    print("\nMerging and exporting...")

    # Per (state, stimulus)
    for state in STATES:
        for stim in STIMS:
            resp_ss = resp[
                (resp["state"] == state) & (resp["stimulus"] == stim)
            ][["subject_expt_probe", "cluster_ids", "is_responder"]].drop_duplicates()
            merge_and_export(bl_all, resp_ss, state, stim)

    # Pooled across stimuli — responder if any stimulus
    for state in STATES:
        resp_any = (
            resp[resp["state"] == state]
            .groupby(["subject_expt_probe", "cluster_ids"], observed=True)
            .agg(is_responder=("is_responder", "any"))
            .reset_index()
        )
        merge_and_export(bl_all, resp_any, state, "all")

    print(f"\nDone. CSVs in: {OUTPUT_DIR}")
    print(f"Baseline window: [{BASE_LO}, {BASE_HI}) s")
    print("FSI clusters excluded from all families except Thalamus.")


if __name__ == "__main__":
    main()