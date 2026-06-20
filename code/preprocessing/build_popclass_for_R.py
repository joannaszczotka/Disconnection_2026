"""
Build the per-neuron-per-trial population-class data for the GLMM
sensitivity analysis. Reads the new per-neuron CSV produced by the
updated classifier and writes a tidy CSV with parsed subject/session/probe
columns that the R script consumes.

Inputs:
    DATA_ROOT/disco-per-cl/psths/population_classes_v13_200ms_final_per_neuron_neurons.csv

Outputs:
    data/r_stats/popclass/popclass_neuron_data.csv

DATA_ROOT can be overridden via DISCOFLOW_DATA_ROOT.
"""

import os
from pathlib import Path

import pandas as pd

# ─── Paths ──────────────────────────────────────────────────────────────────
DATA_ROOT = Path(os.environ.get(
    "DISCOFLOW_DATA_ROOT",
    "/Volumes/npx_nfs/shared_s3",
))
INPUT_CSV = (
    DATA_ROOT
    / "disco-per-cl"
    / "psths"
    / "population_classes_v13_200ms_final_per_neuron_neurons.csv"
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "data" / "r_stats" / "popclass"
OUTPUT_PATH = OUTPUT_DIR / "popclass_neuron_data.csv"

# Primary threshold (matches what the per-probe LMM uses for Table S7a-d).
# Set to "p95" for the robustness pass; "both" to keep both (R can filter).
THRESHOLD_FILTER = "both"

OUT_COLS = [
    "subject", "experiment", "probe_id", "session", "sep",
    "region", "stimulus", "state", "trial_idx", "neuron_uid", "threshold",
    "is_persister", "is_newcomer", "is_early_only", "is_ongoer",
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_CSV.exists():
        raise RuntimeError(f"Input not found: {INPUT_CSV}")

    print(f"Loading {INPUT_CSV.name} ...")
    df = pd.read_csv(INPUT_CSV)
    print(f"  {len(df):,} rows")
    print(f"  columns: {list(df.columns)}")

    if THRESHOLD_FILTER != "both":
        before = len(df)
        df = df[df["threshold"] == THRESHOLD_FILTER].copy()
        print(f"  filtered to threshold={THRESHOLD_FILTER}: "
              f"{len(df):,} rows (dropped {before - len(df):,})")

    # Parse hierarchy from probe ID (e.g. "ANPIX33-Arvid_discoflow1_imec0")
    parts = df["probe"].str.rsplit("_", n=2, expand=True)
    df["subject"]    = parts[0]
    df["experiment"] = parts[1]
    df["probe_id"]   = parts[2]
    df["session"]    = df["subject"] + ":" + df["experiment"]
    df["sep"]        = df["probe"]

    print(f"  Subjects: {df['subject'].nunique()}")
    print(f"  Sessions: {df['session'].nunique()}")
    print(f"  Probes:   {df['sep'].nunique()}")
    print(f"  Regions:  {sorted(df['region'].unique())}")
    print(f"  Stimuli:  {sorted(df['stimulus'].unique())}")
    print(f"  States:   {sorted(df['state'].unique())}")
    print(f"  Unique neurons: {df['neuron_uid'].nunique():,}")
    print(f"  Class prevalence (overall):")
    for c in ["is_persister", "is_newcomer", "is_early_only", "is_ongoer"]:
        print(f"    {c:18s} {df[c].mean()*100:5.1f}%  (n={int(df[c].sum()):,})")

    df[OUT_COLS].to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH}")
    print(f"  {len(df):,} rows")


if __name__ == "__main__":
    main()