"""
Build the population-classes input for the LMM analysis (Fig 4 component).

Reads the upstream population_classes_v13_200ms.csv, parses subject/session/
probe hierarchy from the probe ID, and writes a tidy CSV that the R LMM script
consumes. Both bs1sd (primary) and p95 (robustness) thresholds are kept in
the output; R filters by metric name.

Inputs:
    DATA_ROOT/disco-per-cl/psths/population_classes_v13_200ms.csv

Outputs:
    data/r_stats/popclass/popclass_data.csv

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
INPUT_CSV = DATA_ROOT / "disco-per-cl" / "psths" / "population_classes_v13_200ms.csv"

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "data" / "r_stats" / "popclass"
OUTPUT_PATH = OUTPUT_DIR / "popclass_data.csv"

OUT_COLS = [
    "subject", "experiment", "probe_id", "session", "sep",
    "region", "stimulus", "state", "metric",
    "n_all", "n_trials", "value_mean", "value_sem",
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_CSV.exists():
        raise RuntimeError(f"Input not found: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} rows from {INPUT_CSV.name}")

    # Parse hierarchy from probe ID (e.g. "ANPIX33-Arvid_discoflow1_imec0")
    parts = df["probe"].str.rsplit("_", n=2, expand=True)
    df["subject"] = parts[0]
    df["experiment"] = parts[1]
    df["probe_id"] = parts[2]
    df["session"] = df["subject"] + ":" + df["experiment"]
    df["sep"] = df["probe"]  # alias for R-side consistency

    print(f"  Subjects: {df['subject'].nunique()}")
    print(f"  Sessions: {df['session'].nunique()}")
    print(f"  Probes:   {df['sep'].nunique()}")
    print(f"  Regions:  {sorted(df['region'].unique())}")
    print(f"  Stimuli:  {sorted(df['stimulus'].unique())}")
    print(f"  States:   {sorted(df['state'].unique())}")
    print(f"  Metrics:  {sorted(df['metric'].unique())}")

    df[OUT_COLS].to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH}")
    print(f"  {len(df)} rows")


if __name__ == "__main__":
    main()