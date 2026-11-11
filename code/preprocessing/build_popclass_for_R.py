"""
Build the R-facing population-class tables from build_population_classes.py.

Emits BOTH files fig4_popclass needs. Neither had a producer in the repo
before: popclass_data.csv was read by fig4 and written by nothing, and
popclass_neuron_data.csv came from an orphaned v13 CSV that no clone could
regenerate. Both are now derived from the current builder's outputs.

Inputs (from build_population_classes.py):
    <psths>/population_classes_v14_200ms_per_trial/aggregate.csv
    <psths>/population_classes_v14_200ms_per_trial/per_neuron.parquet

Outputs:
    data/r_stats/popclass/popclass_data.csv          -> fig4 violins
    data/r_stats/popclass/popclass_neuron_data.csv   -> 8_unit_classes_glmm.R -> fig4 stars

DATA_ROOT can be overridden via DISCOFLOW_DATA_ROOT, the builder's output dir
via POPCLASS_DIR.
"""

import os
import sys
from pathlib import Path

import pandas as pd

import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import PSTH_DIR, PSTH_SIBLINGS, R_STATS   # DISCO_ARTIFACT switches these

# ─── Paths ──────────────────────────────────────────────────────────────────
DATA_ROOT = Path(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3"))
POPCLASS_DIR = Path(os.environ.get(
    "POPCLASS_DIR",
    PSTH_DIR / "population_classes_v14_200ms_per_trial",
))
INPUT_AGG    = POPCLASS_DIR / "aggregate.csv"
INPUT_NEURON = POPCLASS_DIR / "per_neuron.parquet"

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = R_STATS / "popclass"
OUT_AGG    = OUTPUT_DIR / "popclass_data.csv"
OUT_NEURON = OUTPUT_DIR / "popclass_neuron_data.csv"

# Primary threshold (matches what the per-probe LMM uses for Table S8a-d).
# Set to "p95" for the robustness pass; "both" to keep both (R can filter).
THRESHOLD_FILTER = "both"

ID_COLS = ["subject", "experiment", "probe_id", "session", "sep"]
NEURON_COLS = ID_COLS + [
    "region", "stimulus", "state", "trial_idx", "neuron_uid", "threshold",
    "is_persister", "is_newcomer", "is_early_only", "is_ongoer",
]
AGG_COLS = ID_COLS + [
    "region", "stimulus", "state", "metric",
    "n_all", "n_trials", "value_mean", "value_sem",
]


def parse_hierarchy(df):
    """Split probe (e.g. 'ANPIX33-Arvid_discoflow-day1_imec0') into ids."""
    parts = df["probe"].astype(str).str.rsplit("_", n=2, expand=True)
    df["subject"]    = parts[0]
    df["experiment"] = parts[1]
    df["probe_id"]   = parts[2]
    df["session"]    = df["subject"] + ":" + df["experiment"]
    df["sep"]        = df["probe"].astype(str)
    return df


def require(path):
    if not path.exists():
        sys.exit(f"Input not found: {path}\n"
                 f"Run code/preprocessing/build_population_classes.py first.")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    require(INPUT_AGG)
    require(INPUT_NEURON)

    # ── aggregate -> fig4 violins ──────────────────────────────────────────
    print(f"Loading {INPUT_AGG.name} ...")
    agg = parse_hierarchy(pd.read_csv(INPUT_AGG))
    agg[AGG_COLS].to_csv(OUT_AGG, index=False)
    print(f"  {len(agg):,} rows, {agg['metric'].nunique()} metrics")
    print(f"  Saved: {OUT_AGG}")

    # ── per-neuron -> GLMM ─────────────────────────────────────────────────
    print(f"\nLoading {INPUT_NEURON.name} ...")
    df = pd.read_parquet(INPUT_NEURON)
    print(f"  {len(df):,} rows")

    if THRESHOLD_FILTER != "both":
        before = len(df)
        df = df[df["threshold"] == THRESHOLD_FILTER].copy()
        print(f"  filtered to threshold={THRESHOLD_FILTER}: "
              f"{len(df):,} rows (dropped {before - len(df):,})")

    df = parse_hierarchy(df)

    print(f"  Subjects: {df['subject'].nunique()}   "
          f"Sessions: {df['session'].nunique()}   "
          f"Probes: {df['sep'].nunique()}")
    print(f"  Regions:  {sorted(df['region'].astype(str).unique())}")
    print(f"  States:   {sorted(df['state'].astype(str).unique())}")
    print(f"  Unique neurons: {df['neuron_uid'].nunique():,}")
    print("  Class prevalence (overall):")
    for c in ["is_persister", "is_newcomer", "is_early_only", "is_ongoer"]:
        print(f"    {c:18s} {df[c].mean()*100:5.1f}%  (n={int(df[c].sum()):,})")

    df[NEURON_COLS].to_csv(OUT_NEURON, index=False)
    print(f"\n  Saved: {OUT_NEURON}")
    print(f"  {len(df):,} rows")

    # both consumers key on probe identity; a mismatch means one is stale
    a = set(agg["sep"].unique()); n = set(df["sep"].astype(str).unique())
    if a != n:
        print(f"\n!! probe sets differ: aggregate-only {len(a-n)}, "
              f"per-neuron-only {len(n-a)} — outputs may be from different runs")


if __name__ == "__main__":
    main()
