"""
Build trial-level dataframe (df_trials) from raw per-animal scoring files.

Reads sleep scoring (sscoring.csv) and stimulus timing (ephys_stimulus_times.csv)
from each animal/session, merges them, normalizes stimulus names across animals
(early subjects used different labels), and saves a single parquet file used
by all downstream analyses.

Run this once before any figure scripts.

Inputs:
    DATA_ROOT/<session>/<animal>/sscoring.csv
    DATA_ROOT/<session>/<animal>/ephys_stimulus_times.csv

Output:
    data/processed/df_trials.parquet

DATA_ROOT can be set via the DISCOFLOW_DATA_ROOT environment variable.
Default is the NFS mount used in the original analysis.
"""

import os
from pathlib import Path

import pandas as pd

# ─── Configuration ────────────────────────────────────────────────────────
DATA_ROOT = Path(os.environ.get(
    "DISCOFLOW_DATA_ROOT",
    "/Volumes/npx_nfs/shared_s3",
))

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "df_trials.parquet"

EXPERIMENTS = ["discoflow-day1", "discoflow-day2"]

SUBJECTS = [
    "ANPIX27-Julius", "ANPIX28-Francis", "ANPIX29-Madoc", "ANPIX30-Krapotkin",
    "ANPIX33-Arvid", "ANPIX34-Joker", "ANPIX35-Lucius", "ANPIX36-Russell",
    "ANPIX37-Humphrey", "ANPIX38-Marcus", "ANPIX39-Roland", "ANPIX40-Bruce",
    "ANPIX41-Pipsqueak", "ANPIX42-Jabba", "ANPIX43-Cerebellino", "ANPIX44-Bert",
    "ANPIX45-Ernie", "ANPIX46-Goudacris", "ANPIX47-Wilson", "ANPIX48-Theo",
    "ANPIX49-Rambo", "ANPIX50-Zizou", "ANPIX51-Cilian", "ANPIX52-Curry",
    "ANPIX53-Ultimo",
]

VALID_STATES = ["N", "IS", "R"]


# ─── Helpers ──────────────────────────────────────────────────────────────
def normalize_stimulus(stim_series, animal):
    """Standardize stimulus names across animals.

    Early animals (Julius, Francis, Madoc) used different stimulus labels
    that need remapping to the canonical {flash, click, puff, movie, usv} set.
    """
    s = stim_series.astype(str).str.lower().str.strip()
    if "julius" in animal.lower():
        s = s.replace({
            "white.png": "flash",
            "10khz_am": "click",
            "12khz": "click",
            "wheat_final.mp4": "movie",
        })
    elif "francis" in animal.lower() or "madoc" in animal.lower():
        s = s.replace({"tone": "click"})
    return s


def load_session(experiment, subject):
    """Load and merge scoring + stimulus times for one (session, animal).

    Returns a DataFrame or None if either input file is missing.
    """
    base = DATA_ROOT / experiment / subject
    p_score = base / "sscoring.csv"
    p_stim = base / "ephys_stimulus_times.csv"
    if not (p_score.exists() and p_stim.exists()):
        return None

    sc = pd.read_csv(p_score)
    st = pd.read_csv(p_stim)

    # Normalize column names and string values
    sc.columns = sc.columns.str.strip().str.lower()
    st.columns = st.columns.str.strip().str.lower()
    for col in sc.select_dtypes(include="object").columns:
        sc[col] = sc[col].str.strip()
    for col in st.select_dtypes(include="object").columns:
        st[col] = st[col].str.strip()

    # Align row counts (occasionally one file has trailing junk)
    n = min(len(sc), len(st))
    sc = sc.iloc[:n].reset_index(drop=True)
    st = st.iloc[:n].reset_index(drop=True)

    df = sc.copy()
    df["stimulus"] = normalize_stimulus(st["stimulus"], subject)
    df["state"] = df["state"].astype(str).str.upper().str.strip()
    df["arousal"] = df["arousal"].astype(str).str.upper().str.strip()
    df["animal"] = subject
    df["session"] = experiment
    return df


# ─── Main ─────────────────────────────────────────────────────────────────
def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    missing = []
    for exp in EXPERIMENTS:
        for subj in SUBJECTS:
            df = load_session(exp, subj)
            if df is None:
                missing.append(f"{exp}/{subj}")
            else:
                rows.append(df)

    df_trials = pd.concat(rows, ignore_index=True)
    df_trials = df_trials[df_trials["state"].isin(VALID_STATES)].copy()

    print(
        f"Loaded {len(df_trials):,} trials from "
        f"{df_trials['animal'].nunique()} animals across "
        f"{df_trials['session'].nunique()} sessions."
    )
    print(f"Unique stimuli: {sorted(df_trials['stimulus'].unique())}")
    if missing:
        print(f"Missing sessions: {len(missing)}")
        for m in missing:
            print(f"  - {m}")

    df_trials.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()