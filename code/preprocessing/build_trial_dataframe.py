"""
Build the trial-level dataframe (df_trials) consumed by the arousal GLMM.

Reads one trial_info.csv per session — the canonical per-trial table written by
build_trial_table.py — and reshapes it into the schema the arousal analysis expects.

This script used to merge sscoring.csv with ephys_stimulus_times.csv itself, by row
position, truncating to min(len(...)). That was the third independent copy of that merge
in the repo (prep_PSTHs and extract_evoked_lfps had the other two, with different
truncation rules), and auditing it against the corrected 2026-09 stimulus export showed
the merge had silently gone wrong in several sessions. It now happens in exactly one
place. See code/preprocessing/TRIAL_INFO.md.

What changes as a result:
  - 24 animals, not 25. ANPIX49-Rambo is gone: its raw session directory no longer
    exists under either stimulus-time root, so it cannot be regenerated (256 trials).
  - No `unnamed:` columns. Three sessions' sscoring.csv carry trailing Unnamed fields
    (Joker d1, Wilson d1, Bert d1) which used to be copied straight through.
  - Canonical stimulus names. Julius's white.png / 10kHz_AM / wheat_final.mp4 are now
    flash / click / movie, so his trials stop being silently dropped by downstream
    filters that select on {flash, click, puff}.
  - Francis d1's 226 mislabelled stimuli are corrected, and Pipsqueak d1's 3 spurious
    trials (and their scoring rows) are gone.
  - `arousal` is clean. The old column held Y, NaN, and the typos Y?, ?, DIRTY, T
    (8 trials). Downstream compares `arousal == "Y"`, so those 8 already counted as
    non-arousal; they simply no longer appear.

Inputs:
    DATA_ROOT/<experiment>/<subject>/trial_info.csv

Output:
    data/processed/df_trials.parquet

Consumed by:
    code/figures/fig1_arousalf_glmm.py
    code/analysis/1_arousal_glmm.R      (needs animal, session, state, arousal, stimulus)
"""
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # put code/ on sys.path
from cohort import SUBJECTS, EXPERIMENTS, rename_stimuli        # noqa: E402

import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import PROCESSED                    # DISCO_ARTIFACT switches these

DATA_ROOT = Path(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3"))
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROCESSED / "df_trials.parquet"

# Sleep states this analysis covers. W is deliberately excluded — the question is arousal
# FROM sleep, so wake trials have no arousal to measure.
VALID_STATES = ["N", "IS", "R"]


def load_session(experiment, subject):
    """trial_info.csv -> the df_trials schema, or None if the session has no trial table."""
    path = DATA_ROOT / experiment / subject / "trial_info.csv"
    if not path.exists():
        return None
    t = pd.read_csv(path)

    # trial_info folds arousal into the state label ("Arousal from N") and carries a
    # separate integer flag. Split it back out: downstream wants the BASE state plus a
    # "Y"/"NAN" marker, and compares `arousal == "Y"`.
    base_state = t["state"].astype(str).str.replace(r"^Arousal from\s+", "", regex=True)

    return pd.DataFrame({
        "trial": t["trial_idx"].astype(int),
        "state": base_state.str.upper().str.strip(),
        "arousal": pd.Series(t["arousal"] == 1).map({True: "Y", False: "NAN"}),
        # FAST_ISI animals reuse published labels for different events: their `click`
        # is one pulse of a 2.087 s isochronous train and their `tone` is the withheld-
        # click (omission) slot. Relabel here, at the producer, so no downstream table
        # or GLMM can pool them as ordinary clicks. See cohort.STIMULUS_RENAMES.
        "stimulus": rename_stimuli(
            subject, t["stimulus"].astype(str).str.lower().str.strip()),
        "animal": subject,
        "session": experiment,
    })


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    frames, missing = [], []
    for exp in EXPERIMENTS:
        for subj in SUBJECTS:
            df = load_session(exp, subj)
            if df is None:
                missing.append(f"{exp}/{subj}")
            else:
                frames.append(df)

    if not frames:
        raise SystemExit(f"No trial_info.csv found under {DATA_ROOT}. Run "
                         f"build_trial_table.py first.")

    df_trials = pd.concat(frames, ignore_index=True)
    n_all = len(df_trials)
    df_trials = df_trials[df_trials["state"].isin(VALID_STATES)].copy()

    print(f"Loaded {n_all:,} trials from {len(frames)} sessions; "
          f"{len(df_trials):,} in states {VALID_STATES} "
          f"({n_all - len(df_trials):,} dropped: W/D/T and scoring typos)")
    print(f"  animals  : {df_trials['animal'].nunique()}")
    print(f"  sessions : {df_trials['session'].value_counts().to_dict()}")
    print(f"  states   : {df_trials['state'].value_counts().to_dict()}")
    print(f"  stimuli  : {df_trials['stimulus'].value_counts().to_dict()}")
    print(f"  arousal  : {df_trials['arousal'].value_counts().to_dict()}")
    if missing:
        # Expected for the six single-day animals; anything else is worth a look.
        print(f"  no trial_info.csv ({len(missing)}): {', '.join(missing)}")

    df_trials.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
