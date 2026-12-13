"""Independently verify every trial_info.csv against the corrected export and the scoring.

Deliberately does NOT import build_trial_table — it re-derives the answers from the raw
files so a bug in the builder cannot hide behind itself.

Four things are checked per session:

  1. TIMES    every ephys_time is exactly a corrected-export onset, 1:1, no duplicates.
  2. LABELS   every stimulus matches that export trial's own label (after canonicalisation).
  3. STATES   the state on each row is the one the scorer assigned to THAT onset. The
              bridge is stimulus_times.htsv: scoring row i describes htsv onset i, so the
              state for a trial must come from the scoring row whose htsv onset matches
              that trial's time. This is the check that would catch a state shifted by one.
  4. COUNTS   scored rows == export trials, once spurious detections are accounted for.
              A spurious htsv onset (no counterpart in the export) got a scoring row, so
              it must have been dropped from BOTH or the states after it are off by one.

Usage:  python code/preprocessing/verify_trial_info.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = Path(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3"))
STIM_ROOT = Path(os.environ.get("DISCOFLOW_STIM_ROOT", "/Volumes/npx_nfs/nobak/anpix"))
REPO = Path(__file__).resolve().parents[2]
MATCH_TOL_MS = 50.0

CANONICAL = {
    "ANPIX27-Julius":  {"white.png": "flash", "image": "flash", "wheat_final.mp4": "movie",
                        "10khz_am": "click", "12khz": "click"},
    "ANPIX28-Francis": {"tone": "click"},
    "ANPIX29-Madoc":   {"tone": "click"},
}


def canon(labels, subject):
    out = pd.Series(labels, dtype="object").astype(str).str.lower().str.strip()
    return out.replace(CANONICAL[subject]).values if subject in CANONICAL else out.values


def check(experiment, subject):
    base = DATA_ROOT / experiment / subject
    fails, notes = [], {}
    ti = pd.read_csv(base / "trial_info.csv")
    sc = pd.read_csv(base / "sscoring.csv"); sc.columns = sc.columns.str.strip()
    n_scored = int(sc["state"].notna().sum())
    htsv = pd.read_csv(base / "stimulus_times.htsv", sep="\t")["onset"].values
    pq = STIM_ROOT / experiment / subject / "stimulus_times.parquet"

    if not pq.exists():                       # the one session with no corrected export
        notes["source"] = "legacy (no corrected export)"
        src_t = pd.read_csv(base / "ephys_stimulus_times.csv")
        src_t.columns = src_t.columns.str.strip()
        true_t, true_l = src_t["ephys_time"].values, src_t["stimulus"].astype(str).values
    else:
        notes["source"] = "corrected export"
        p = pd.read_parquet(pq)
        true_t = p["ephys_time_sec"].values
        true_l = p["stimulus"].astype(str).values

    # 1. TIMES
    idx = np.abs(true_t[None, :] - ti.ephys_time.values[:, None]).argmin(axis=1)
    if np.abs(true_t[idx] - ti.ephys_time.values).max() > 1e-9:
        fails.append("times are not exact export onsets")
    if len(set(idx.tolist())) != len(idx):
        fails.append("times map to the same export trial more than once")

    # 2. LABELS
    if not (ti.stimulus.astype(str).values == canon(true_l[idx], subject)).all():
        n = int((ti.stimulus.astype(str).values != canon(true_l[idx], subject)).sum())
        fails.append(f"{n} stimulus labels disagree with the export")

    # 3/4. spurious htsv onsets = scoring rows describing nothing real
    hdist = np.abs(true_t[None, :] - htsv[:, None]).min(axis=1) * 1000.0
    spurious = np.flatnonzero(hdist > MATCH_TOL_MS)
    notes["spurious_htsv"] = len(spurious)
    notes["scored"] = n_scored
    notes["export_trials"] = len(true_t)
    notes["written"] = len(ti)

    if len(htsv) >= n_scored:
        # Where the htsv runs longer than the scoring (Julius d1: seizure stops scoring at
        # 280 of 476; Cilian d1: one trailing trial never scored), the scored rows describe
        # the FIRST n_scored onsets — the scored block is contiguous from row 0.
        htsv = htsv[:n_scored]
        spurious = spurious[spurious < n_scored]
        keep = np.setdiff1d(np.arange(len(htsv)), spurious)
        expected = len(keep)
        if len(ti) != expected:
            fails.append(f"{len(ti)} rows but scoring supports {expected} "
                         f"({n_scored} scored - {len(spurious)} spurious)")
        # STATE PAIRING: state on a trial must come from the scoring row whose htsv
        # onset matches that trial's time.
        states = sc["state"].astype(str).str.strip().values[:len(htsv)]
        arous = sc["arousal"].astype(str).str.strip().str.upper().values[:len(htsv)]
        h2t = np.abs(true_t[None, :] - htsv[keep][:, None]).argmin(axis=1)
        exp = pd.DataFrame({"trial": h2t, "state": states[keep], "ar": arous[keep]})
        exp["state"] = np.where(exp.ar.eq("Y") & exp.state.isin(["N", "R"]),
                                "Arousal from " + exp.state, exp.state)
        exp["arousal"] = exp.ar.eq("Y").astype(int)
        got = pd.DataFrame({"trial": idx, "state": ti.state.astype(str).values,
                            "arousal": ti.arousal.values})
        m = exp.merge(got, on="trial", how="inner", suffixes=("_exp", "_got"))
        if len(m) != len(ti):
            fails.append(f"state pairing covers {len(m)} of {len(ti)} rows")
        bad = int((m.state_exp != m.state_got).sum())
        bada = int((m.arousal_exp != m.arousal_got).sum())
        if bad:
            fails.append(f"{bad} states paired to the wrong trial")
        if bada:
            fails.append(f"{bada} arousal flags mismatched")
        notes["states_verified"] = len(m) - bad
    else:
        notes["states_verified"] = "n/a (htsv length != scored rows)"

    # structural
    if list(ti.columns) != ["trial_idx", "stimulus", "state", "arousal", "ephys_time"]:
        fails.append("unexpected columns")
    if not (np.diff(ti.ephys_time.values) > 0).all():
        fails.append("non-monotonic")
    if ti.state.isna().any():
        fails.append("empty states")
    return fails, notes


if __name__ == "__main__":
    pol = pd.read_csv(REPO / "code" / "session_stim_policy.csv")
    allfail, rows = {}, []
    for _, r in pol.iterrows():
        tag = f"{r.experiment[-4:]}/{r.subject}"
        try:
            fails, notes = check(r.experiment, r.subject)
        except Exception as exc:
            allfail[tag] = [f"{type(exc).__name__}: {exc}"]; continue
        if fails:
            allfail[tag] = fails
        rows.append(dict(session=tag, policy=r.policy, **notes))
    df = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_rows", None):
        print(df.to_string(index=False))
    print(f"\nsessions checked: {len(rows)}   states verified: "
          f"{sum(v for v in df.states_verified if isinstance(v, (int, np.integer))):,}")
    print(f"sessions with spurious htsv onsets: "
          f"{int((df.spurious_htsv > 0).sum())}  -> "
          f"{df[df.spurious_htsv > 0].set_index('session').spurious_htsv.to_dict()}")
    print("\n=== FAILURES ===")
    if allfail:
        for k, v in allfail.items():
            print(f"  {k}:")
            for x in v:
                print(f"      {x}")
    else:
        print("  none")
