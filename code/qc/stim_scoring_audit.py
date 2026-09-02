"""Audit the scoring <-> stimulus-times merge for every session, old times vs new.

prep_PSTHs.py pairs sscoring.csv with the stimulus table by POSITION
(`pd.concat([stimuli, scoring], axis=1)`) — row i of one is assumed to describe row i
of the other. That assumption is invisible and unchecked, and the corrected stimulus
export (2026-09) does not preserve it for every session: some sessions gained trials at
the START, so the same positional merge now attaches the wrong stimulus to every
scored trial without raising anything.

This script checks the assumption session by session and classifies each one, so the
rerun can carry an explicit per-session policy instead of trusting the merge blindly.

Verdicts
--------
OK              new times usable directly; scored block matches old, constant shift
DRIFT           as OK but the shift is not quite constant (slow clock drift)
CLOCK_ORIGIN    trial sequence intact, whole session offset by a large constant
LABEL_MISMATCH  same trial timing, different stimulus names (label-convention change)
OFFSET:<k>      old sequence sits at new[k:]; positional merge would be wrong by k
DIVERGES        old and new stop corresponding partway through the session
FAIL_SHORT      fewer stimulus rows than scored trials -> NaN onsets in align_times
NO_STIM         no stimulus table at all
NO_SCORING      no sscoring.csv, or it has no `state` column

Usage:  python code/qc/stim_scoring_audit.py [-o out.csv]
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3")
STIM_ROOT = os.environ.get("DISCOFLOW_STIM_ROOT", "/Volumes/npx_nfs/nobak/anpix")
PSTH_DIR = os.path.join(DATA_ROOT, "disco-per-cl", "psths", "psths_beforestimtimescorr")

EXPERIMENTS = ["discoflow-day1", "discoflow-day2"]
STEP_TOL_MS = 1.0      # a jump larger than this between consecutive shifts = a step
DRIFT_TOL_MS = 0.01    # sd below this counts as a genuinely constant offset
BIG_SHIFT_MS = 15.0    # constant shifts larger than this are suspicious, not corrections


def published_sessions():
    """(experiment, subject) pairs that produced the published PSTHs."""
    out = set()
    if not os.path.isdir(PSTH_DIR):
        return out
    for f in os.listdir(PSTH_DIR):
        if f.endswith("_perCL_kr.csv"):
            subject, experiment, _ = f.split("_", 2)
            out.add((experiment, subject))
    return out


def read_scoring(path):
    sc = pd.read_csv(path)
    sc.columns = sc.columns.str.strip()
    if "state" not in sc.columns:
        return None, None, None
    ok = sc["state"].notna().values
    n = int(ok.sum())
    # The merge truncates to the scored rows; that is only correct if they are a
    # contiguous block starting at row 0.
    idx = np.flatnonzero(ok)
    contiguous = bool(n and idx[0] == 0 and idx[-1] == n - 1)
    return len(sc), n, contiguous


def read_stim(path):
    if path.endswith(".parquet"):
        st = pd.read_parquet(path)
        col = "ephys_time_sec" if "ephys_time_sec" in st.columns else "ephys_time"
    else:
        st = pd.read_csv(path)
        st.columns = st.columns.str.strip()
        col = "ephys_time"
    return st["stimulus"].astype(str).values, st[col].values


def find_offset(old_lab, old_t, new_lab, new_t):
    """Locate the old label sequence inside the new one; return (offset, mean, sd)."""
    n = len(old_lab)
    for k in range(0, len(new_lab) - n + 1):
        if (new_lab[k:k + n] == old_lab).all():
            d = (new_t[k:k + n] - old_t) * 1000.0
            return k, float(d.mean()), float(d.std())
    return None, None, None


def classify(rec):
    if rec["n_scored"] is None:
        return "NO_SCORING"
    if rec["n_new"] is None and rec["n_old"] is None:
        return "NO_STIM"
    n_stim = rec["n_new"] if rec["n_new"] is not None else rec["n_old"]
    if n_stim < rec["n_scored"]:
        return "FAIL_SHORT"
    if rec["n_old"] is None or rec["n_new"] is None:
        return "OK" if rec["n_new"] is not None else "LEGACY_ONLY"
    if rec["offset"] not in (None, 0):
        return f"OFFSET:{rec['offset']}"
    if not rec["labels_match"]:
        return "LABEL_MISMATCH" if rec["steps"] == 0 else "DIVERGES"
    if rec["steps"] > 0:
        return "DIVERGES"
    if rec["shift_sd"] is not None and rec["shift_sd"] > DRIFT_TOL_MS:
        return "DRIFT"
    if rec["shift_mean"] is not None and abs(rec["shift_mean"]) > BIG_SHIFT_MS:
        return "CLOCK_ORIGIN"
    return "OK"


def audit():
    pub = published_sessions()
    subjects = sorted({d for e in EXPERIMENTS
                       for d in (os.listdir(os.path.join(DATA_ROOT, e))
                                 if os.path.isdir(os.path.join(DATA_ROOT, e)) else [])
                       if d.startswith("ANPIX")}
                      | {d for e in EXPERIMENTS
                         for d in (os.listdir(os.path.join(STIM_ROOT, e))
                                   if os.path.isdir(os.path.join(STIM_ROOT, e)) else [])
                         if d.startswith("ANPIX")})

    records = []
    for experiment in EXPERIMENTS:
        for subject in subjects:
            sc_p = os.path.join(DATA_ROOT, experiment, subject, "sscoring.csv")
            old_p = os.path.join(DATA_ROOT, experiment, subject, "ephys_stimulus_times.csv")
            new_p = os.path.join(STIM_ROOT, experiment, subject, "stimulus_times.parquet")
            if not any(os.path.exists(p) for p in (sc_p, old_p, new_p)):
                continue

            n_rows = n_scored = contiguous = None
            if os.path.exists(sc_p):
                n_rows, n_scored, contiguous = read_scoring(sc_p)

            old_lab = old_t = new_lab = new_t = None
            if os.path.exists(old_p):
                old_lab, old_t = read_stim(old_p)
            if os.path.exists(new_p):
                new_lab, new_t = read_stim(new_p)

            rec = {
                "experiment": experiment, "subject": subject,
                "published": (experiment, subject) in pub,
                "n_scoring_rows": n_rows, "n_scored": n_scored,
                "scored_contiguous": contiguous,
                "n_old": None if old_lab is None else len(old_lab),
                "n_new": None if new_lab is None else len(new_lab),
                "labels_match": None, "shift_mean": None, "shift_sd": None,
                "steps": 0, "offset": None,
            }
            rec["surplus"] = (
                None if (n_scored is None or (rec["n_new"] is None and rec["n_old"] is None))
                else (rec["n_new"] if rec["n_new"] is not None else rec["n_old"]) - n_scored
            )

            # Compare over the scored block only — that is all the merge ever uses.
            if old_lab is not None and new_lab is not None and n_scored:
                m = min(n_scored, len(old_lab), len(new_lab))
                if m > 1:
                    ol, ot = old_lab[:m], old_t[:m]
                    nl, nt = new_lab[:m], new_t[:m]
                    rec["labels_match"] = bool((ol == nl).all())
                    d = (nt - ot) * 1000.0
                    rec["shift_mean"] = float(d.mean())
                    rec["shift_sd"] = float(d.std())
                    rec["steps"] = int((np.abs(np.diff(d)) > STEP_TOL_MS).sum())
                if not rec["labels_match"] or rec["steps"]:
                    off, mu, sd = find_offset(old_lab, old_t, new_lab, new_t)
                    if off is not None:
                        rec["offset"] = off
                        if off:
                            rec["shift_mean"], rec["shift_sd"], rec["steps"] = mu, sd, 0

            rec["verdict"] = classify(rec)
            records.append(rec)
    return pd.DataFrame(records)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default=None, help="write the full table to CSV")
    args = ap.parse_args()

    df = audit()
    df["session"] = df.experiment.str[-4:] + "/" + df.subject
    show = ["session", "published", "n_scoring_rows", "n_scored", "scored_contiguous",
            "n_old", "n_new", "surplus", "labels_match", "shift_mean", "shift_sd",
            "steps", "offset", "verdict"]
    with pd.option_context("display.width", 250, "display.max_rows", None):
        print(df[show].to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    print("\n" + "=" * 78)
    print("VERDICT SUMMARY".center(78))
    print("=" * 78)
    for v, g in df.groupby("verdict"):
        npub = int(g.published.sum())
        print(f"\n{v}   n={len(g)}  ({npub} published)")
        for _, r in g.iterrows():
            print(f"    {'[PUB]' if r.published else '     '} {r.session:26s}"
                  f"  scored={r.n_scored}  old={r.n_old}  new={r.n_new}")

    blockers = df[df.verdict.str.startswith(("FAIL", "OFFSET", "DIVERGES"))]
    print(f"\n{'-'*78}\nWOULD SILENTLY MISMERGE OR CRASH: {len(blockers)} session(s), "
          f"{int(blockers.published.sum())} of them published")
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"\nWrote {args.out}")
