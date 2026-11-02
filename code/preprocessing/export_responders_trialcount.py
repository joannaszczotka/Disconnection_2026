"""
export_responders_trialcount.py

Full neuron-level responder table WITH per-neuron trial counts, for the
trial-count control (Fig S6A, formal test) -> glmm_trialcount.R.

Unlike export_matched_responders.py (which keeps only the >=20-trials-in-all-
states subset), this keeps ALL neuron x state x stimulus records and carries
n_trials, so the GLMM can test the state effect while adjusting for trial count.
An is_matched flag marks the rows that fall in the matched-power subset.

A "responder" is is_excitatory OR is_inhibitory (same as Fig 2 / Fig S6).

Reads:  data/processed/df_responders.parquet
Writes: data/r_stats/neuron_responders_trialcount.csv
"""

from pathlib import Path
import pandas as pd

import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import R_STATS, PROCESSED         # DISCO_ARTIFACT switches these

REPO_ROOT = Path(__file__).resolve().parents[2]
# df_responders is ARTIFACT-AWARE: build_responder_dataframe.py writes it to
# config.PROCESSED, which is data/processed under DISCO_ARTIFACT=raw (identical to the
# old hardcoded path, so published output is unchanged) and .../artifact_masked under
# masked. This read the raw file unconditionally while writing into r_stats/
# artifact_masked/ -- correctly-named outputs with raw content, which nothing
# downstream can detect.
RESP_PATH = PROCESSED / "df_responders.parquet"
OUT_PATH  = R_STATS / "neuron_responders_trialcount.csv"

STATES = ["W", "N", "R"]
STIMS = ["click", "flash", "puff"]
TRIAL_FLOOR = 20

df = pd.read_parquet(RESP_PATH)
df = df[df["state"].isin(STATES)].copy()
df["stimulus"] = df["stimulus"].astype(str).str.lower()
df = df[df["stimulus"].isin(STIMS)]
for c in ("is_excitatory", "is_inhibitory"):
    df[c] = df[c].fillna(False).astype(bool)
df["is_resp"] = (df["is_excitatory"] | df["is_inhibitory"]).astype(int)

# matched-power flag (same rule as Fig S6 panel B)
mt = (df.groupby(["subject_expt_probe", "stimulus", "state"])["n_trials"]
        .mean().reset_index())
wide = mt.pivot_table(index=["subject_expt_probe", "stimulus"],
                      columns="state", values="n_trials").dropna(subset=STATES)
elig = wide[(wide["W"] >= TRIAL_FLOOR) & (wide["N"] >= TRIAL_FLOOR) & (wide["R"] >= TRIAL_FLOOR)]
elig_keys = set(map(tuple, elig.reset_index()[["subject_expt_probe", "stimulus"]].values))

key = list(zip(df["subject_expt_probe"], df["stimulus"]))
out = pd.DataFrame({
    "subject":   df["subject"].astype(str),
    "session":   df["subject_expt_probe"].astype(str),
    "stimulus":  df["stimulus"].astype(str),
    "state":     df["state"].astype(str),
    "is_resp":   df["is_resp"].astype(int),
    "n_trials":  df["n_trials"].astype(float),
    "is_matched": [k in elig_keys for k in key],
})
out["probe_stim"] = out["session"] + "__" + out["stimulus"]
out["neuron_uid"] = (out["session"] + "__" + df["probe"].astype(str)
                     + "__" + df["cluster_ids"].astype(str))

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT_PATH, index=False)
print(f"wrote {len(out):,} rows -> {OUT_PATH}")
print(f"  all units: {out['subject'].nunique()} subjects, {out['probe_stim'].nunique()} probe_stim")
print(f"  matched:   {out[out['is_matched']]['probe_stim'].nunique()} probe_stim units")
print("  median trials per state (all units):")
for s in STATES:
    print(f"    {s}: {out.loc[out['state']==s,'n_trials'].median():.0f}")
print("  median trials per state (matched subset):")
mm = out[out["is_matched"]]
for s in STATES:
    print(f"    {s}: {mm.loc[mm['state']==s,'n_trials'].median():.0f}")