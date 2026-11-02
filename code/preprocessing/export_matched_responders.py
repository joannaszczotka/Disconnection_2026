"""
export_matched_responders.py

Builds the matched-power neuron-level responder table for Fig S6 panel B, so the
Wake-vs-REM / NREM-vs-REM comparison can be run in the same neuron-level binomial
GLMM framework as main Fig 2 (glmm_figS6_matched.R) instead of a Wilcoxon test.

Matched-power subset (IDENTICAL rule to Fig S6 panel B): keep only
(probe x stimulus) combinations in which the mean post-stimulus trial count is
>= TRIAL_FLOOR in ALL THREE states (W, N, R). Within those combinations, every
neuron contributes one 0/1 responder indicator per state.

A "responder" is is_excitatory OR is_inhibitory (same as Fig 2 / Fig S6).

Reads:  data/processed/df_responders.parquet
Writes: data/r_stats/neuron_responders_matched.csv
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
OUT_PATH  = R_STATS / "neuron_responders_matched.csv"

STATES = ["W", "N", "R"]
STIMS = ["click", "flash", "puff"]
TRIAL_FLOOR = 20          # must match Fig S6 panel B

df = pd.read_parquet(RESP_PATH)
df = df[df["state"].isin(STATES)].copy()
df["stimulus"] = df["stimulus"].astype(str).str.lower()
df = df[df["stimulus"].isin(STIMS)]
for c in ("is_excitatory", "is_inhibitory"):
    df[c] = df[c].fillna(False).astype(bool)
df["is_resp"] = (df["is_excitatory"] | df["is_inhibitory"]).astype(int)

# mean trials per (probe, stim, state); keep probe x stim with all states >= floor
mt = (df.groupby(["subject_expt_probe", "stimulus", "state"])["n_trials"]
        .mean().reset_index())
wide = mt.pivot_table(index=["subject_expt_probe", "stimulus"],
                      columns="state", values="n_trials").dropna(subset=STATES)
elig = wide[(wide["W"] >= TRIAL_FLOOR) &
            (wide["N"] >= TRIAL_FLOOR) &
            (wide["R"] >= TRIAL_FLOOR)]
elig_keys = set(map(tuple, elig.reset_index()[["subject_expt_probe", "stimulus"]].values))
print(f"matched (probe x stim) combos (all states >= {TRIAL_FLOOR} trials): {len(elig_keys)}")

mask = df.set_index(["subject_expt_probe", "stimulus"]).index.isin(elig_keys)
sub = df[mask].copy()

out = pd.DataFrame({
    "subject":  sub["subject"].astype(str),
    "session":  sub["subject_expt_probe"].astype(str),
    "stimulus": sub["stimulus"].astype(str),
    "state":    sub["state"].astype(str),
    "is_resp":  sub["is_resp"].astype(int),
})
out["probe_stim"] = out["session"] + "__" + out["stimulus"]
out["neuron_uid"] = (out["session"] + "__" + sub["probe"].astype(str)
                     + "__" + sub["cluster_ids"].astype(str))

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT_PATH, index=False)
print(f"wrote {len(out):,} neuron x state rows -> {OUT_PATH}")
print(f"  subjects {out['subject'].nunique()}, probe_stim units {out['probe_stim'].nunique()}")
for s in STATES:
    ss = out[out["state"] == s]
    print(f"  {s}: {len(ss):,} rows, {100 * ss['is_resp'].mean():.1f}% responders")