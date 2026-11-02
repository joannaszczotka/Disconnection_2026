"""
Export responder data for R GLMM analysis (Figure 2).

Produces two granularities from the processed responder dataframe:

  1. session × region × state counts (n_resp / n_total)  -> session_counts_{stim}.csv
     used for the descriptive change-from-wake bars/dots in fig2_responders.py.

  2. neuron × state responder flags (is_resp 0/1)         -> neuron_responders_{stim}.csv
     used by glmm_responders.R for the neuron-level binomial GLMM. Keeping
     neuron identity lets the model carry a (1|neuron_uid) random effect, so the
     same-neurons-across-states dependency is handled (cannot be done from the
     aggregated counts, which discard neuron identity).

Inputs:
    data/processed/df_responders.parquet  (from build_responder_dataframe.py)

Outputs:
    data/r_stats/session_counts_{flash,click,puff,all}.csv
    data/r_stats/neuron_responders_{flash,click,puff,all}.csv

Run after build_responder_dataframe.py and before glmm_responders.R.
"""

from pathlib import Path

import pandas as pd

import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import R_STATS, PROCESSED         # DISCO_ARTIFACT switches these

# ─── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
# df_responders is ARTIFACT-AWARE: build_responder_dataframe.py writes it to
# config.PROCESSED, which is data/processed under DISCO_ARTIFACT=raw (identical to the
# old hardcoded path, so published output is unchanged) and .../artifact_masked under
# masked. This read the raw file unconditionally while writing into r_stats/
# artifact_masked/ -- correctly-named outputs with raw content, which nothing
# downstream can detect.
DATA_PATH = PROCESSED / "df_responders.parquet"
OUTPUT_DIR = R_STATS

# ─── Constants ────────────────────────────────────────────────────────────
STIMULI = ["flash", "click", "puff"]


# ─── Helpers ──────────────────────────────────────────────────────────────
def write_session_counts(neuron_df, out_name):
    """Aggregate neuron×state rows to session × region × state counts."""
    sess = (
        neuron_df.groupby(
            ["subject", "subject_expt_probe", "probe", "region_group", "state"],
            observed=True,
        )
        .agg(n_total=("is_resp", "size"), n_resp=("is_resp", "sum"))
        .reset_index()
    )
    sess.columns = [
        "subject", "session", "probe", "region", "state", "n_total", "n_resp",
    ]
    sess["n_fail"] = sess["n_total"] - sess["n_resp"]
    path = OUTPUT_DIR / out_name
    sess.to_csv(path, index=False)
    print(f"    session counts: {len(sess):>5} rows -> {path.name}")


def write_neuron_level(neuron_df, out_name):
    """One row per neuron × state, with a unique neuron id for the GLMM."""
    nr = neuron_df.copy()
    nr["neuron_uid"] = (
        nr["subject_expt_probe"].astype(str) + "__"
        + nr["probe"].astype(str) + "__"
        + nr["cluster_ids"].astype(str)
    )
    out = nr[["subject", "subject_expt_probe", "neuron_uid",
              "region_group", "state"]].copy()
    out["is_resp"] = nr["is_resp"].astype(int)
    out.columns = ["subject", "session", "neuron_uid", "region", "state", "is_resp"]
    path = OUTPUT_DIR / out_name
    out.to_csv(path, index=False)
    print(f"    neuron level:   {len(out):>5} neuron×state rows -> {path.name}")


# ─── Main ─────────────────────────────────────────────────────────────────
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PATH)
    print(f"Loaded {len(df):,} rows from {DATA_PATH.name}")

    # ── honour the R model's contract, loudly ─────────────────────────────────
    # 2_responders_glmm.R fits `is_resp ~ state` with state a THREE-level factor
    # (factor(levels=c("W","N","R")), line 117) and loops over regions with
    # d[d$region == reg, ]. Two things therefore must not reach it:
    #   1. region_group == ""  — build_responder_dataframe deliberately keeps
    #      histology that matches no REGION_GROUP_RULES pattern (white-matter
    #      tracts and non-specific labels: ProS, root, TH, cing, dhc, ccb, fp,
    #      ml, alv, ccs...). Written to CSV those become empty fields, which R
    #      reads as NA; the region subset then contains NA rows and
    #      sum(state=="W") evaluates to NA, halting the script.
    #   2. the arousal states — factor() with 3 levels turns 'Arousal from N/R'
    #      into NA, with the same consequence.
    # They stay in df_responders (which is meant to be faithful); they are
    # excluded here, for this consumer only.
    R_STATES = ["W", "N", "R"]
    _n0 = len(df)
    _unmapped = df.region_group.astype(str).str.strip() == ""
    _nrn = df.loc[_unmapped].groupby(["subject_expt_probe", "cluster_ids"]).ngroups
    df = df[~_unmapped]
    print(f"  dropped {_unmapped.sum():,} rows ({_nrn:,} neurons) with unmapped region_group")
    _other = ~df.state.astype(str).isin(R_STATES)
    if _other.any():
        print(f"  dropped {_other.sum():,} rows in states outside {R_STATES}: "
              f"{sorted(df.loc[_other, 'state'].astype(str).unique())}")
        df = df[~_other]
    print(f"  {len(df):,} rows remain of {_n0:,} for the 3-state neuron GLMM")
    assert df.region_group.astype(str).str.strip().ne("").all(), "empty region_group survived"
    assert set(df.state.astype(str).unique()) <= set(R_STATES), "unexpected state survived"
    print(f"  {df['subject'].nunique()} subjects, "
          f"{df['cluster_ids'].nunique()} clusters")

    # Per-neuron responder flag (per state × stimulus)
    neuron_resp = (
        df.groupby(
            ["subject", "subject_expt_probe", "probe", "cluster_ids",
             "region_group", "state", "stimulus"],
            observed=True,
        )
        .agg(is_resp=("is_responder", "any"))
        .reset_index()
    )

    # Per-stimulus outputs
    for stim in STIMULI:
        nr = neuron_resp[neuron_resp["stimulus"] == stim]
        print(f"  {stim}:")
        write_session_counts(nr, f"session_counts_{stim}.csv")
        write_neuron_level(nr, f"neuron_responders_{stim}.csv")

    # All modalities (deduplicated: a neuron responds if it responds to any stim)
    neuron_any = (
        neuron_resp
        .groupby(
            ["subject", "subject_expt_probe", "probe", "cluster_ids",
             "region_group", "state"],
            observed=True,
        )
        .agg(is_resp=("is_resp", "any"))
        .reset_index()
    )
    print("  all:")
    write_session_counts(neuron_any, "session_counts_all.csv")
    write_neuron_level(neuron_any, "neuron_responders_all.csv")

    print(f"\nDone. CSVs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()