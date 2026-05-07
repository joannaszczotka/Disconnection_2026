"""
Export session-level responder counts for R GLMM analysis (Figure 2).

Reads the processed responder dataframe and aggregates to session × region × state
counts (n_resp / n_total) per stimulus modality. These CSVs are the input to
glmm_responders.R, which fits binomial GLMMs with subject as random intercept.

Inputs:
    data/processed/df_responders.parquet  (from build_responder_dataframe.py)

Outputs:
    data/r_stats/session_counts_{flash,click,puff,all}.csv

Run after build_responder_dataframe.py and before glmm_responders.R.
"""

from pathlib import Path

import pandas as pd

# ─── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "processed" / "df_responders.parquet"
OUTPUT_DIR = REPO_ROOT / "data" / "r_stats"

# ─── Constants ────────────────────────────────────────────────────────────
STIMULI = ["flash", "click", "puff"]


# ─── Main ─────────────────────────────────────────────────────────────────
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PATH)
    print(f"Loaded {len(df):,} rows from {DATA_PATH.name}")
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

    # Per-stimulus session counts
    for stim in STIMULI:
        nr = neuron_resp[neuron_resp["stimulus"] == stim]
        sess = (
            nr.groupby(
                ["subject", "subject_expt_probe", "probe",
                 "region_group", "state"],
                observed=True,
            )
            .agg(n_total=("is_resp", "size"), n_resp=("is_resp", "sum"))
            .reset_index()
        )
        sess.columns = [
            "subject", "session", "probe", "region", "state",
            "n_total", "n_resp",
        ]
        sess["n_fail"] = sess["n_total"] - sess["n_resp"]
        out_path = OUTPUT_DIR / f"session_counts_{stim}.csv"
        sess.to_csv(out_path, index=False)
        print(f"  {stim}: {len(sess)} rows → {out_path.name}")

    # All modalities (deduplicated: a neuron is a responder if it responds to any stim)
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
    sess_all = (
        neuron_any
        .groupby(
            ["subject", "subject_expt_probe", "probe",
             "region_group", "state"],
            observed=True,
        )
        .agg(n_total=("is_resp", "size"), n_resp=("is_resp", "sum"))
        .reset_index()
    )
    sess_all.columns = [
        "subject", "session", "probe", "region", "state", "n_total", "n_resp",
    ]
    sess_all["n_fail"] = sess_all["n_total"] - sess_all["n_resp"]
    out_path = OUTPUT_DIR / "session_counts_all.csv"
    sess_all.to_csv(out_path, index=False)
    print(f"  all: {len(sess_all)} rows → {out_path.name}")

    print(f"\nDone. CSVs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()