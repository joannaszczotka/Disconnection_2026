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

# ─── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "processed" / "df_responders.parquet"
OUTPUT_DIR = REPO_ROOT / "data" / "r_stats"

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