"""
Build merged responder + histology dataframe from raw per-cluster data.

Reads the unified responder lookup table and extracts the histology (region)
label from per-cluster averaged CSV files, merges them, and applies the
canonical region-grouping rules. Output is a single small parquet file used
by all downstream Figure 2 analyses (export to R + figure script).

This is the only place in the Figure 2 pipeline that touches the raw data.
After running once, all downstream scripts read the small parquet.

Inputs:
    DATA_ROOT/disco-per-cl/psths/unified_responder_lookup.parquet
    DATA_ROOT/disco-per-cl/psths/*_perCL_avg.parquet   (histology column only)

Output:
    data/processed/df_responders.parquet
        Identifier + anatomy columns: subject, subject_expt_probe, probe,
            cluster_ids, histology, region_group, state, stimulus.
        Responder flags: is_responder, is_excitatory, is_inhibitory.
        Plus all timing/measurement columns from unified_responder_lookup.parquet:
            n_trials, bin_dt_s, exc_onset_s, exc_peak_s, exc_dur_s,
            inh_onset_s, inh_trough_s, inh_dur_s.

DATA_ROOT can be overridden via the DISCOFLOW_DATA_ROOT environment variable.
"""

import glob
import os
import re
from pathlib import Path

import pandas as pd

# ─── Paths ────────────────────────────────────────────────────────────────
DATA_ROOT = Path(os.environ.get(
    "DISCOFLOW_DATA_ROOT",
    "/Volumes/npx_nfs/shared_s3",
))
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import PSTH_DIR, PSTH_SIBLINGS, PROCESSED   # DISCO_ARTIFACT switches these
# ── responder variant selection ───────────────────────────────────────────────
# detect_responders.py writes one lookup per variant, suffixed the same way:
#   DISCO_SIGNAL = fr_hz (default) | spike_count      -> "" | "_raw"
#   DISCO_FDR    = bh    (default) | none             -> "" | "_nofdr"
# Without this the three robustness variants have no consumer at all. Outputs are
# suffixed to match, so variants never overwrite the primary result.
_SIGNAL = os.environ.get("DISCO_SIGNAL", "fr_hz").lower()
_FDR    = os.environ.get("DISCO_FDR", "bh").lower()
_SUFFIX = ("" if _SIGNAL == "fr_hz" else "_raw") + ("" if _FDR == "bh" else "_nofdr")

RESPONDERS_PQ = PSTH_DIR / f"unified_responder_lookup{_SUFFIX}.parquet"
AVG_GLOB = str(PSTH_DIR / "*_perCL_avg.parquet")

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROCESSED / f"df_responders{_SUFFIX}.parquet"

import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code"))   # noqa: E402
import cohort                                                      # noqa: E402

# ─── Constants ────────────────────────────────────────────────────────────
KEEP_STATES = ["W", "N", "R"]
STIMULI = ["flash", "click", "puff"]

# Canonical source of truth for region grouping. Lives only here; downstream
# scripts read region_group as a column from the parquet.
REGION_GROUP_RULES = {
    "CA1": [r"^CA1"], "CA2": [r"^CA2"], "CA3": [r"^CA3"],
    "DG": [r"^DG"], "HPF": [r"^HPF"], "SUB": [r"^SUB"], "POST": [r"^POST"],
    "CP": [r"^CP"], "SNr": [r"^SNr"], "SNc": [r"^SNc"],
    "LS": [r"^LS"], "STR": [r"^STR"], "GP": [r"^GP"],
    "PAL": [r"^PAL"], "SF": [r"^SF$"],
    "MB": [r"^MB"], "SC": [r"^SC(?!O)"], "MRN": [r"^MRN"],
    "IC": [r"^IC"], "APN": [r"^APN"], "PPT": [r"^PPT"],
    "RN": [r"^RN"], "RPF": [r"^RPF"], "PAG": [r"^PAG"],
    "NOT": [r"^NOT"], "NPC": [r"^NPC"], "CS": [r"^CS$"],
    "PRNc": [r"^PRNc"], "VTA": [r"^VTA"], "P": [r"^P$"],
    "LP": [r"^LP$"], "MD": [r"^MD$"], "VAL": [r"^VAL"],
    "PO": [r"^PO$"], "LG": [r"^LG"], "MG": [r"^MG"],
    "VPM": [r"^VPM"], "VPL": [r"^VPL"], "LD": [r"^LD$"],
    "RT": [r"^RT$"], "VM": [r"^VM$"], "CL": [r"^CL$"],
    "CM": [r"^CM$"], "PF": [r"^PF$"], "PCN": [r"^PCN"], "PVT": [r"^PVT"],
    "CUL": [r"^CUL"], "CENT": [r"^CENT"], "CUN": [r"^CUN"], "CB": [r"^CB"],
    "VISpm": [r"^VISpm"], "VISam": [r"^VISam"],
    "VISp": [r"^VISp"], "VISa": [r"^VISa"], "VISl": [r"^VISl"],
    "RSP": [r"^RSP"], "MOp": [r"^MOp"], "MOs": [r"^MOs"],
    "ACA": [r"^ACA"], "SSp": [r"^SSp"], "SSs": [r"^SSs"], "AUD": [r"^AUD"],
    "ZI": [r"^ZI"], "LH": [r"^LH$"], "MH": [r"^MH$"],
}


# ─── Helpers ──────────────────────────────────────────────────────────────
def assign_region_group(label):
    s = str(label).strip()
    for grp, pats in REGION_GROUP_RULES.items():
        if any(re.match(pat, s) for pat in pats):
            return grp
    return ""


def coerce_to_bool(series):
    """Convert various truthy representations to a clean bool Series."""
    s = series.copy()
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).astype(float).astype(int).astype(bool)
    s = s.astype(str).str.strip().str.lower()
    return s.isin({"true", "1", "t", "yes", "y"}).astype(bool)


def load_responders():
    if not RESPONDERS_PQ.exists():
        raise SystemExit(f"Missing {RESPONDERS_PQ}\n"
                         f"Run detect_responders.py with DISCO_SIGNAL={_SIGNAL} "
                         f"DISCO_FDR={_FDR} first.")
    df = pd.read_parquet(RESPONDERS_PQ)
    df["state"] = df["state"].astype(str).str.strip()
    df["stimulus"] = df["stimulus"].astype(str).str.strip().str.lower()
    # SUPERSET: KEEP native arousal states ('Arousal from N/R') alongside W/N/R — do NOT
    # remap here. config.select_trials does the per-variant transform at read (main/day
    # drop them; arousal remaps to base state + adds the `arousal` flag).
    df = df[df["state"].isin(KEEP_STATES + ["Arousal from N", "Arousal from R"])].copy()

    # Relabel the stimuli that mean something different in the FAST_ISI animals BEFORE
    # the STIMULI filter, so their 2.087 s train click cannot enter as "click". Without
    # this the filter below passes it, silently pooling two click designs into every
    # responder table, GLMM and count export downstream. Same correction that
    # build_psth_cache applies to the region caches; see cohort.STIMULUS_RENAMES.
    _subj = df["subject_expt_probe"].astype(str).str.split("_").str[0]
    _fast = _subj.isin(cohort.FAST_ISI)
    if _fast.any():
        df.loc[_fast, "stimulus"] = (
            df.loc[_fast, "stimulus"].replace(cohort.STIMULUS_RENAMES)
        )
        n_by = df.loc[_fast].groupby([_subj[_fast], df.loc[_fast, "stimulus"]]).size()
        print("  relabelled FAST_ISI stimuli (then excluded by the STIMULI filter):")
        for (subj, stim), n in n_by.items():
            print(f"      {subj:24s} {stim:16s} {n:>9,} rows")

    df = df[df["stimulus"].isin(STIMULI)].copy()

    for col in ["is_excitatory", "is_inhibitory"]:
        df[col] = coerce_to_bool(df[col])
    df["is_responder"] = df["is_excitatory"] | df["is_inhibitory"]
    df["subject"] = df["subject_expt_probe"].str.extract(r"^(ANPIX\d+-\w+)")
    df["probe"] = df["subject_expt_probe"].str.extract(r"_(imec\d+)$")
    df = df.dropna(subset=["subject"]).copy()
    return df


def load_histology():
    chunks = []
    for af in sorted(glob.glob(AVG_GLOB)):
        try:
            tmp = pd.read_parquet(
                af,
                columns=["cluster_ids", "histology", "subject_expt_probe"],
            )
            chunks.append(tmp.drop_duplicates(
                subset=["cluster_ids", "subject_expt_probe"]
            ))
        except Exception:
            pass
    return pd.concat(chunks, ignore_index=True).drop_duplicates(
        subset=["cluster_ids", "subject_expt_probe"]
    )


# ─── Main ─────────────────────────────────────────────────────────────────
def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Loading responders...")
    df_resp = load_responders()
    print(f"  {len(df_resp)} rows, {df_resp['subject'].nunique()} subjects")

    print("Loading histology from per-cluster files...")
    df_hist = load_histology()
    print(f"  {len(df_hist)} unique (cluster, session) rows")

    print("Merging + assigning region groups...")
    df = df_resp.merge(
        df_hist, on=["cluster_ids", "subject_expt_probe"], how="left"
    )
    df = df.dropna(subset=["histology"]).copy()
    df["histology"] = df["histology"].astype(str).str.strip()
    df["region_group"] = df["histology"].map(assign_region_group)
    # NOTE: rows whose histology doesn't match any REGION_GROUP_RULES pattern
    # get region_group="" — they're kept in the parquet so the file faithfully
    # represents every unit with responder + histology data. Downstream figure
    # scripts that only want certain region groups should filter explicitly.

    # Drop internal join artifact, keep everything else from the lookup
    df = df.drop(columns=["_key"], errors="ignore")

    # Reorder for readability: identifiers, anatomy, condition, responder flags,
    # then the timing columns from the lookup
    LEAD_COLS = [
        "subject", "subject_expt_probe", "probe", "cluster_ids",
        "histology", "region_group", "state", "stimulus",
        "is_responder", "is_excitatory", "is_inhibitory",
    ]
    rest = [c for c in df.columns if c not in LEAD_COLS]
    df = df[[c for c in LEAD_COLS if c in df.columns] + rest]

    print(f"\nFinal: {len(df)} rows, {df['cluster_ids'].nunique()} clusters, "
          f"{df['subject'].nunique()} subjects")
    print(f"  Region groups: {df['region_group'].nunique()}")
    print(f"  Stimuli: {sorted(df['stimulus'].unique())}")
    print(f"  States: {sorted(df['state'].unique())}")

    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()