"""Stage the crowding / discriminability table for the R mixed models (fig S24).

WHY THIS EXISTS. fig S24 carries the paper's crowding claim -- that REM intrinsic firing
occupying the sensory-response range is what costs discriminability -- and its five
panels show medians, bootstrap CIs and a decile dose-response, but NO inferential
statistic. The hierarchical fit that supports the claim exists only inside
rem_dprime.ipynb cell 36, in statsmodels, and is not part of the figure. This stages the
table so the fit can live in code/analysis/15_crowding_lmm.R like every other model.

THE CROWDING INDEX, exactly as the notebook defines it:

    C = (REM pre-stimulus rate - wake pre-stimulus rate) / (wake evoked - wake pre)

i.e. how far REM baseline has risen expressed in units of the wake response increment.
C = 1 means REM resting firing has risen by the entire size of the wake response.

INCLUSIONS, also as the notebook has them, and each for a reason:
  wake responder            the population the claim is about
  signal > 0.5 Hz           a wake response too small to lose is uninformative
  n >= 5 trials             below this AUROC is degenerate and d' meaningless
  C >= 0                    negative C means REM firing sits BELOW the wake baseline,
                            where discriminability is low for detectability reasons
                            rather than crowding; including it bends the curve into a
                            spurious inverted-U

Covariates staged with the outcome, each earning its place: wake discriminability
(neurons that discriminate better in wake have more to lose, so without it crowding
could stand in for wake responsiveness), wake peak latency (late-responding neurons were
the ones most affected in the NREM analysis), and anatomical tier.

Reads:  <revision>/empirical_dprime_full.parquet  (code/preprocessing/build_empirical_dprime.py)
        data/processed/df_responders.parquet      (code/preprocessing/build_responder_dataframe.py)
Writes: data/r_stats/<artifact>/crowding/inputs/per_neuron_stimulus.csv

Run: python code/preprocessing/stage_crowding_for_r.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as _cfg
import regions as _R

MIN_TRIALS, MIN_RESP = 5, 0.5
K = ["probe", "cluster_ids", "stimulus"]


def tier_of(region):
    r = str(region)
    if r in getattr(_R, "EXCLUDE_REGIONS_ALWAYS", set()):
        return None
    if r in _R.CORTEX_SET:
        return "cortex"
    if r in _R.BRAINSTEM_SET:
        return "brainstem"
    return None            # thalamus is not separated here; the notebook used the same
                           # two-tier split for this model (cortex vs brainstem)


def main():
    ed = pd.read_parquet(_cfg.SHARED_REVISION_OUT / "empirical_dprime_full.parquet")
    ed = _cfg.select_cohort(ed, "probe")
    ed = ed[ed.n >= MIN_TRIALS]

    # sd_pre comes along because d' is mu_diff / sd and blows up when sd -> 0: the raw
    # column reaches 3.9e6, which is a variance-estimation artifact, not a discriminability.
    # AUROC has no such pathology, being bounded. The R script uses sd to exclude the
    # undefined rows rather than winsorising at an arbitrary percentile.
    w = (ed[ed.state == "W"][K + ["auroc", "emp_dp", "mu_pre", "mu_evk", "sd_pre",
                                  "signal", "region"]]
         .rename(columns={"auroc": "aW", "emp_dp": "dW", "mu_pre": "preW",
                          "mu_evk": "evkW", "sd_pre": "sdW"}))
    r = (ed[ed.state == "R"][K + ["auroc", "emp_dp", "mu_pre", "sd_pre"]]
         .rename(columns={"auroc": "aR", "emp_dp": "dR", "mu_pre": "preR",
                          "sd_pre": "sdR"}))
    X = w.merge(r, on=K)

    rr = pd.read_parquet(_cfg.SHARED_PROCESSED / "df_responders.parquet",
                         columns=["subject_expt_probe", "cluster_ids", "stimulus", "state",
                                  "is_responder", "exc_peak_s"]
                         ).rename(columns={"subject_expt_probe": "probe"})
    rr = rr[rr.state == "W"].drop(columns="state").drop_duplicates(K)
    X = X.merge(rr, on=K, how="inner")

    n0 = len(X)
    X = X[(X.is_responder == True) & (X.signal > MIN_RESP)].copy()
    X["Cidx"] = (X.preR - X.preW) / (X.evkW - X.preW)
    # Keep EVERY wake responder. The crowding model wants C >= 0 (negative C means REM
    # firing sits below the wake baseline, where discriminability is low for
    # detectability reasons rather than crowding, which bends the curve into a spurious
    # inverted-U) -- but the wake-vs-REM state contrast in panel E is over all wake
    # responders, so the restriction is a FLAG the R script applies, not a filter here.
    X["in_crowding"] = (np.isfinite(X.Cidx) & (X.Cidx >= 0)).astype(int)
    X["tier"] = X.region.map(tier_of)
    X = X[X.tier.notna()].copy()

    # split on "_", not "-": the probe key is ANPIX30-Krapotkin_discoflow-day1_imec0,
    # so splitting on "-" yields "ANPIX30" and no cohort lookup can match it. The
    # notebook has the same split and gets away with it by never filtering.
    X["animal"] = X.probe.astype(str).str.split("_").str[0]
    X["session"] = X.probe.astype(str).str.rsplit("_", n=1).str[0]
    X["lat_ms"] = X.exc_peak_s.astype(float) * 1000.0

    cols = ["animal", "session", "probe", "cluster_ids", "stimulus", "region", "tier",
            "Cidx", "in_crowding", "aR", "aW", "dR", "dW", "sdW", "sdR",
            "lat_ms", "signal"]
    out_dir = _cfg.R_STATS / "crowding" / "inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "per_neuron_stimulus.csv"
    X[cols].to_csv(out, index=False)

    print(f"wrote {out}")
    print(f"  {n0:,} wake-REM pairs -> {len(X):,} wake responders "
          f"({int(X.in_crowding.sum()):,} with C >= 0, the crowding subset)")
    print(f"  {X.animal.nunique()} animals | {X.session.nunique()} sessions | "
          f"{X.probe.nunique()} probes | tiers {dict(X.tier.value_counts())}")
    print(f"  crowding index: median {X.Cidx.median():.2f}, "
          f"SD {X.Cidx.std():.2f}, range {X.Cidx.min():.2f}-{X.Cidx.quantile(.99):.2f} (p99)")
    print(f"  latency available on {100*X.lat_ms.notna().mean():.0f}% of rows")


if __name__ == "__main__":
    main()
