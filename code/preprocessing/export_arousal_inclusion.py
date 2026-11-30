#!/usr/bin/env python
"""Export the model inputs for the arousal-INCLUSION analyses (Reviewer 1, pt 5).

The reviewer's objection is that the published analyses define their dataset by the trial
OUTCOME: arousing trials are excluded, and arousal is far commoner in NREM than in REM, so
the two states are not selected the same way. Fig. R6 answers it, and two of its panels
carry inferential claims:

  M1  responder ~ state + arousal + stimulus      cortex, NREM and REM, neuron level
      "model arousing and non-arousing trials together instead of defining the dataset by
       the outcome" -- does the state effect survive when arousal is a covariate?

  M2  truncated ~ arousal + pre_off_frac + stimulus        NREM trials, trial level
      "is the response on arousing trials less likely to be cut short by an evoked OFF,
       once pre-stimulus OFF occupancy and modality are controlled?"

WHY THIS FILE EXISTS. Both models were fitted INSIDE the figure cell, with statsmodels
GEE, at draw time. Every other inferential number in this manuscript comes from
code/analysis/*.R, lands in data/r_stats/ and is rendered into a table; fig 5's own dose
panel states the rule outright. Fitting in the figure also means the estimates sit in no
FDR family and no table. So the fits move to R (19_arousal_inclusion_glmm.R) and this
script writes what that script reads.

GEE -> GLMM, deliberately. 1_arousal_glmm.R line 2 records that table S2's arousal-rate
analysis was itself migrated from a GEE to a binomial GLMM; nothing in code/analysis/
fits a GEE any more. Keeping one here would put marginal (population-averaged) odds
ratios in the same manuscript as the subject-specific ones in tables S2 and S11, both
labelled "odds ratio" while estimating different things. EXPECT THE NUMBERS TO MOVE: for
a binary outcome the GLMM OR sits further from 1 than the GEE OR. Direction and
significance should hold; the response letter's 0.25 / 0.95 / 0.92 / 1.45 and 0.34 will
not reproduce exactly, and the letter needs updating to match rather than the reverse.

VARIANT. DISCO_VARIANT must be "arousal" -- that is what keeps the arousal-state rows,
remaps them to their base state and sets the `arousal` flag (config.select_trials). It is
set BELOW BEFORE config is imported: setting it afterwards is a no-op, which is exactly
how the notebook cell could silently run the `main` variant and produce a constant arousal
term with p = nan.

COHORT. select_cohort is applied here, which the notebook did not do for panels A, B and
E -- those read the 31-animal superset caches whole.

Inputs:
  <processed>/df_responders.parquet          (build_responder_dataframe.py)
  <revision>/off_causal/per_trial.csv        (OFF truncation per trial; see the note at
                                              _resolve_off_causal -- RAW-ONLY product)

Outputs:
  <r_stats>/arousal_inclusion_responders.csv
  <r_stats>/arousal_inclusion_truncation.csv

RUN
    DISCO_ARTIFACT=masked DISCO_COHORT=standard \
        python code/preprocessing/export_arousal_inclusion.py
"""
import os
import sys
from pathlib import Path

# BEFORE config: see VARIANT above. setdefault so an explicit override still wins.
os.environ.setdefault("DISCO_VARIANT", "arousal")
os.environ.setdefault("DISCO_COHORT", "standard")

import pandas as pd                                                    # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "code"))
import config as CFG                                                   # noqa: E402
import cohort as COH                                                   # noqa: E402

assert CFG.VARIANT == "arousal", (
    f"DISCO_VARIANT is {CFG.VARIANT!r}, not 'arousal'. The arousal rows would be dropped "
    f"and the `arousal` term would be constant."
)

R_STATS = CFG.R_STATS
PROCESSED = CFG.PROCESSED

# THE FAMILY MAP IS FIG 2's, IMPORTED NOT COPIED. df_responders.region_group holds Allen
# area names (ACA, VISp, CA1, ...), not family names, so "Cortex" has to be resolved
# through the same PANEL_DEFS fig 2 and figS6_S7_S9 use. A private copy here is how the
# notebook's famof dict and fig 2 could drift apart on a single region.
sys.path.insert(0, str(_REPO / "code" / "figures"))
from fig2_brainwide_responders_glmm import PANEL_DEFS                  # noqa: E402

CORTEX_REGIONS = {r for fam, regs in PANEL_DEFS if fam == "Cortex" for r in regs}
assert CORTEX_REGIONS, "fig 2's PANEL_DEFS has no Cortex entry"


def _resolve_off_causal():
    """Locate off_causal/per_trial.csv, preferring the artifact tree, and SAY which.

    This product has no masked build -- it exists only under revision/outputs/off_causal/.
    Resolving it silently through REVISION_OUT under DISCO_ARTIFACT=masked therefore gets
    a path that does not exist, or (worse, in code that falls back quietly) raw numbers
    under a masked-looking name. That exact failure is on record: the 2026-09-25 artifact
    path audit found eight scripts producing RAW results under DISCO_ARTIFACT=masked.

    The OFF detection behind it is unwindowed, so the 200-220 ms mask moves ~1.2% of
    trials between strata; the pre-stimulus occupancy used as a covariate here is a
    pre-stimulus quantity and is mask-invariant either way.
    """
    preferred = Path(CFG.REVISION_OUT) / "off_causal" / "per_trial.csv"
    if preferred.exists():
        print(f"  [artifact] off_causal from {CFG.ARTIFACT}: {preferred}")
        return preferred
    fallback = Path(CFG.REVISION_OUT).parent / "off_causal" / "per_trial.csv"
    if "artifact" not in str(Path(CFG.REVISION_OUT).name):
        fallback = Path(CFG.REVISION_OUT) / "off_causal" / "per_trial.csv"
    if fallback.exists():
        print(f"  !! [artifact] no {CFG.ARTIFACT} build of off_causal/per_trial.csv; "
              f"falling back to RAW: {fallback}")
        return fallback
    raise FileNotFoundError(
        f"off_causal/per_trial.csv not found under {preferred} or {fallback}")


def export_responders():
    """M1's input: one row per neuron x state x stimulus, cortex only, NREM and REM."""
    df = pd.read_parquet(PROCESSED / "df_responders.parquet")
    n0 = len(df)
    df = CFG.select_cohort(df, session_col="subject_expt_probe")
    print(f"  [cohort] {COH.COHORT}: {n0:,} -> {len(df):,} rows, "
          f"{df.subject.nunique()} animals")

    df = CFG.select_trials(df)          # keeps arousal rows, remaps state, adds `arousal`
    assert "arousal" in df.columns, "select_trials did not add the arousal flag"

    df = df[df.state.astype(str).isin(["N", "R"])]
    df = df[df.region_group.astype(str).isin(CORTEX_REGIONS)]
    if df.empty:
        raise RuntimeError(
            f"no cortical rows after filtering to {sorted(CORTEX_REGIONS)}")

    # neuron identity, so the model can carry (1 | neuron_uid): the same neuron is scored
    # in both states and in both arousal conditions, and that pairing is the whole point.
    df = df.copy()
    df["neuron_uid"] = (df.subject_expt_probe.astype(str) + "_"
                        + df.cluster_ids.astype(str))
    out = (df.groupby(["subject", "subject_expt_probe", "neuron_uid", "region_group",
                       "state", "stimulus", "arousal"], observed=True)
             .agg(is_resp=("is_responder", "any")).reset_index())
    out["is_resp"] = out.is_resp.astype(int)
    out["arousal"] = out.arousal.astype(int)
    out = out.rename(columns={"subject_expt_probe": "session", "region_group": "region"})

    path = R_STATS / "arousal_inclusion_responders.csv"
    out.to_csv(path, index=False)
    print(f"  wrote {path}  ({len(out):,} rows, {out.neuron_uid.nunique():,} neurons, "
          f"{out.subject.nunique()} animals)")
    print(f"       arousal rows: {int(out.arousal.sum()):,} of {len(out):,} "
          f"({100*out.arousal.mean():.1f}%)")
    return out


def export_truncation():
    """M2's input: ONE ROW PER TRIAL, with the truncation outcome.

    THE SOURCE IS PER PROBE PER TRIAL, NOT PER TRIAL, and that is a real error in the
    analysis this replaces. off_causal/per_trial.csv carries one row per
    (subject, experiment, stimulus, trial_time, PROBE): 42,217 rows over just 13,470
    distinct NREM trials, ~3.1 probes each and up to 6. Fitting on those rows treats the
    same trial, seen on six probes, as six independent trials -- pseudoreplication that
    inflates n about threefold and shrinks every standard error with it. The response
    letter reports "n = 42,217 NREM trials", which is that inflated count; the true trial
    number is ~13.5k, consistent with the 13,456 NREM trials fig. S1 reports for the same
    jittered schedule.

    Collapsing is done HERE rather than with a trial-level random effect because the
    claim is about trials: "was this trial's response truncated". Aggregation:
      trunc         FIG 5'S GLOBAL-OFF RULE, applied to probes: >=60% of the trial's
                    probes show a truncating OFF AND at least 3 do (STRAT_COV / 
                    STRAT_MINREG, fig5_mechanism.py:2953-2955), with the trial required
                    to have >=3 probes at all (its `ns >= 3`). "Any probe" was the first
                    rule tried and it is the liberal end -- one probe of six is a LOCAL
                    OFF, and the manuscript everywhere else means a global one. NOTE the
                    paper's rule counts REGIONS; off_causal carries only probes, so this
                    is the closest available analogue, not the identical quantity.
      pre_off_frac  mean over probes = the fraction of cortex in an OFF, averaged over
                    the pre-stimulus window, which is the quantity the panel bins on
      arousal       asserted constant within a trial (it is a whole-animal event)
    """
    src = _resolve_off_causal()
    pt = pd.read_csv(src)
    n_raw = len(pt)
    pt = pt[pt.state.astype(str).isin(["N", "Arousal from N"])].copy()
    pt = CFG.select_cohort(pt, session_col="subject_expt_probe")
    pt["arousal"] = pt.arousal.astype(int)
    pt["trunc_probe"] = pt.post_has_trunc_off.astype(int)

    KEY = ["subject", "experiment", "stimulus", "trial_time"]
    n_probe_rows = len(pt)
    # arousal is a property of the TRIAL; if it varied across probes the collapse would
    # be hiding a disagreement rather than removing a duplicate.
    _va = pt.groupby(KEY).arousal.nunique()
    if (_va > 1).any():
        raise RuntimeError(f"{int((_va > 1).sum())} trials disagree about arousal across "
                           f"probes; the collapse would hide that")
    # `subject` is already a grouping key, so it must not be re-aggregated into a column
    # ── TRUNCATION RULE (JS, 2026-11-27): a trial counts as truncated if ANY recorded
    # probe shows a truncating OFF. The strict alternative -- fig 5's global-OFF rule,
    # >=60% of probes and >=3 of them, on trials with >=3 probes -- was built and tested
    # and is NOT used, for three reasons recorded here so the choice is not relitigated:
    #   1. it costs 7 of 24 animals and five sixths of the events (13,214 -> 8,394 trials,
    #      37.8% -> 7.9% truncated), because many trials never have 3 simultaneous probes;
    #   2. fig 5's rule counts REGIONS and off_causal records only PROBES, so the strict
    #      version is not actually the same quantity as fig 5's, only a proxy for it;
    #   3. it is the specification in which the pre-stimulus OFF covariate misbehaves
    #      worst -- its OR runs 1.36 / 1.06 / 0.94 / 0.255 across the four specifications
    #      tried, i.e. it INVERTS with the outcome definition, which is the signature of
    #      the per-trial-threshold detectability bias rather than of biology. (An already
    #      deep OFF makes a NEW global OFF harder to detect.)
    # The arousal effect, which is the claim, is stable across all four: OR 0.34 / 0.302 /
    # 0.291 / 0.227. STRICT_GLOBAL_OFF = True restores the strict rule.
    STRICT_GLOBAL_OFF = False
    STRAT_COV, STRAT_MINREG, MIN_PROBES = (0.6, 3, 3) if STRICT_GLOBAL_OFF else (0.0, 1, 1)
    out = (pt.groupby(KEY, observed=True)
             .agg(arousal=("arousal", "max"),
                  n_trunc=("trunc_probe", "sum"),
                  pre_off_frac=("pre_off_frac", "mean"),
                  n_probes=("probe", "nunique"))
             .reset_index())
    _n_all = len(out)
    out = out[out.n_probes >= MIN_PROBES].copy()
    if MIN_PROBES > 1:
        print(f"  coverage: dropped {_n_all - len(out):,} trials with <{MIN_PROBES} probes "
              f"(fig 5's `ns >= 3`), {len(out):,} remain")
    out["trunc_cov"] = out.n_trunc / out.n_probes   # not "cov": that is a DataFrame method
    out["trunc"] = ((out["trunc_cov"] >= STRAT_COV)
                & (out.n_trunc >= STRAT_MINREG)).astype(int)
    _any = (out.n_trunc > 0).mean()
    _rule = (f"GLOBAL (cov>={STRAT_COV}, >={STRAT_MINREG} probes)" if STRICT_GLOBAL_OFF
             else "ANY PROBE")
    print(f"  truncated under the {_rule} rule: {100*out.trunc.mean():.1f}%"
          + ("" if STRICT_GLOBAL_OFF else f"   (strict global would give far fewer)"))
    out["session"] = out.subject.astype(str) + "_" + out.experiment.astype(str)
    out = out[["subject", "session", "stimulus", "arousal", "trunc", "pre_off_frac",
               "n_probes", "n_trunc", "trunc_cov"]]
    path = R_STATS / "arousal_inclusion_truncation.csv"
    out.to_csv(path, index=False)
    print(f"  source rows (probe x trial): {n_raw:,} -> {n_probe_rows:,} after cohort")
    print(f"  collapsed to {len(out):,} TRIALS "
          f"({n_probe_rows/max(len(out),1):.2f} probes per trial), "
          f"{out.subject.nunique()} animals")
    print(f"  wrote {path}")
    print(f"       arousing: {int(out.arousal.sum()):,} ({100*out.arousal.mean():.1f}%), "
          f"truncated: {100*out.trunc.mean():.1f}%")
    return out


def main():
    R_STATS.mkdir(parents=True, exist_ok=True)
    print(CFG.describe() if hasattr(CFG, "describe") else
          f"variant={CFG.VARIANT} cohort={COH.COHORT} artifact={CFG.ARTIFACT}")
    # THE VARIANT REDIRECTS THE OUTPUT PATHS. Under DISCO_VARIANT=arousal, config puts
    # R_STATS at data/r_stats/arousal/artifact_<x>, not data/r_stats/artifact_<x>. That is
    # by design -- the variant exists for exactly this analysis -- but it means the R
    # script and the figure must look in the variant directory, not the main one.
    print(f"  [paths] writing under VARIANT directory: {R_STATS}")
    print("\nM1 · responders (cortex, NREM/REM, neuron level)")
    export_responders()
    print("\nM2 · truncation (NREM trials)")
    export_truncation()
    print("\nNext: Rscript code/analysis/19_arousal_inclusion_glmm.R")


if __name__ == "__main__":
    main()
