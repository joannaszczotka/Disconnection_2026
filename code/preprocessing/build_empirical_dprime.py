#!/usr/bin/env python
"""
Empirical (across-trial) d' per neuron x stimulus x state.

Recovered producer: `revision/outputs/empirical_dprime_full.parquet` had NO script on
disk (it was written from an inline session heredoc on 2026-08-31, i.e. PRE stim-time
fix). The window and formula conventions below were reverse-engineered from the stored
values and validated against them per column:

    pre  = [-0.15, 0)    30 bins @ 5 ms      corr(mu_pre)  = 0.99974
    evk  = [ 0.02, 0.15) 26 bins @ 5 ms      corr(mu_evk)  = 0.99955
                                             corr(sd_evk)  = 0.99858

Per trial: the mean fr_hz inside each window. Across trials: mean, sd (ddof=1), n.

    signal        = mu_evk - mu_pre
    emp_dp        = signal / sd_pre                          <- across-trial SD, SIGNED
    emp_dp_pooled = signal / sqrt((sd_pre^2 + sd_evk^2) / 2)
    pois_dp       = signal * sqrt(T_POIS / mu_pre)
    fano_pre      = sd_pre^2 * T_POIS / mu_pre

T_POIS is the EVOKED window length (0.13 s), including for the pre-window Poisson
conversion. That is what the original did and it is reproduced here deliberately so
the new file is comparable to the old; it is arguably an inconsistency (the pre window
is 0.15 s long) and is flagged rather than silently "fixed".

emp_dp is unbounded when sd_pre -> 0: the old file reached 2.2e7. Nothing is clipped
here — clipping is a consumer's decision — but `sd_pre` and `n` are emitted so callers
can guard, and `emp_dp_pooled` is the better-behaved default.

Source is the POST-fix per-trial parquets written by prep_PSTHs.py.

ARTIFACT-INVARIANT, AND DELIBERATELY SO (harvested into the repo 2026-10-30). This
product reads the RAW per-trial tree under every DISCO_ARTIFACT setting and writes to
SHARED_REVISION_OUT, which does not fork -- the same treatment build_ei_labels_ccg.py
gets, for the same kind of reason. The justification is measured, not assumed: the
stimulus-offset mask edits [0.1975, 0.3425] s (the nominal ~195-220 ms band plus ~120 ms
of forward bleed from re-smoothing), while this script integrates [-0.15, 0) and
[0.02, 0.15). Comparing the raw and masked per-trial trees bin by bin gives max|diff| of
EXACTLY 0.0 inside those windows -- see code/controls/dprime_artifact_invariance.py,
which reproduces the check.

  So there is no masked twin of this file and there should not be one: a second parquet
  differing from the first only in its path would leave no way to tell which drew a
  figure. Consumers should treat d' as invariant rather than as a raw fallback.

  The invariance does NOT extend to anything integrating past ~197 ms. The recruitment
  metric in notebooks/.../_shared_builds.py (_SRC_DPR) uses evk = [0, 0.2) and takes one
  edited bin; the REM heatmaps span to 0.4 s and are affected throughout.

Run:  OMP_NUM_THREADS=4 nice -n 10 python code/preprocessing/build_empirical_dprime.py
"""
from pathlib import Path
import sys, glob, json, time
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/
import config as _cfg

PSTH_DIR  = Path(_cfg.PSTH_SIBLINGS)        # artifact-invariant by construction, see above
OUT_DIR   = Path(_cfg.SHARED_REVISION_OUT)  # SHARED_: does not fork under DISCO_ARTIFACT
OUT_PQ    = OUT_DIR / "empirical_dprime_full.parquet"
MANIFEST  = OUT_DIR / "empirical_dprime_full.manifest.json"

PRE_LO, PRE_HI = -0.15, 0.0
EVK_LO, EVK_HI =  0.02, 0.15
T_POIS = EVK_HI - EVK_LO          # 0.13 s -- see docstring
# With 1-2 trials AUROC is degenerate (it can only be 0 or 1) and d' is meaningless.
# 2.01% of REM rows in the first build were extremes with a MEDIAN of 1 trial. Drop them.
MIN_TRIALS = 5

USECOLS = ["cluster_ids", "bin_time", "fr_hz", "trial_idx", "state", "stimulus",
           "subject_expt_probe", "region_base"]
GK = ["probe", "cluster_ids", "stimulus", "state"]


def log(m): print(m, flush=True)


def one_probe(fp):
    d = pd.read_parquet(fp, columns=USECOLS)
    d = d.rename(columns={"subject_expt_probe": "probe", "region_base": "region"})
    for c in ("probe", "region", "state", "stimulus"):
        d[c] = d[c].astype(str)
    out = {}
    for tag, lo, hi in (("pre", PRE_LO, PRE_HI), ("evk", EVK_LO, EVK_HI)):
        w = d[(d.bin_time >= lo) & (d.bin_time < hi)]
        per_trial = (w.groupby(GK + ["trial_idx"], observed=True, sort=False)
                      .fr_hz.mean().rename("m").reset_index())
        out[f"_t_{tag}"] = per_trial
        out[tag] = (per_trial.groupby(GK, observed=True, sort=False)
                             .m.agg(["mean", "std", "size"])
                             .rename(columns={"mean": f"mu_{tag}", "std": f"sd_{tag}",
                                              "size": f"n_{tag}"}))
    # ---- AUROC: P(evoked trial > baseline trial), tie-corrected, rank-based ----
    # Identical to Mann-Whitney U / (n0*n1) -- i.e. the effect size of the SAME test
    # detect_responders.py uses, so auroc and is_responder cannot contradict each other
    # the way pois_dp does. 0.5 = chance, <0.5 = suppressed, bounded [0,1], and it makes
    # no distributional assumption (unlike d', which assumes a variance model).
    both = pd.concat([out["_t_pre"].assign(g=0), out["_t_evk"].assign(g=1)],
                     ignore_index=True)
    both["r"] = both.groupby(GK, observed=True).m.rank(method="average")
    g1 = both[both.g == 1].groupby(GK, observed=True)
    g0 = both[both.g == 0].groupby(GK, observed=True)
    R1, n1, n0 = g1.r.sum(), g1.size(), g0.size()
    auc = ((R1 - n1*(n1 + 1)/2.0) / (n0*n1)).rename("auroc")

    t = out["pre"].join(out["evk"], how="inner").join(auc, how="left").reset_index()
    reg = (d[GK[:2] + ["region"]].drop_duplicates(GK[:2]))
    t = t.merge(reg, on=GK[:2], how="left")
    t["n"] = t.n_pre.astype("int64")
    t = t[t.n >= MIN_TRIALS]
    t = t.drop(columns=["n_pre", "n_evk"])
    t["signal"]        = t.mu_evk - t.mu_pre
    t["emp_dp"]        = t.signal / t.sd_pre
    t["emp_dp_pooled"] = t.signal / np.sqrt((t.sd_pre**2 + t.sd_evk**2) / 2.0)
    t["pois_dp"]       = t.signal * np.sqrt(T_POIS / t.mu_pre)
    t["fano_pre"]      = t.sd_pre**2 * T_POIS / t.mu_pre
    # Cliff's delta = 2*AUC - 1: the non-parametric analogue of d'. Chance sits at 0
    # (not 0.5), sign gives direction, |delta| is direction-agnostic sensitivity. It is a
    # monotone rescaling of AUROC, so it carries no extra assumption -- it just reads on a
    # d'-like scale. Bounded [-1, 1], so unlike emp_dp it cannot separate "strong" from
    # "enormous"; keep emp_dp_pooled for that.
    t["cliffs_delta"]  = 2.0*t.auroc - 1.0
    t["auroc_abs"]     = (t.auroc - 0.5).abs()      # direction-agnostic sensitivity
    return t


def main():
    files = sorted(glob.glob(str(PSTH_DIR / "*_perCL_trials.parquet")))
    if not files:
        log(f"FATAL: no *_perCL_trials.parquet under {PSTH_DIR}"); return 1
    log(f"empirical d' from {len(files)} post-fix per-trial parquets")
    log(f"  pre = [{PRE_LO}, {PRE_HI})   evk = [{EVK_LO}, {EVK_HI})   T_POIS = {T_POIS}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parts, failed, t0 = [], [], time.time()
    for i, fp in enumerate(files, 1):
        name = Path(fp).name
        try:
            t = one_probe(fp)
            parts.append(t)
            if i % 20 == 0 or i == len(files):
                log(f"  [{i:>3}/{len(files)}] {len(t):>6,} rows  "
                    f"({time.time()-t0:.0f}s elapsed)")
        except Exception as e:
            failed.append((name, repr(e))); log(f"  !! {name}: {e!r}")
    if not parts:
        log("FATAL: every probe failed"); return 1
    df = pd.concat(parts, ignore_index=True)
    COLS = ["cluster_ids", "state", "stimulus", "mu_pre", "sd_pre", "mu_evk", "sd_evk",
            "n", "signal", "emp_dp", "emp_dp_pooled", "pois_dp", "fano_pre",
            "auroc", "auroc_abs", "cliffs_delta", "probe", "region"]
    df = df[COLS]
    _tmp = OUT_PQ.with_suffix(".parquet.tmp")
    df.to_parquet(_tmp, index=False, compression="zstd")
    _tmp.replace(OUT_PQ)                      # atomic on the same filesystem
    log(f"\nwrote {OUT_PQ}  ({len(df):,} rows, "
        f"{OUT_PQ.stat().st_size/1e6:.1f} MB)")
    log(f"  neurons {df.groupby(['probe','cluster_ids']).ngroups:,} | "
        f"stimuli {df.stimulus.nunique()} | states {sorted(df.state.unique())}")
    for s in ["W", "N", "R"]:
        _a = df[df.state == s].auroc
        _d = df[df.state == s].cliffs_delta
        log(f"  {s}: AUROC median {_a.median():.4f} | %>0.5 {100*(_a>0.5).mean():4.1f}% | "
            f"Cliff's delta median {_d.median():+.4f} | median |delta| {_d.abs().median():.4f}")
        v = df[df.state == s].emp_dp
        if len(v):
            log(f"  {s}: n={len(v):>7,} median {v.median():+.4f} "
                f"%neg {100*(v<0).mean():4.1f}%  median n_trials {df[df.state==s].n.median():.0f}")
    MANIFEST.write_text(json.dumps(
        {"n_files": len(files), "n_failed": len(failed), "failed": failed,
         "rows": int(len(df)), "pre": [PRE_LO, PRE_HI], "evk": [EVK_LO, EVK_HI],
         "T_POIS": T_POIS, "source": str(PSTH_DIR)}, indent=2))
    if failed:
        log(f"\n{len(failed)} probe(s) FAILED -- see manifest"); return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
