"""
build_fig5_for_r.py — per-TRIAL inputs for the Fig 5 mechanism models.

The Fig 5 paragraph makes six single-trial claims. This stages one tidy CSV per model
family so `code/analysis/12_fig5_mechanism_lmm.R` can fit them with the same random
structure the rest of the paper uses (subject -> session -> sep -> region).

  NREM, OFF timing   tau_ms, cos_win ~ off_onset_ms   fig5_cos_off.csv
                     d_active_pct    ~ off_onset_ms   fig5_neurons_active.csv  (state N)
  REM, crowding      tau_ms, cos_win ~ frac50         fig5_cos_crowd.csv
                     d_active_pct    ~ frac50         fig5_neurons_active.csv  (state R)
  arousal            aroused         ~ swa_log (N)    fig5_arousal.csv
                     aroused         ~ pre_rate (R)   fig5_arousal.csv
  TIER interaction   tau_ms ~ off_z   * tier          fig5_cos_off_tier.csv    (panels B,C)
                     tau_ms ~ crowd_z * tier          fig5_cos_crowd_tier.csv  (panels G,H)

TIER ARM, 2026-11-02 -- Fig. 5 now shows the cosine trajectory for CORTEX and BRAINSTEM
side by side (B/C in NREM, G/H in REM), and the claim those four panels make is that
cortical OFF periods degrade the CORTICAL trajectory while the brainstem one is spared.
A significant cortex model next to a non-significant brainstem model does not show that --
it is an argument from absence, and invites "brainstem is just underpowered". The test is
the tier INTERACTION, so the two arms have to be staged into ONE long frame with a `tier`
column. Brainstem reads cosine_hybrid_per_trial_wtemplate_brainstem: same wake template,
same time grid (md5-identical), same tau definition, same joins; the only difference is
which units entered the cosine.

The pooled frames are written to SEPARATE *_tier.csv files that also carry the cortex rows,
so fig5_cos_off.csv / fig5_cos_crowd.csv stay byte-identical and nothing reading them moves.

OUTCOME CHANGE, 2026-11-02 -- M2 and M4 no longer fit "cortical reach".
Panels C and H used to plot reach_per_trial, which counts RECRUITED REGIONS (ns is 3 to 7
per trial), so a 0-7 region count was being modelled as a population measure. The outcome
is now `d_active_pct` = "delta neurons active (%)": per trial, the % of that trial's
cortical units crossing 1 SD above their own baseline at any point in 0-190 ms, minus the
same count over the 190 ms BEFORE the stimulus, so each trial carries its own chance level.
It is staged by code/preprocessing/stage_neurons_active_per_trial.py from
active_timecourse (the notebook's `cum_ch`), and reach_per_trial.parquet is a DEAD input
that nothing in this chain reads any more. M2/M4 numbers are NOT comparable to the old ones.

tau_ms is the SAME quantity as in build_cos_for_r.py -- time from peak to the first
crossing below half-peak -- applied per trial rather than per averaged curve. It is the
measure the text's "how long the pattern lasts" claim needs; a mean cosine over a fixed
0-200 ms window cannot express persistence and is flat against OFF onset.

Cosine is scored against the WAKE template throughout (cosine_hybrid_per_trial_wtemplate),
so NREM and REM rows are commensurable.

Outputs: <r_stats>/fig5/inputs/*.csv          (artifact-aware; see config.R_STATS)
         <r_stats>/fig5/inputs/PROVENANCE.json   which tree each cache came from
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import config as cfg
import cohort as _cohort
sys.path.insert(0, str(ROOT / "notebooks"))
from nbpaths import R_STATS, PSTH_DIR, REVISION_OUT

WT    = Path(cfg.PROCESSED) / "cosine_curves" / "per_trial_wtemplate"
# Same product on the brainstem region set (DISCO_COSINE_TIER=brainstem in
# build_cosine_per_trial.py). Resolve BOTH arms through cfg.PROCESSED, which forks on
# DISCO_ARTIFACT: each arm holds its own build, so a path that did not fork would mix a
# masked cortex arm with a raw brainstem arm -- exactly the comparison the interaction is
# not allowed to be confounded by. Same files the fig 5 panels read.
WT_BS = Path(cfg.PROCESSED) / "cosine_curves" / "per_trial_wtemplate_brainstem"
OFFP  = Path(R_STATS) / "off_qf/off_lmm/inputs/off_truncation_aligned/per_trial.csv"
CACHE = Path(REVISION_OUT) / "rebuttal_cache"
RAW_CACHE = Path(cfg.SHARED_REVISION_OUT) / "rebuttal_cache"
OUT   = Path(R_STATS) / "fig5" / "inputs"
OUT.mkdir(parents=True, exist_ok=True)
CHUNK = 200_000

# rebuttal_cache is MIXED: most products exist only in the raw tree. A bare
# CACHE/<name> therefore resolves to a nearly empty directory under
# DISCO_ARTIFACT=masked, and a bare RAW path would silently feed raw data into a run
# labelled masked. _cache() prefers the masked build where one exists, falls back to raw
# where none does, and RECORDS which -- so the fallback is visible in PROVENANCE.json
# rather than implied by the flag. Same pattern as the mechanism-figure notebook.
PROV = {}


def _cache(name):
    m, r = CACHE / name, RAW_CACHE / name
    if m.exists():
        PROV[name] = "masked" if m != r else "raw"
        return m
    if not r.exists():
        raise FileNotFoundError(f"{name} missing from both {CACHE} and {RAW_CACHE}")
    PROV[name] = "raw (NO masked build)"
    return r


def time_to_half_peak(t_ms, y):
    """Identical definition to build_cos_for_r.time_to_half_peak."""
    pk = int(np.argmax(y))
    if y[pk] <= 0:
        return np.nan
    post, t_post = y[pk:], t_ms[pk:]
    below = np.where(post <= y[pk] / 2.0)[0]
    if len(below) == 0:
        return np.nan
    fb = below[0]
    if fb == 0:
        return 0.0
    y0, y1 = post[fb - 1], post[fb]
    t0, t1 = t_post[fb - 1], t_post[fb]
    frac = 0.0 if y0 == y1 else (y0 - y[pk] / 2.0) / (y0 - y1)
    return float(t0 + frac * (t1 - t0) - t_ms[pk])


def per_trial_cosine(src=WT):
    """Stream a wake-template table, returning per region-trial tau and cos_win.

    `src` selects the TIER -- WT is the cortical product (284 MB), WT_BS the brainstem one
    (251 MB). Both carry the same columns and the same time grid, so tau_ms and cos_win are
    the same quantities computed by the same code on both arms; nothing here is tier-aware.
    """
    tg = pd.read_csv(src / "time_grid.csv")
    cols = [f"cos_{i}" for i in tg.time_bin_idx]
    t_ms = tg.time_s.values * 1e3
    win = np.array([(0 <= t < 200) for t in t_ms])
    # cos_early: the SEPARATION window. The OFF strata differ by when the OFF starts
    # (50-130 vs 130-200 ms post-stimulus, i.e. roughly -20 to +60 and +60 to +130 ms on
    # this peak-aligned grid), so the interval in which one stratum has had an OFF and the
    # other has not is the first ~80 ms after the peak. cos_win averages 0-200 ms, across
    # which the two trajectories CROSS -- late sits higher to ~+70 ms and slightly lower
    # from ~+110 ms -- so the full-window mean cancels a timing difference the curves
    # show plainly. cos_early is the window the design predicts, not one chosen from the
    # result: it is fixed by the stratum edges.
    win_e = np.array([(0 <= t < 80) for t in t_ms])
    # n_units is carried so the tier frames can show how many units each region-trial
    # cosine was computed over -- the first thing a reader asks when a brainstem slope
    # comes back flat. It is NOT written to the cortex-only CSVs, which keep their columns.
    keep = ["subject", "experiment", "subject_expt_probe", "region",
            "state", "stimulus", "trial_time", "n_units"]
    out = []
    for ch in pd.read_csv(src / "per_trial_cosine.csv", usecols=keep + cols,
                          chunksize=CHUNK):
        ch = ch[ch.state.isin(["N", "R", "W"])]
        if ch.empty:
            continue
        Y = ch[cols].to_numpy(float)
        ch = ch[keep].copy()
        ch["cos_win"] = np.nanmean(Y[:, win], axis=1)
        ch["cos_early"] = np.nanmean(Y[:, win_e], axis=1)
        ch["tau_ms"] = [time_to_half_peak(t_ms, row) for row in Y]
        out.append(ch)
    d = pd.concat(out, ignore_index=True)
    d["sess"] = d.subject + "_" + d.experiment
    d["tt"] = d.trial_time.round(1)
    return d


def off_onsets():
    o = pd.read_csv(OFFP, usecols=["subject", "experiment", "stimulus", "state",
                                   "trial_time", "has_truncating_off_5_200",
                                   "first_off_onset_ms_5_200"])
    o = o[o.state == "N"]
    g = (o.groupby(["subject", "experiment", "stimulus", "trial_time"], observed=True)
           .agg(has=("has_truncating_off_5_200", "max"),
                off_onset_ms=("first_off_onset_ms_5_200", "median")).reset_index())
    g = g[g.has.astype(bool) & g.off_onset_ms.notna()]
    g["sess"] = g.subject + "_" + g.experiment
    g["tt"] = g.trial_time.round(1)
    return g[["sess", "stimulus", "tt", "off_onset_ms"]]


# -- STRATUM ARM, 2026-12-11 ----------------------------------------------------------
# Fig. 5 D/E and both panels of fig. S23 draw cosine trajectories BY OFF STRATUM
# (noOFF / atOnset / w50_130 / w130_200, against the wake reference), as mean +/- SEM
# ACROSS ANIMALS. M1 tests something else: a CONTINUOUS slope of tau_ms on off_onset_ms,
# trial-level, over the OFF trials only. off_onsets() above filters has == True, so
# noOFF -- the panel's own reference -- cannot enter M1 at all; and the OFF rule differs
# too, because off_onsets() takes has=max / onset=median over every region with no
# globalness gate, while the panel requires coverage >= STRAT_COV over >= STRAT_MINREG
# regions and collapses to region FIRST.
#
# These constants are copied from off_strata_trials() in code/figures/fig5_mechanism.py
# and must not drift from it: if the film's binning changes there, change it here too.
STRAT_WIN    = [(50, 130), (130, 200)]   # same edges as the film's OWIN
STRAT_MINREG = 3                         # >=3 regions in OFF, and >=3 regions recorded
STRAT_COV    = 0.60                      # the globalness gate
STRAT_STRICT = True                      # noOFF also requires nothing ongoing at stimulus
STRAT_HAS, STRAT_ON = "has_truncating_off_5_200", "first_off_onset_ms_5_200"


def off_strata():
    """One row per (sess, stimulus, tt) carrying fig. 5's stratum label.

    Mirrors off_strata_trials() in fig5_mechanism.py, including the region-first collapse:
    onmed takes each region's earliest in-window onset and then the median OVER REGIONS,
    so a region recorded by two probes is one vote, not two.

    Two exclusions are KEPT here rather than applied, because both are invisible
    downstream and both are large:

      * rows failing the globalness gate are labelled "o" and emitted. They are ~42% of
        eligible NREM trials. The figure drops them silently; emitting them lets the
        model layer report the exclusion instead of inheriting it.
      * ns is carried because STRAT_MINREG removes ten of twenty-eight animals outright
        -- Julius, Francis, Madoc, Krapotkin, Jabba, Bert, Goudacris, Theo, Robin and
        Tula have no trial at all with three or more regions, so globalness cannot be
        defined for them. That floor is methodologically necessary and should be
        stated, not discovered.
    """
    o = pd.read_csv(OFFP, usecols=["subject", "experiment", "region", "stimulus", "state",
                                   "trial_time", STRAT_HAS, STRAT_ON, "ongoing_at_stim"])
    o = o[o.state == "N"].copy()
    o["sess"] = o.subject + "_" + o.experiment
    o["tt"]   = o.trial_time.round(1)          # matches per_trial_cosine, NOT round(2)
    o["has"]  = o[STRAT_HAS].astype(bool)
    o["ong"]  = o.ongoing_at_stim.astype(bool)
    K = ["sess", "stimulus", "tt"]
    g = pd.concat([
        o.groupby(K).region.nunique().rename("ns"),
        o[o.has].groupby(K).region.nunique().rename("koff"),
        o[o.ong].groupby(K).region.nunique().rename("npre"),
        o.groupby(K + ["region"])[STRAT_ON].min().groupby(K).median().rename("onmed"),
    ], axis=1).reset_index()
    g[["koff", "npre"]] = g[["koff", "npre"]].fillna(0)
    g = g[g.ns >= STRAT_MINREG].copy()
    g["cvg"], g["pre_cov"] = g.koff / g.ns, g.npre / g.ns

    def _cl(pc, npre, cv, koff, on):
        if pc >= STRAT_COV and npre >= STRAT_MINREG:    return "atOnset"
        if cv == 0 and (not STRAT_STRICT or npre == 0): return "noOFF"
        if cv >= STRAT_COV and koff >= STRAT_MINREG:
            for a, b in STRAT_WIN:
                if a <= on < b: return f"w{a}_{b}"
        return "o"

    g["st"] = [_cl(*v) for v in zip(g.pre_cov, g.npre, g.cvg, g.koff, g.onmed)]
    return g[K + ["st", "ns", "cvg", "pre_cov", "onmed"]]


def main():
    print("reading per-trial cosine (wake template) ...", flush=True)
    cos = per_trial_cosine()
    print(f"  {len(cos):,} region-trials | tau finite: {cos.tau_ms.notna().mean():.1%}")

    off = off_onsets()
    crowd = pd.read_parquet(_cache("crowding_per_trial.parquet"))
    crowd["state"] = crowd.state.astype(str); crowd["tt"] = crowd.trial_time.round(1)

    # "delta neurons active (%)" replaces reach_per_trial as the M2/M4 outcome. The
    # cohort is baked into the filename because it must be applied at PROBE level,
    # before probes are summed into one trial-level count (see the staging script).
    try:
        act = pd.read_parquet(_cache(f"neurons_active_per_trial_{_cohort.COHORT}.parquet"))
    except FileNotFoundError as e:
        raise SystemExit(
            f"{e}\n\nStage it first:\n"
            f"  DISCO_ARTIFACT={cfg.ARTIFACT} DISCO_COHORT={_cohort.COHORT} \\\n"
            "      python code/preprocessing/stage_neurons_active_per_trial.py\n"
            "which needs active_timecourse*.parquet under REVISION_OUT. Those exist only "
            "under artifact_masked today (build_active_timecourse.py has not been run on "
            "the raw tree), so a DISCO_ARTIFACT=raw run of this chain stops here. Do NOT "
            "point it at the masked copy to get past this.")
    act["state"] = act.state.astype(str); act["tt"] = act.trial_time.round(1)

    ID = ["subject", "experiment", "subject_expt_probe", "region", "stimulus", "trial_time"]

    a = (cos[cos.state == "N"].merge(off, on=["sess", "stimulus", "tt"], how="inner"))
    a[ID + ["off_onset_ms", "tau_ms", "cos_win"]].to_csv(OUT / "fig5_cos_off.csv", index=False)
    print(f"fig5_cos_off.csv      {len(a):,} region-trials  "
          f"{a.subject.nunique()} subjects")

    b = (cos[cos.state == "R"].merge(crowd[crowd.state == "R"][["sess", "stimulus", "tt", "frac50"]],
                                     on=["sess", "stimulus", "tt"], how="inner"))
    b[ID + ["frac50", "tau_ms", "cos_win"]].to_csv(OUT / "fig5_cos_crowd.csv", index=False)
    print(f"fig5_cos_crowd.csv    {len(b):,} region-trials  {b.subject.nunique()} subjects")

    # -- STRATUM ARM: the design fig. 5 D/E and fig. S23a/b actually draw --------------
    # NREM rows carry the stratum; the wake rows are the reference line the panels plot
    # and are staged as st == "wake" so the model layer does not have to re-read cosine.
    strat = off_strata()
    s = cos[cos.state == "N"].merge(strat, on=["sess", "stimulus", "tt"], how="inner")
    w = cos[cos.state == "W"].assign(st="wake", ns=np.nan, cvg=np.nan,
                                     pre_cov=np.nan, onmed=np.nan)
    SCOL = ID + ["st", "ns", "cvg", "pre_cov", "onmed", "tau_ms", "cos_win", "cos_early"]
    s = pd.concat([s[SCOL], w[SCOL]], ignore_index=True)
    s.to_csv(OUT / "fig5_cos_strata.csv", index=False)
    _n = s[s.st != "wake"]
    print(f"fig5_cos_strata.csv   {len(s):,} region-trials  "
          f"{s.subject.nunique()} subjects  "
          + ", ".join(f"{k}={v:,}" for k, v in s.st.value_counts().items()))
    print(f"                      non-global o: {100*(_n.st == 'o').mean():.1f}% of "
          f"staged NREM rows | NREM subjects: {_n.subject.nunique()}")

    # ── TIER ARM: the same two joins on the brainstem cosine, pooled with cortex ──────
    # The four cosine panels (B/C in NREM, G/H in REM) claim the OFF/crowding effect is
    # LOCAL TO CORTEX. "cortex significant, brainstem not" does not establish that, so the
    # arms are staged into one long frame and the model fits tau ~ predictor * tier.
    # New files, not new columns on the files above: those stay byte-identical.
    tg_c = pd.read_csv(WT / "time_grid.csv"); tg_b = pd.read_csv(WT_BS / "time_grid.csv")
    if not tg_c.equals(tg_b):
        raise SystemExit(
            f"time grids differ between {WT.name} and {WT_BS.name}; tau_ms would not be "
            "commensurable across tiers and the interaction would be meaningless.")
    print("reading per-trial cosine (wake template, BRAINSTEM) ...", flush=True)
    cos_bs = per_trial_cosine(WT_BS)
    print(f"  {len(cos_bs):,} region-trials | tau finite: {cos_bs.tau_ms.notna().mean():.1%}"
          f" | {cos_bs.region.nunique()} regions, {cos_bs.subject.nunique()} subjects")

    TID = ID + ["tier", "n_units"]
    crowd_r = crowd[crowd.state == "R"][["sess", "stimulus", "tt", "frac50"]]

    ab = cos_bs[cos_bs.state == "N"].merge(off, on=["sess", "stimulus", "tt"], how="inner")
    bb = cos_bs[cos_bs.state == "R"].merge(crowd_r, on=["sess", "stimulus", "tt"], how="inner")

    for name, pred, ca, ba in (("fig5_cos_off_tier.csv",   "off_onset_ms", a, ab),
                               ("fig5_cos_crowd_tier.csv", "frac50",       b, bb)):
        t = pd.concat([ca.assign(tier="cortex"), ba.assign(tier="brainstem")],
                      ignore_index=True)
        t[TID + [pred, "tau_ms", "cos_win"]].to_csv(OUT / name, index=False)
        fin = t[np.isfinite(t.tau_ms)]
        print(f"{name:<24}{len(t):,} region-trials  "
              + "  ".join(
                  f"{k}: {v:,} rows / {fin[fin.tier == k].subject.nunique()} subj / "
                  f"{fin[fin.tier == k].region.nunique()} regions"
                  for k, v in t.tier.value_counts().items()))

    # M2 / M4. Joins mirror dose_measure / dose_measure_rem exactly: NREM on
    # (sess, stimulus, tt) against OFF onset, REM on the same key against crowding
    # frac50, one row per trial after drop_duplicates.
    an = (act[act.state == "N"].merge(off, on=["sess", "stimulus", "tt"], how="inner")
          .drop_duplicates(["sess", "stimulus", "tt"])
          .assign(predictor=lambda x: x.off_onset_ms, pred_name="off_onset_ms"))
    ar = (act[act.state == "R"].merge(crowd[crowd.state == "R"][["sess","stimulus","tt","frac50"]],
                                      on=["sess", "stimulus", "tt"], how="inner")
          .drop_duplicates(["sess", "stimulus", "tt"])
          .assign(predictor=lambda x: x.frac50, pred_name="frac50"))
    R = pd.concat([an, ar], ignore_index=True)
    R["experiment"] = R.sess.str.split("_", n=1).str[1]
    # NAMED d_active_pct, never "reach": the outcome is a % of UNITS, not a count of
    # regions, and a column still called reach_bs would read as the old 0-7 region count.
    R[["subject", "experiment", "sess", "state", "stimulus", "trial_time",
       "pred_name", "predictor", "n_units", "cum_ch", "cum"]] \
        .rename(columns={"cum_ch": "d_active_pct", "cum": "active_pct_raw"}) \
        .to_csv(OUT / "fig5_neurons_active.csv", index=False)
    # -- recruitment BY STRATUM: the no-OFF arm Fig. 5B shows and M2 cannot hold ------
    # fig5_neurons_active.csv is joined through off_onsets(), which filters has == TRUE,
    # so the trials Fig. 5B draws as "no OFF" are absent from M2 and the sentence they
    # support has no model behind it. Same join as the cosine strata, same labels, so
    # both arms of the figure are testable on one design.
    acts = (act[act.state == "N"].merge(strat, on=["sess", "stimulus", "tt"], how="inner")
              .drop_duplicates(["sess", "stimulus", "tt"]))
    actw = (act[act.state == "W"].drop_duplicates(["sess", "stimulus", "tt"])
              .assign(st="wake", ns=np.nan, cvg=np.nan, pre_cov=np.nan, onmed=np.nan))
    AS = pd.concat([acts, actw], ignore_index=True)
    AS["experiment"] = AS.sess.str.split("_", n=1).str[1]
    AS[["subject", "experiment", "sess", "state", "stimulus", "trial_time",
        "st", "ns", "cvg", "pre_cov", "onmed", "n_units", "cum_ch", "cum"]] \
      .rename(columns={"cum_ch": "d_active_pct", "cum": "active_pct_raw"}) \
      .to_csv(OUT / "fig5_active_strata.csv", index=False)
    _an = AS[AS.st != "wake"]
    print(f"fig5_active_strata.csv  {len(AS):,} trials  "
          f"{AS.subject.nunique()} subjects  "
          + ", ".join(f"{k}={v:,}" for k, v in AS.st.value_counts().items()))
    print(f"                       non-global o: {100*(_an.st == 'o').mean():.1f}% of "
          f"staged NREM trials | NREM subjects: {_an.subject.nunique()}")

    print(f"fig5_neurons_active.csv {len(R):,} trials  "
          + ", ".join(f"{k}={v:,}" for k, v in R.state.value_counts().items())
          + f"  | {R.subject.nunique()} subjects")

    d = pd.read_parquet(_cache("prestim_delta_windows.parquet"))
    d["swa_log"] = np.log10(d.abs_w4) - np.log10(d.groupby("subject").abs_w4.transform("median"))
    An = d.rename(columns={"arousal": "aroused"})[["subject", "sess", "trial_time",
                                                   "aroused", "swa_log"]].copy()
    An["state"] = "N"; An["predictor"] = An.swa_log; An["pred_name"] = "swa_log"

    # NO PRODUCER anywhere in the tree (built 2026-08-24, 15 animals); _cache() falls
    # back to the raw copy and records that, so M6 cannot be claimed as a masked fit.
    pop = pd.read_parquet(_cache("arousal_from_r_trials.parquet"))
    for c in ("sep", "region", "state"):
        pop[c] = pop[c].astype(str)
    pop["subject"] = pop.sep.str.split("_discoflow").str[0]
    CTX = ["VISp", "VISl", "VISam", "VISa", "VISpm", "SSp", "MOp", "MOs", "ACA", "RSP"]
    ev = (pop[pop.region.isin(CTX) & pop.state.isin(["R", "Arousal from R"])]
          .groupby(["subject", "sep", "trial_time", "state"], observed=True)
          .pre_pop.mean().reset_index())
    ev = (ev.groupby(["subject", "trial_time", "state"], observed=True)
            .pre_pop.mean().reset_index())
    ev["aroused"] = (ev.state == "Arousal from R").astype(int)
    ev["sess"] = ev.subject
    Ar = ev.rename(columns={"pre_pop": "predictor"})[["subject", "sess", "trial_time",
                                                      "aroused", "predictor"]].copy()
    Ar["state"] = "R"; Ar["pred_name"] = "pre_rate_hz"; Ar["swa_log"] = np.nan
    A2 = pd.concat([An, Ar], ignore_index=True)
    A2.to_csv(OUT / "fig5_arousal.csv", index=False)
    print(f"fig5_arousal.csv      {len(A2):,} trials  "
          + ", ".join(f"{k}={v:,}" for k, v in A2.state.value_counts().items()))
    import json
    (OUT / "PROVENANCE.json").write_text(json.dumps({
        "artifact": cfg.ARTIFACT, "cohort": _cohort.COHORT,
        "psth_dir": str(PSTH_DIR), "processed": str(cfg.PROCESSED), "r_stats": str(R_STATS),
        "cache_sources": PROV,
        "cosine_cortex": str(WT), "cosine_brainstem": str(WT_BS),
        "tier_arm": "fig5_cos_{off,crowd}_tier.csv = cortex rows (identical to the "
                    "cortex-only CSVs) + brainstem rows, same joins, same tau_ms",
        "m2_m4_outcome": "d_active_pct (delta neurons active, %) -- NOT cortical reach",
        "reach_per_trial": "DEAD INPUT, not read by this chain any more",
        "strata_active": "fig5_active_strata.csv = the same strata on the recruitment "
                          "measure, so the no-OFF arm of Fig. 5B has a model",
        "strata": "fig5_cos_strata.csv = fig 5 D/E + fig S23 binning "
                  "(noOFF/atOnset/w50_130/w130_200 + wake); non-global rows "
                  "and ns are KEPT so the model layer can report both exclusions",
    }, indent=2))
    print("\ncache provenance: " + ", ".join(f"{k}={v}" for k, v in sorted(PROV.items())))
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
