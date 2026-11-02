# %% ═══ CONTROL — R3.7 (i) and (iii): shuffle / phase-randomised / baseline ═══
"""
Revision control for R3.7. STANDALONE: it does not import, modify or re-run any
production cosine script. It re-implements the wake-template cosine from the same two
inputs and validates itself by reproducing the published numbers before any control is
believed (see --validate-only).

R3.7 asks two things that cannot be answered from the saved cosine curves, because by
the time those are written the baseline has been subtracted and the unit correspondence
between template and trial has been consumed:

  (iii) "The peak cosine similarity to the wake template in REM (~0.26) is described as
        'low', but no shuffled or phase-randomised control is provided to establish what
        value chance alone would yield."
        -> variants `shuffle_units` and `phase_random`.

  (i)   "The 200 ms pre-stimulus baseline window ... may be contaminated by phasic REM
        events, potentially ... deflating cosine similarity to the wake template in REM."
        -> variants `base_100`, `base_50`, `base_none`, and `drop_phasic`.

Variants, all computed in ONE pass over each probe (the parquet read dominates):

  observed      reproduce the published pipeline exactly.  VALIDATION GATE.
  shuffle_units permute unit identity between template and trial vectors. Destroys the
                population correspondence, preserves both magnitude distributions,
                n_units and n_trials. This is the chance level for the 0.26.
  phase_random  randomise the Fourier phase of each unit's trial time course, preserving
                its power spectrum (hence its autocorrelation and event rate) and
                destroying its timing relative to the stimulus.
                CAVEAT, measured on Julius imec1: this variant exceeds `observed` in EVERY
                state including wake (0.396 vs 0.303). Phase-randomising a non-negative,
                pre-smoothed rate series adds high-frequency variance, and the statistic
                is a MAX over ~100 bins, so a rougher curve peaks higher. It is reported
                as a diagnostic, NOT as the chance level. `shuffle_units` is the null to
                quote: it leaves every unit's time course untouched and permutes only
                identity.
  base_100 /    baseline subtraction over (-100,0) / (-50,0) / none instead of (-200,0).
  base_50 /     If REM's low cosine is an artefact of a contaminated 200 ms baseline it
  base_none     must move here.
  drop_phasic   observed, but excluding REM trials scored phasic.

WHY A MATCHED NULL MATTERS: the statistic is the PEAK of the trial-averaged curve over
~100 bins. REM curves average a median of 10 trials against 93 for wake, so REM curves
are far noisier and their max is inflated more by chance. A null not matched on n_trials
reports a chance level too low for REM and too high for wake. Every variant here keeps
the same trials, so the matching is exact by construction.

Inputs   <psths>/*_perCL_trials.parquet          (per-trial, fr_hz)
         <cortex cache>/group_<REGION>.parquet   (trial-averaged, fr_bs)
         <revision>/outputs/rem_phasic_tonic_trials.parquet   (optional, drop_phasic)
Outputs  <out>/shards/<probe>.parquet, assembled to <out>/peaks.csv

Run   DISCO_COSCTRL_SHARD=i/N python code/controls/cosine_shuffle_baseline.py
      DISCO_COSCTRL_ASSEMBLE=1 python code/controls/cosine_shuffle_baseline.py
      python code/controls/cosine_shuffle_baseline.py --validate-only --limit 3
"""
from __future__ import annotations

import argparse
import gc
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code"))
import config as _cfg

# Was hardcoded to the RAW psths tree, which silently pinned this control to raw data
# even under DISCO_ARTIFACT=masked (found 2026-10-28). Resolve through config so the
# artifact switch reaches the inputs AND the output dir.
PSTH_DIR     = Path(os.environ.get("DISCO_PSTH_DIR", _cfg.PSTH_DIR))
CORTEX_CACHE = Path(os.environ.get("DISCO_CORTEX_CACHE",
                                   _cfg.PSTH_CACHE / "cortex"))
KR_GLOB      = str(PSTH_DIR / "*_perCL_trials.parquet")
OUT_DIR      = Path(os.environ.get("DISCO_COSCTRL_OUT", PSTH_DIR / "cosine_r3_7_controls"))
SHARD_DIR    = OUT_DIR / "shards"
PEAKS_CSV    = OUT_DIR / "peaks.csv"
PT_PATH      = Path(os.environ.get("DISCO_PHASIC_TONIC",
                    REPO_ROOT.parent / "revision" / "outputs" / "rem_phasic_tonic_trials.parquet"))

# ── Config: identical to build_cosine_wake_template.py. Kept as literals, not imported,
#    so this control cannot be silently changed by an edit to the producer.
BASE_WIN   = (-0.200, 0.0)
EARLY_WIN  = (0.0, 0.100)
RESP_WIN   = (0.0, 0.500)
MIN_UNITS  = 5
MIN_TRIALS = 3
MAX_NAN_FRAC = 0.20
CORTEX_BASES = ["VISp", "VISpm", "VISa", "VISam", "VISl", "SSp", "SSs",
                "MOp", "MOs", "AUD", "ACA", "RSP"]
EXCLUDE_REGIONS = {"VISl"}
EXCLUDE_STIMS   = {"movie", "usv"}
STATES = ["W", "N", "R"]
YVAR_AVG, YVAR_KR = "fr_bs", "fr_hz"
KR_USECOLS = ["trial_time", "cluster_ids", "bin_time", "state",
              "stimulus", "fr_hz", "region_base"]

# match_trials added 2026-10-28. R3.7 (iii) is answered by `shuffle_units`, but that
# answer exposed a second question: the chance level falls as more trials are averaged
# into the curve, and REM curves average ~10 trials against ~87 in wake, so the three
# states are not being compared against the same null. Selecting cells by trial count
# cannot fix it -- wake's MINIMUM is 13 trials while REM's MEDIAN is 10, so only 5 of
# 551 wake cells fall in REM's range. The fix has to be subsampling: draw MATCH_N trials
# from every cell and recompute, so each state's statistic rests on the same n by
# construction. Cells already at or below MATCH_N are used whole.
#
# MATCH_REPS independent draws are averaged, because a single draw of 10 from 87 is
# itself noisy and would add variance of its own to the comparison.
MATCH_N = int(os.environ.get("DISCO_COSCTRL_MATCH_N", "10"))
MATCH_REPS = int(os.environ.get("DISCO_COSCTRL_MATCH_REPS", "5"))

VARIANTS = ["observed", "shuffle_units", "phase_random",
            "base_100", "base_50", "base_none", "drop_phasic",
            "match_trials", "match_shuffle"]
BASE_FOR = {"observed": BASE_WIN, "shuffle_units": BASE_WIN, "phase_random": BASE_WIN,
            "base_100": (-0.100, 0.0), "base_50": (-0.050, 0.0), "base_none": None,
            "drop_phasic": BASE_WIN,
            # its own chance level, so the MARGIN can be read at matched n too
            "match_trials": BASE_WIN, "match_shuffle": BASE_WIN}

_SH = os.environ.get("DISCO_COSCTRL_SHARD")
SHARD_I, SHARD_N = (int(x) for x in _SH.split("/")) if _SH else (0, 1)


def safe_cosine(template, vectors):
    tn = np.linalg.norm(template)
    vn = np.linalg.norm(vectors, axis=0)
    return np.clip((template @ vectors) / (tn * vn + 1e-12), -1.0, 1.0)


def _sep_of(fname):
    return fname.replace("_perCL_trials.parquet", "")


def load_cortex_cache_for_sep(sep):
    parts = []
    for region in CORTEX_BASES:
        if region in EXCLUDE_REGIONS:
            continue
        pq = CORTEX_CACHE / f"group_{region}.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        df = df[df["subject_expt_probe"] == sep]
        if not df.empty:
            parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else None


def build_wake_template(avg_df, region, stimulus):
    """Template = population vector at peak population norm in 0-100 ms, WAKE trials."""
    g = avg_df[(avg_df["_region_group"] == region) &
               (avg_df["state"] == "W") &
               (avg_df["stimulus"] == stimulus)]
    if g.empty:
        return None
    times = np.sort(g["bin_time"].unique()).astype(float)
    if len(times) < 8:
        return None
    early = (times >= EARLY_WIN[0]) & (times <= EARLY_WIN[1])
    resp  = (times >= RESP_WIN[0])  & (times <= RESP_WIN[1])
    if early.sum() == 0 or resp.sum() == 0:
        return None
    units = sorted(g["cluster_ids"].unique())
    if len(units) < MIN_UNITS:
        return None
    u2i = {u: i for i, u in enumerate(units)}
    t2i = {float(t): i for i, t in enumerate(times)}
    U = np.full((len(units), len(times)), np.nan)
    for r in g.itertuples(index=False):
        ui, ti = u2i.get(r.cluster_ids), t2i.get(float(r.bin_time))
        if ui is not None and ti is not None:
            U[ui, ti] = float(getattr(r, YVAR_AVG))
    good = ~np.any(np.isnan(U[:, resp]), axis=1)
    if good.sum() < MIN_UNITS:
        return None
    units = [units[i] for i in range(len(units)) if good[i]]
    U = U[good]
    ei = np.where(early)[0]
    i_peak = ei[int(np.argmax(np.linalg.norm(U[:, ei], axis=0)))]
    tmpl = U[:, i_peak].copy()
    if np.linalg.norm(tmpl) < 1e-10:
        return None
    return dict(template=tmpl, t_peak=float(times[i_peak]), units=units)


def phase_randomise(x, rng):
    """Randomise Fourier phase along the last axis, preserving the power spectrum."""
    F = np.fft.rfft(x, axis=-1)
    ph = rng.uniform(0, 2 * np.pi, F.shape)
    ph[..., 0] = 0.0                                   # keep DC real
    if x.shape[-1] % 2 == 0:
        ph[..., -1] = 0.0                              # keep Nyquist real
    return np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=x.shape[-1], axis=-1)


def peaks_for_group(trial_df, bin_times, tmpl_info, rng, phasic_times):
    """All variants for one (region, stimulus, state). Returns {variant: (peak, n_tr)}."""
    tmpl_units = tmpl_info["units"]
    trials = np.sort(trial_df["trial_time"].unique())
    if len(trials) < MIN_TRIALS:
        return {}
    t = np.sort(bin_times)
    shared = [u for u in tmpl_units if u in set(trial_df["cluster_ids"].unique())]
    if len(shared) < MIN_UNITS:
        return {}
    u2i = {u: i for i, u in enumerate(shared)}
    ti2i = {tr: i for i, tr in enumerate(trials)}
    t2i = {round(float(v), 6): i for i, v in enumerate(t)}
    tmpl_full = tmpl_info["template"][[tmpl_units.index(u) for u in shared]]

    X = np.full((len(shared), len(trials), len(t)), np.nan, dtype=np.float32)
    for r in trial_df.itertuples(index=False):
        ui, tri = u2i.get(r.cluster_ids), ti2i.get(r.trial_time)
        bi = t2i.get(round(float(r.bin_time), 6))
        if ui is not None and tri is not None and bi is not None:
            X[ui, tri, bi] = float(getattr(r, YVAR_KR))
    keep = np.isnan(X).mean(axis=(1, 2)) < MAX_NAN_FRAC
    if keep.sum() < MIN_UNITS:
        return {}
    X = np.nan_to_num(X[keep], nan=0.0)
    tmpl_full = tmpl_full[keep]
    if np.linalg.norm(tmpl_full) < 1e-10:
        return {}
    resp_idx = np.where((t >= RESP_WIN[0]) & (t <= RESP_WIN[1]))[0]
    if len(resp_idx) < 5:
        return {}

    out = {}
    for var in VARIANTS:
        Xv, tv = X, tmpl_full
        keep_tr = np.ones(len(trials), bool)
        if var == "drop_phasic":
            if phasic_times is None:
                continue
            keep_tr = ~np.isin(trials, phasic_times)
            if keep_tr.sum() < MIN_TRIALS:
                continue
        if var in ("shuffle_units", "match_shuffle"):
            tv = tmpl_full[rng.permutation(len(tmpl_full))]
        elif var == "phase_random":
            Xv = phase_randomise(X, rng)

        bw = BASE_FOR[var]
        if bw is not None:
            bidx = (t >= bw[0]) & (t < bw[1])
            if bidx.sum() == 0:
                continue
            Xv = Xv - Xv[:, :, bidx].mean(axis=2, keepdims=True)

        if var in ("match_trials", "match_shuffle"):
            # subsample to MATCH_N trials, MATCH_REPS times, and average the peaks
            idx_all = np.where(keep_tr)[0]
            if len(idx_all) < MIN_TRIALS:
                continue
            peaks = []
            for _rep in range(MATCH_REPS):
                sel = (idx_all if len(idx_all) <= MATCH_N
                       else rng.choice(idx_all, MATCH_N, replace=False))
                cv = np.stack([safe_cosine(tv, Xv[:, k, resp_idx]) for k in sel])
                peaks.append(float(np.nanmax(np.nanmean(cv, axis=0))))
            out[var] = (float(np.mean(peaks)),
                        int(min(len(idx_all), MATCH_N)), int(len(tv)))
            continue

        curves = np.stack([safe_cosine(tv, Xv[:, k, resp_idx])
                           for k in np.where(keep_tr)[0]])
        out[var] = (float(np.nanmax(np.nanmean(curves, axis=0))),
                    int(keep_tr.sum()), int(len(tv)))
    return out


def process_probe(fpath, rng, pt_lookup):
    fname = Path(fpath).name
    sep = _sep_of(fname)
    avg_df = load_cortex_cache_for_sep(sep)
    if avg_df is None or avg_df.empty:
        return []
    df = pd.read_parquet(fpath, columns=KR_USECOLS)
    # cohort + FAST_ISI relabel are keyed on the session; the KR files carry no such
    # column (one file IS one probe), so supply it before filtering.
    df["subject_expt_probe"] = sep
    df = _cfg.relabel_stimuli(_cfg.select_cohort(df))
    df = df[(df["state"].isin(STATES)) & (~df["stimulus"].isin(EXCLUDE_STIMS))]
    df = df[df["region_base"].isin(set(CORTEX_BASES) - EXCLUDE_REGIONS)]
    if df.empty:
        return []
    bin_times = np.sort(df["bin_time"].unique())
    phasic_times = pt_lookup.get(sep)

    rows = []
    regions = sorted(set(df["region_base"]) & set(avg_df["_region_group"]))
    stimuli = sorted(set(df["stimulus"]) & set(avg_df["stimulus"]))
    for region in regions:
        for stim in stimuli:
            tmpl = build_wake_template(avg_df, region, stim)
            if tmpl is None:
                continue
            for state in STATES:
                sub = df[(df["region_base"] == region) & (df["stimulus"] == stim)
                         & (df["state"] == state)]
                if sub.empty:
                    continue
                res = peaks_for_group(sub, bin_times, tmpl, rng,
                                      phasic_times if state == "R" else None)
                for var, (pk, ntr, nu) in res.items():
                    rows.append(dict(subject_expt_probe=sep, region=region,
                                     stimulus=stim, state=state, variant=var,
                                     peak=pk, n_trials=ntr, n_units=nu))
    del avg_df, df
    gc.collect()
    return rows


def load_phasic_lookup():
    if not PT_PATH.exists():
        return {}
    pt = pd.read_parquet(PT_PATH)
    pt = pt[(pt.quality != "EXCLUDE") & (pt.rem_class == "phasic")]
    pt["sep"] = pt["probe"].str.replace("_perCL_trials.parquet", "", regex=False)
    return {s: g.trial_time.to_numpy() for s, g in pt.groupby("sep")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate-only", action="store_true",
                    help="run a few probes and compare `observed` to the published peaks")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if os.environ.get("DISCO_COSCTRL_ASSEMBLE"):
        files = sorted(SHARD_DIR.glob("*.parquet"))
        if not files:
            raise SystemExit("no shards")
        d = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        d.to_csv(PEAKS_CSV, index=False)
        print(f"  {len(files)} shards -> {len(d):,} rows -> {PEAKS_CSV}")
        print(d.groupby(["variant", "state"]).peak.mean().unstack().round(3).to_string())
        return

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    done = {f.stem for f in SHARD_DIR.glob("*.parquet")}
    files = sorted(glob.glob(KR_GLOB))[SHARD_I::SHARD_N]
    todo = [f for f in files if _sep_of(Path(f).name) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"  {_cfg.describe().splitlines()[0]}")
    print(f"  cortex cache: {CORTEX_CACHE}")
    print(f"  kr/out tree : {PSTH_DIR}")
    print(f"  worker {SHARD_I}/{SHARD_N}: {len(todo)} probes to do")

    pt_lookup = load_phasic_lookup()
    print(f"  phasic labels for {len(pt_lookup)} probes")
    rng = np.random.default_rng(1000 + SHARD_I)

    allrows = []
    for i, f in enumerate(todo):
        sep = _sep_of(Path(f).name)
        print(f"\n[{i+1}/{len(todo)}] {sep}", flush=True)
        try:
            rows = process_probe(f, rng, pt_lookup)
        except Exception as e:
            print(f"  ERROR {type(e).__name__}: {e}")
            continue
        if not rows:
            print("  no curves")
            continue
        print(f"  {len(rows)} rows ({len(set(r['variant'] for r in rows))} variants)")
        allrows += rows
        if not args.validate_only:
            pd.DataFrame(rows).to_parquet(SHARD_DIR / f"{sep}.parquet",
                                          compression="zstd", index=False)

    if args.validate_only and allrows:
        d = pd.DataFrame(allrows)
        print("\n── VALIDATION: `observed` vs published wake-template peaks ──")
        K = ["subject_expt_probe", "region", "stimulus", "state"]
        got = d[d.variant == "observed"][K + ["peak"]].rename(columns={"peak": "this_script"})
        pub = pd.read_csv(_cfg.R_STATS / "cosine" / "cosine_curves_long.csv")
        pub = pub[(pub.analysis_type == "wake_template") &
                  (pub.time_ms >= 0) & (pub.time_ms <= 400)]
        pubp = pub.groupby(K).cos_mean.max().rename("published").reset_index()
        # PAIRED on the exact group key -- an unpaired state mean compares different
        # sets of (region, stimulus) groups and will differ for that reason alone.
        cmp = got.merge(pubp, on=K, how="inner")
        cmp["diff"] = cmp.this_script - cmp.published
        print(f"  {len(cmp)} groups matched on {K}")
        print(cmp.groupby("state")[["this_script", "published", "diff"]]
                 .agg(["mean", "max"]).round(4).to_string())
        worst = cmp.reindex(cmp["diff"].abs().sort_values(ascending=False).index).head(5)
        print("\n  largest per-group discrepancies:")
        print(worst[K + ["this_script", "published", "diff"]].round(4).to_string(index=False))
        print("\n── all variants (these probes only) ──")
        print(d.groupby(["variant", "state"]).peak.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
