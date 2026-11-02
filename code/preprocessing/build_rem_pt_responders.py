#!/usr/bin/env python
"""
Responder status computed INSIDE each REM sub-state, with the published criterion.

WHY THIS EXISTS
    fig3_psth.py keys responders on (probe, cluster, STATE, stimulus) -- see
    load_responder_keys(): the solid trace in the REM column is "responders in REM" and
    the grey trace is "neither excitatory nor inhibitory in REM".  df_responders.parquet
    only carries W / N / R, so a phasic-vs-tonic plate drawn that way needs responder
    status computed inside each sub-state.  Borrowing wake responders answers a different
    question (what happens to the wake-responsive population) and is NOT the fig3
    convention.

STIMULI ARE POOLED, and that is forced by the data, not a preference.
    Per (probe, stimulus, sub-state) the matched trial count is median 4, max 8 -- only
    1 of 24 cells reaches 8.  detect_responders.py nominally accepts 2 trials
    (REM_MIN_TRIALS=2), so a per-stimulus run would produce numbers, but with BH-FDR
    across 50 bins at 4 trials they would be selection on noise.  Pooling stimuli gives
    a median of 14 matched trials.  The cost is that the response window mixes
    modalities, so the PSTH shape is a blend; the responder FRACTION is the quantity this
    file is for.

TRIAL COUNTS ARE MATCHED ACROSS ALL THREE CONDITIONS.
    n = min(n_phasic, n_tonic) per probe, and WAKE is subsampled to the same n.  A
    responder-fraction difference therefore cannot be a trial-count difference -- which
    is the confound that ate about half of the original wake->REM responder drop.
    Selection is repeated over N_RESAMPLE draws and a cell is called a responder when it
    is called in at least CALL_FRAC of them, because a single draw at n=14 is unstable.

CRITERION -- a faithful port of detect_responders.py (NOT re-derived):
    signal      fr_hz (causal Gaussian, sigma=25 ms) -- the published choice
    baseline    [-1.000, 0.000), pooled over trials x bins into one vector
    response    [0.000, 0.250], one-sided Mann-Whitney U per bin vs that vector
    correction  Benjamini-Hochberg at q=0.05 across the response bins
    run filter  bridge gaps <= 4 ms, then keep runs >= 12 ms
    responder   is_excitatory | is_inhibitory
    The per-bin loop is vectorised over bins; equivalence with the scalar loop is
    asserted at startup on real data.

OUT  revision/outputs/rem_pt_responders.parquet
     one row per (probe, cluster_ids, condition in {W,T,P})
"""
import os, sys, glob, time, argparse
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

# HARVESTED INTO THE REPO 2026-10-31 from revision/build_rem_pt_responders.py.
# Only the paths changed; the criterion and every constant below are untouched.
#
#   PSTH follows DISCO_ARTIFACT (config.PSTH_SIBLINGS). The original defaulted to the
#     raw tree, which is why rem_pt_responders.parquet has only ever existed raw.
#   OUT follows it too (config.REVISION_OUT), so a masked run writes beside the raw
#     product instead of over it.
#   The phasic/tonic labels this reads are behavioural scoring and are NOT forked;
#     see code/preprocessing/build_rem_pt_classes.py for why.
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import config as _cfg

REV  = str(_cfg.REVISION_OUT)
# PSTH_DIR, not PSTH_SIBLINGS: the latter is pinned to the raw tree by design, so it
# would silently yield a RAW build under DISCO_ARTIFACT=masked.
PSTH = os.environ.get("DISCOFLOW_PSTH_OUT", str(_cfg.PSTH_DIR))
OUT  = os.path.join(REV, "rem_pt_responders.parquet")
os.makedirs(REV, exist_ok=True)

# ── criterion constants, copied from detect_responders.py ──────────────────
BASE_WIN   = (-1.000, 0.000)
RESP_WIN   = ( 0.000, 0.250)
Q_BH       = 0.05
MIN_RUN_MS = 12.0
BRIDGE_MS  = 4.0
SIGNAL     = "fr_hz"

# ── this file's own knobs ──────────────────────────────────────────────────
MIN_PT      = 4      # trials needed in BOTH sub-states for a probe to enter.
                     # deliberately permissive: a trial gate throws away whole animals,
                     # and what actually matters downstream is how many NEURONS an animal
                     # contributes, which is gated per-analysis instead. Sweeping this
                     # from 4 to 12 moves the headline AUROC effect only from -0.022 to
                     # -0.036 and never changes its sign.
N_RESAMPLE  = 8      # matched-count draws per cell per condition
CALL_FRAC   = 0.5    # called a responder in >= this fraction of draws
WAKE_POOL   = 4      # read this multiple of n_match wake trials, then resample within


def bh_fdr_mask(pvals, q=Q_BH):
    """Benjamini-Hochberg. identical logic to detect_responders.bh_fdr_mask."""
    p = np.asarray(pvals, float)
    ok = np.isfinite(p)
    out = np.zeros(p.shape, bool)
    if not ok.any(): return out
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx], kind="stable")]
    m = len(order)
    thresh = (np.arange(1, m + 1, dtype=float) / m) * q
    passed = p[order] <= thresh
    if not passed.any(): return out
    kmax = np.max(np.where(passed)[0])
    out[order[:kmax + 1]] = True
    return out


def longest_runs_mask(sig_mask, min_len_bins, bridge_bins):
    """bridge small gaps, then keep runs >= min_len_bins. port of the original."""
    a = np.asarray(sig_mask).astype(np.uint8).copy()
    n = len(a)
    if bridge_bins > 0:
        i = 0
        while i < n:
            while i < n and a[i] == 1: i += 1
            j = i
            while j < n and a[j] == 0: j += 1
            if 0 < (j - i) <= bridge_bins: a[i:j] = 1
            i = j
    out = np.zeros(n, bool)
    i = 0
    while i < n:
        if a[i] == 0:
            i += 1; continue
        j = i
        while j < n and a[j] == 1: j += 1
        if (j - i) >= min_len_bins: out[i:j] = True
        i = j
    return out


def _p_bins(M_test, baseline_vec, alternative):
    """one-sided MWU of every response bin against the pooled baseline vector.
    vectorised over bins; asserted equal to the scalar loop in _selftest()."""
    y = np.broadcast_to(baseline_vec[:, None], (len(baseline_vec), M_test.shape[1]))
    return mannwhitneyu(M_test, y, alternative=alternative, axis=0,
                        method="asymptotic").pvalue


def classify(M, tcols, bcols, min_len_bins, bridge_bins):
    """M: trials x bins (complete trials only). returns (is_exc, is_inh)."""
    baseline_vec = M[:, bcols].ravel(order="C")
    res = []
    for alt in ("greater", "less"):
        p = _p_bins(M[:, tcols], baseline_vec, alt)
        res.append(bool(longest_runs_mask(bh_fdr_mask(p), min_len_bins,
                                          bridge_bins).any()))
    return res[0], res[1]


def _selftest(M, tcols, bcols):
    """the vectorised p-values must equal the original per-bin loop."""
    bv = M[:, bcols].ravel(order="C")
    for alt in ("greater", "less"):
        fast = _p_bins(M[:, tcols], bv, alt)
        slow = np.array([mannwhitneyu(M[:, c], bv, alternative=alt,
                                      method="asymptotic").pvalue for c in tcols])
        if not np.allclose(fast, slow, rtol=1e-9, atol=1e-12):
            raise SystemExit(f"vectorised MWU disagrees with the scalar loop ({alt})")
    print("  self-test OK: vectorised MWU == the original per-bin loop")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", type=int, default=0, help="limit to the first N probes")
    ap.add_argument("--only", default="", help="substring filter on probe name")
    args = ap.parse_args()

    # SHARED, not REV: the phasic/tonic labels are behavioural scoring with no firing
    # rates in them, so they do not fork under DISCO_ARTIFACT and have no masked twin.
    lab = pd.read_parquet(str(_cfg.SHARED_REVISION_OUT / "rem_phasic_tonic_trials.parquet"))
    lab["probe"] = lab.probe.str.replace("_perCL_trials.parquet", "", regex=False)
    lab = lab[(lab.quality != "EXCLUDE") & lab.rem_class.isin(["phasic", "tonic"])]
    cnt = (lab.groupby(["probe", "rem_class"]).trial_idx.nunique()
              .unstack().fillna(0).astype(int))
    cnt["n_match"] = cnt[["phasic", "tonic"]].min(axis=1)
    GP = cnt[cnt.n_match >= MIN_PT]
    TRI = {(p, c): np.array(sorted(g.trial_idx.unique()))
           for (p, c), g in lab.groupby(["probe", "rem_class"])}

    PW = pd.read_parquet(os.path.join(REV, "per_trial_windows.parquet"),
                         columns=["probe", "state", "trial_idx"],
                         filters=[("probe", "in", list(GP.index))])
    WK = {p: np.array(sorted(g[g.state == "W"].trial_idx.unique()))
          for p, g in PW.groupby("probe")}

    probes = list(GP.index)
    if args.only:   probes = [p for p in probes if args.only in p]
    if args.probes: probes = probes[:args.probes]
    print(f"{len(probes)} probes | n_match {GP.loc[probes,'n_match'].min()}"
          f"-{GP.loc[probes,'n_match'].max()} | criterion from detect_responders.py "
          f"(BH q={Q_BH}, run>={MIN_RUN_MS} ms, bridge<={BRIDGE_MS} ms)")

    rs = np.random.RandomState(0)
    rows, t00, did_selftest = [], time.time(), False
    for pi, pr in enumerate(probes, 1):
        m = int(GP.loc[pr, "n_match"])
        f = os.path.join(PSTH, f"{pr}_perCL_trials.parquet")
        if not os.path.exists(f):
            print(f"  [{pi}/{len(probes)}] {pr}: NO per-trial file, skipped"); continue
        wpool = WK.get(pr, np.array([]))
        if len(wpool) > WAKE_POOL * m:
            wpool = rs.choice(wpool, WAKE_POOL * m, replace=False)
        want = np.concatenate([TRI[(pr, "phasic")], TRI[(pr, "tonic")], wpool])
        t0 = time.time()
        d = pd.read_parquet(f, columns=["trial_time", "cluster_ids", "bin_time",
                                        SIGNAL, "trial_idx", "region_base"],
                            filters=[("trial_idx", "in", [int(v) for v in want]),
                                     ("bin_time", ">=", BASE_WIN[0]),
                                     ("bin_time", "<=", RESP_WIN[1])])
        cond_of = {}
        for c, k in [("phasic", "P"), ("tonic", "T")]:
            for ti in TRI[(pr, c)]: cond_of[int(ti)] = k
        for ti in wpool: cond_of[int(ti)] = "W"
        d["cond"] = d.trial_idx.map(cond_of)
        d = d[d.cond.notna()]
        times = np.sort(d.bin_time.unique())
        diffs = np.diff(times)
        dt = float(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else .005
        min_len_bins = max(1, int(round((MIN_RUN_MS / 1000.0) / dt)))
        bridge_bins  = int(round((BRIDGE_MS / 1000.0) / dt))
        bmask = (times >= BASE_WIN[0]) & (times < BASE_WIN[1])
        tmask = (times >= RESP_WIN[0]) & (times <= RESP_WIN[1])
        bcols, tcols = np.where(bmask)[0], np.where(tmask)[0]
        tpos = {t: i for i, t in enumerate(times)}
        print(f"  [{pi}/{len(probes)}] {pr}  n_match={m}  {len(d):,} rows "
              f"({time.time()-t0:.0f}s)  dt={dt*1000:.1f}ms  "
              f"{len(bcols)} base / {len(tcols)} resp bins", flush=True)

        for cid, gc in d.groupby("cluster_ids", sort=False):
            reg = str(gc.region_base.iloc[0])
            for cond in ("W", "T", "P"):
                gg = gc[gc.cond == cond]
                trials = gg.trial_time.unique()
                if len(trials) < m: continue
                trow = {tr: i for i, tr in enumerate(trials)}
                M = np.full((len(trials), len(times)), np.nan)
                M[gg.trial_time.map(trow).to_numpy(),
                  gg.bin_time.map(tpos).to_numpy()] = gg[SIGNAL].to_numpy(float)
                M = M[~np.isnan(M).any(axis=1)]
                if M.shape[0] < m: continue
                if not did_selftest:
                    _selftest(M, tcols, bcols); did_selftest = True
                exc = inh = 0
                for b in range(N_RESAMPLE):
                    sub = M[np.random.RandomState(b).choice(M.shape[0], m, False)]
                    e, i_ = classify(sub, tcols, bcols, min_len_bins, bridge_bins)
                    exc += e; inh += i_
                ef, if_ = exc / N_RESAMPLE, inh / N_RESAMPLE
                rows.append(dict(probe=pr, cluster_ids=int(cid), region_base=reg,
                                 condition=cond, n_avail=int(M.shape[0]), n_used=m,
                                 exc_frac=ef, inh_frac=if_,
                                 is_excitatory=ef >= CALL_FRAC,
                                 is_inhibitory=if_ >= CALL_FRAC,
                                 is_responder=(ef >= CALL_FRAC) or (if_ >= CALL_FRAC)))
        del d

    R = pd.DataFrame(rows)
    if not len(R): raise SystemExit("no rows produced")
    R["animal"] = R.probe.str.split("-").str[0]
    tmp = OUT + ".tmp"
    R.to_parquet(tmp, index=False); os.replace(tmp, OUT)     # atomic
    print(f"\nwrote {OUT}  {len(R):,} rows  ({time.time()-t00:.0f}s)")
    piv = (R.groupby("condition")
             .agg(clusters=("cluster_ids", "size"),
                  responder=("is_responder", "mean"),
                  excitatory=("is_excitatory", "mean"),
                  inhibitory=("is_inhibitory", "mean")))
    print("\nresponder fraction, ALL THREE at the same matched trial count:")
    print(piv.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nper animal (responder fraction):")
    print(R.pivot_table(index="animal", columns="condition", values="is_responder")
           .to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
