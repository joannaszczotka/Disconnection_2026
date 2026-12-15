"""Responder detection: Mann-Whitney per time bin against the pooled pre-stimulus baseline,
BH-FDR, then a run-length filter. Excitatory and inhibitory tested separately, so a neuron
can be either for different stimuli or states.

Output: <psths>/responders[_raw][_nofdr]/ and unified_responder_lookup*.parquet
"""
# %% Unified responder detection — excitatory + inhibitory in one pass
# Nir-style: MWU per time bin vs pooled baseline, BH-FDR, run-length + bridging
#
# Two independent handles, each writing to its own paths so variants coexist:
#   DISCO_FDR=bh|none         BH-FDR at q=0.05, or raw p<=ALPHA, before the run-length filter
#   DISCO_SIGNAL=fr_hz|spike_count   smoothed trace (published), or raw 5 ms counts
# e.g. DISCO_SIGNAL=spike_count DISCO_FDR=none -> responders_raw_nofdr/
#
# Tests both directions per (state × stimulus × cluster):
#   - excitated: alternative="greater" (response > baseline)
#   - inhibited: alternative="less"    (response < baseline)
#
# A neuron can be excitated for one stimulus/state and inhibited for another.
#
# Adapted for KR file format:
#   - signal column selected by DISCO_SIGNAL (see below)
#   - path: disco-per-cl/psths/*_perCL_trials.parquet
#
# Safety: serial processing, low-RAM (only baseline+response bins loaded),
#         REM minimum trial filter, gc after each file.

import os, glob, time, gc, sys
import numpy as np
import pandas as pd
import sys as _s; from pathlib import Path as _P
_s.path.insert(0, str(_P(__file__).resolve().parents[1]))
import config as _cfg            # artifact_bins(): one definition of the mask
from scipy.stats import mannwhitneyu
import warnings
warnings.filterwarnings('ignore', message='invalid value encountered in sqrt')

# ──────────────── CONFIG ────────────────
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import PSTH_DIR, PSTH_SIBLINGS                    # DISCO_ARTIFACT switches this
BASE_PATH   = os.environ.get("DISCOFLOW_PSTH_OUT", str(PSTH_DIR))
# Multiple-comparison handling across the 50 response bins.
#   "bh"   Benjamini-Hochberg FDR at Q_BH, then the run-length filter  (published)
#   "none" raw p < ALPHA, then the run-length filter                   (comparison)
# "none" is NOT uncorrected: the run-length + bridging step still requires MIN_RUN_MS of
# consecutive significant bins, which is itself a multiple-comparison control. The
# variants differ only in whether BH is applied before that step.
FDR_METHOD = os.environ.get("DISCO_FDR", "bh").lower()
if FDR_METHOD not in ("bh", "none"):
    raise SystemExit(f"DISCO_FDR={FDR_METHOD!r}; expected 'bh' or 'none'")
ALPHA = 0.05          # per-bin threshold used when FDR_METHOD == "none"

# Which signal the Mann-Whitney tests operate on.
#   "fr_hz"       the smoothed trace (causal Gaussian, sigma=25 ms)          [published]
#   "spike_count" raw integer counts per 5 ms bin                           [comparison]
#
# Why this matters: the kernel is 26 bins (130 ms) long, so with fr_hz a SINGLE spike
# raises ~26 consecutive bins. Adjacent tests are therefore far from independent, which
# makes BH-FDR hard to interpret and makes "2 consecutive significant bins" much weaker
# evidence than it appears. Raw counts in 5 ms bins genuinely are independent, so both
# controls mean what they claim.
#
# Binning is deliberately left at the native 5 ms rather than re-binned wider. Wider bins
# would buy power (at 25 ms only ~10% of cluster-bin cells are empty, versus ~26% at
# 5 ms) but min_len_bins and bridge_bins are derived from dt, so at 25 ms the run-length
# filter silently collapses to 1 bin with no bridging — two things would change at once
# and the comparison would be uninterpretable.
#
# Expect FEWER responders with raw counts: at 5 ms with ~100 trials the median cell holds
# ~2 spikes, so power is genuinely lower. A drop is therefore expected and is not by
# itself informative. The more useful comparisons are
# WHICH units change class, and whether onset estimates move earlier once the causal
# kernel's lag is removed.
SIGNAL = os.environ.get("DISCO_SIGNAL", "fr_hz")
if SIGNAL not in ("fr_hz", "spike_count"):
    raise SystemExit(f"DISCO_SIGNAL={SIGNAL!r}; expected 'fr_hz' or 'spike_count'")

# Each variant writes to its own location so the two can coexist and be compared.
_SUFFIX = ("" if SIGNAL == "fr_hz" else "_raw") + ("" if FDR_METHOD == "bh" else "_nofdr")
RESULTS_DIR = os.path.join(BASE_PATH, f"responders{_SUFFIX}")

# The combined lookup. Three scripts require this exact filename
# (build_responder_dataframe, build_baselines_dataframe, figures/fig3_psth). The combine
# below writes it, so a run refreshes it rather than reusing the previous one.
OUT_PATH    = os.path.join(BASE_PATH, f"unified_responder_lookup{_SUFFIX}.parquet")

# Re-running overwrites per-session results by default. Skipping sessions that already
# have output is only safe when the INPUTS cannot have changed, which is exactly the
# assumption that breaks during a reprocessing — set DISCO_RESUME=1 to opt in.
RESUME = os.environ.get("DISCO_RESUME", "") == "1"

BASE_WIN = (-1.000, 0.000)   # 1 second baseline
RESP_WIN = ( 0.000, 0.250)   # 0–250 ms response window

Q_BH       = 0.05    # BH FDR q
MIN_RUN_MS = 12.0    # minimum run length for significance
BRIDGE_MS  = 4.0     # bridge gaps up to this
REM_MIN_TRIALS = 2   # minimum trials for REM

# Columns to read (parquet is columnar, so only these are touched on disk)
USECOLS = [
    "trial_time", "cluster_ids", "bin_time", SIGNAL,
    "state", "stimulus", "subject_expt_probe",
]
# dtypes come from the parquet schema; the signal column is downcast purely to halve
# RAM. Mann-Whitney is a RANK test, so float32 cannot change any result.
# ────────────────────────────────────────


def now():
    return time.strftime("%H:%M:%S")

def log(msg):
    print(f"[{now()}] {msg}", flush=True)


# ──────────────── BH-FDR ────────────────
def bh_fdr_mask(pvals, q=0.05):
    """Benjamini–Hochberg FDR mask. Returns bool array."""
    p = np.asarray(pvals, dtype=float)
    out = np.zeros_like(p, dtype=bool)

    finite = np.isfinite(p)
    pv = p[finite]
    m = pv.size
    if m == 0:
        return out

    order = np.argsort(pv)
    pv_sorted = pv[order]
    thresh = (np.arange(1, m + 1, dtype=float) / m) * q
    passed = pv_sorted <= thresh
    if not np.any(passed):
        return out

    k = int(np.max(np.where(passed)[0]))
    cutoff = pv_sorted[k]
    out[finite] = p[finite] <= cutoff
    return out


def significant_bins(pvals):
    """Per-bin significance before the run-length filter (see FDR_METHOD)."""
    if FDR_METHOD == "bh":
        return bh_fdr_mask(pvals, q=Q_BH)
    p = np.asarray(pvals, dtype=float)
    return np.isfinite(p) & (p <= ALPHA)


# ──────────────── RUN-LENGTH FILTER ────────────────
def longest_runs_mask(sig_mask, min_len_bins, bridge_bins):
    """Bridge small gaps, then keep only runs >= min_len_bins."""
    a = sig_mask.astype(np.uint8).copy()

    # Bridge small gaps
    if bridge_bins > 0:
        i = 0; n = len(a)
        while i < n:
            while i < n and a[i] == 1:
                i += 1
            j = i
            while j < n and a[j] == 0:
                j += 1
            if 0 < (j - i) <= bridge_bins:
                a[i:j] = 1
            i = j

    # Keep only long enough runs
    out = np.zeros_like(a, dtype=bool)
    i = 0; n = len(a)
    while i < n:
        if a[i] == 0:
            i += 1
            continue
        j = i
        while j < n and a[j] == 1:
            j += 1
        if (j - i) >= min_len_bins:
            out[i:j] = True
        i = j

    return out


# ──────────────── PROCESS ONE FILE ────────────────
def process_one_file(path):
    """Process one KR CSV. Returns DataFrame with both exc and inh results per group."""
    df = pd.read_parquet(path, columns=USECOLS)
    # Work on a single column name downstream regardless of which signal was selected.
    df = df.rename(columns={SIGNAL: "sig"})
    df["sig"] = df["sig"].astype("float32")

    bt = df["bin_time"].to_numpy()
    keep = (((bt >= BASE_WIN[0]) & (bt < BASE_WIN[1])) |
            ((bt >= RESP_WIN[0]) & (bt <= RESP_WIN[1])))
    if not np.any(keep):
        return None

    chunk = df.loc[keep].copy()
    del df

    rows = []
    n_groups = chunk.groupby(["subject_expt_probe","cluster_ids","state","stimulus"], sort=False).ngroups
    for gi, ((sep, cid, st, sm), g) in enumerate(chunk.groupby(
        ["subject_expt_probe", "cluster_ids", "state", "stimulus"], sort=False
    )):
        if gi % 100 == 0:
            print(f"    group {gi}/{n_groups} cid={cid} st={st} sm={sm}", flush=True)
        times = np.sort(g["bin_time"].unique())
        if len(times) < 3:
            continue

        diffs = np.diff(times)
        dt = float(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else 0.001

        min_len_bins = max(1, int(round((MIN_RUN_MS / 1000.0) / dt)))
        bridge_bins  = int(round((BRIDGE_MS  / 1000.0) / dt))

        base_mask = (times >= BASE_WIN[0]) & (times < BASE_WIN[1])
        test_mask = (times >= RESP_WIN[0]) & (times <= RESP_WIN[1])
        # Bins inside the stimulus-offset mask. Their fr_hz is an ESTIMATE (the kernel
        # renormalised over surviving taps), not a measurement, so they are excluded from
        # the test. The bins are NOT dropped from `times`: MIN_RUN_MS is 12 ms and
        # BRIDGE_MS 4 ms, so removing a 25 ms hole would make 192.5 and 222.5 adjacent
        # and let the run-length filter invent a continuous run across it.
        art_by_time = _cfg.artifact_bins(sm, times)
        if not np.any(test_mask) or not np.any(base_mask):
            continue

        # REM minimum trials
        tri_trials = g[g["bin_time"].between(RESP_WIN[0], RESP_WIN[1])]["trial_time"].nunique()
        if str(st) == "R" and tri_trials < REM_MIN_TRIALS:
            continue

        need_idx = np.where(base_mask | test_mask)[0]
        tsel = times[need_idx]

        # Build trial × time matrix
        idx_map = {t: i for i, t in enumerate(times)}
        gg = g.assign(t_idx=g["bin_time"].map(idx_map))

        trials = gg["trial_time"].unique()
        nT = len(trials)
        nB = len(tsel)
        if nT < 2:
            continue

        M = np.full((nT, nB), np.nan, dtype=float)
        t2row = {tr: i for i, tr in enumerate(trials)}
        need_pos = {ti: k for k, ti in enumerate(need_idx)}

        for r in gg.itertuples(index=False):
            k = need_pos.get(r.t_idx, None)
            if k is not None:
                M[t2row[r.trial_time], k] = float(r.sig)

        # Keep only complete trials.
        #
        # A column that is NaN in EVERY trial is a deliberately masked bin (the
        # stimulus-offset artifact window, see mask_offset_artifact.py), not missing
        # data. Testing completeness against those would discard every trial of every
        # masked stimulus and report zero responders, so they are excluded from the
        # completeness test. Sporadic NaN still means a genuinely incomplete trial and
        # still drops that trial.
        masked_cols = np.isnan(M).all(axis=0)
        M = M[~np.isnan(M[:, ~masked_cols]).any(axis=1)]
        if M.shape[0] < 2:
            continue
        # Masked columns stay NaN from here: mannwhitneyu returns NaN for them, and
        # bh_fdr_mask / significant_bins treat non-finite p as not significant, so a
        # masked bin is excluded from the run-length filter rather than tested.

        bcols = np.where(base_mask[need_idx])[0]
        tcols = np.where(test_mask[need_idx])[0]
        if len(bcols) == 0 or len(tcols) == 0:
            continue

        baseline_vec = M[:, bcols].ravel(order="C")
        mean_trace = M[:, tcols].mean(axis=0)
        t_abs = tsel[tcols]

        # ── Test EXCITATORY (greater) ──
        p_exc = np.full(len(tcols), np.nan, dtype=float)
        for i, c in enumerate(tcols):
            try:
                p_exc[i] = mannwhitneyu(M[:, c], baseline_vec, alternative="greater", method="asymptotic").pvalue
            except Exception:
                p_exc[i] = np.nan

        p_exc[art_by_time[tcols]] = np.nan      # masked bins: excluded, not tested
        sig_exc = longest_runs_mask(significant_bins(p_exc), min_len_bins, bridge_bins)

        if sig_exc.any():
            sig_times_exc = t_abs[sig_exc]
            peak_idx = int(np.argmax(mean_trace * sig_exc))
            is_exc = True
            exc_onset = float(sig_times_exc[0])
            exc_peak  = float(t_abs[peak_idx])
            exc_dur   = float(sig_exc.sum() * dt)
        else:
            is_exc = False
            exc_onset = np.nan
            exc_peak  = np.nan
            exc_dur   = 0.0

        # ── Test INHIBITORY (less) ──
        p_inh = np.full(len(tcols), np.nan, dtype=float)
        for i, c in enumerate(tcols):
            try:
                p_inh[i] = mannwhitneyu(M[:, c], baseline_vec, alternative="less", method="asymptotic").pvalue
            except Exception:
                p_inh[i] = np.nan

        p_inh[art_by_time[tcols]] = np.nan      # masked bins: excluded, not tested
        sig_inh = longest_runs_mask(significant_bins(p_inh), min_len_bins, bridge_bins)

        if sig_inh.any():
            sig_times_inh = t_abs[sig_inh]
            masked_trace = np.where(sig_inh, mean_trace, np.inf)
            trough_idx = int(np.argmin(masked_trace))
            is_inh = True
            inh_onset   = float(sig_times_inh[0])
            inh_trough  = float(t_abs[trough_idx])
            inh_dur     = float(sig_inh.sum() * dt)
        else:
            is_inh = False
            inh_onset   = np.nan
            inh_trough  = np.nan
            inh_dur     = 0.0

        rows.append([
            sep, int(cid), str(st), str(sm), int(M.shape[0]), dt,
            is_exc, exc_onset, exc_peak, exc_dur,
            is_inh, inh_onset, inh_trough, inh_dur,
        ])

    if not rows:
        return None

    return pd.DataFrame(rows, columns=[
        "subject_expt_probe", "cluster_ids", "state", "stimulus",
        "n_trials", "bin_dt_s",
        "is_excitatory", "exc_onset_s", "exc_peak_s", "exc_dur_s",
        "is_inhibitory", "inh_onset_s", "inh_trough_s", "inh_dur_s",
    ])



def _run_one(path):
    """One probe, start to finish. Returns (name, status, n_exc, n_inh).

    Probes are independent and each writes only its own parquet, so this
    parallelises with no shared state and no locking. The arithmetic is unchanged.
    """
    session = os.path.basename(path).replace("_perCL_trials.parquet", "")
    out_file = os.path.join(RESULTS_DIR, f"{session}_responders.parquet")
    if RESUME and os.path.exists(out_file):
        return (session, "skip", 0, 0)
    try:
        df = process_one_file(path)
        if df is None:
            return (session, "empty", 0, 0)
        df.to_parquet(out_file, index=False, compression="zstd")
        return (session, "ok", int(df["is_excitatory"].sum()), int(df["is_inhibitory"].sum()))
    except Exception as e:
        return (session, f"ERR {type(e).__name__}: {e}", 0, 0)


# ──────────────── MAIN ────────────────
if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(BASE_PATH, "*_perCL_trials.parquet")))
    if not files:
        raise SystemExit(f"No *_perCL_trials.parquet files found in {BASE_PATH}")

    log(f"Found {len(files)} per-trial files")
    log(f"Per-session output dir: {RESULTS_DIR}")
    log(f"Combined output: {OUT_PATH}")
    log(f"Resume mode: {'ON (existing results kept)' if RESUME else 'OFF (results overwritten)'}")
    log(f"Signal: {SIGNAL}" + ("  (smoothed, sigma=25 ms)" if SIGNAL == "fr_hz"
                               else "  (RAW counts, 5 ms bins)"))
    log(f"Multiple-comparison method: {FDR_METHOD.upper()}"
        + (f" (q={Q_BH})" if FDR_METHOD == "bh" else f" (raw p<={ALPHA}, no FDR)")
        + f"  -> {os.path.basename(RESULTS_DIR)}/")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Any *_responders.csv already present that does NOT correspond to an input file is a
    # leftover from a previous run. It would be swept into the combined lookup below, so
    # refuse rather than silently mixing runs.
    expected = {os.path.basename(f).replace("_perCL_trials.parquet", "") for f in files}
    stale = sorted(os.path.basename(f).replace("_responders.parquet", "")
                   for f in glob.glob(os.path.join(RESULTS_DIR, "*_responders.parquet"))
                   if os.path.basename(f).replace("_responders.parquet", "") not in expected)
    if stale:
        raise SystemExit(
            f"{len(stale)} responder file(s) in {RESULTS_DIR} have no matching input:\n"
            + "\n".join(f"    {x}" for x in stale)
            + f"\nThese are from an earlier run and would be merged into {os.path.basename(OUT_PATH)}. "
              f"Move the directory aside first.")


    WORKERS = int(os.environ.get("DISCO_RESP_WORKERS", 24))
    log(f"{len(files)} probes, {WORKERS} workers")
    n_ok = n_err = n_skip = 0
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(_run_one, f): f for f in files}
        for k, fut in enumerate(as_completed(futs), 1):
            session, status, n_exc, n_inh = fut.result()
            if status == "ok":
                n_ok += 1
                log(f"[{k}/{len(files)}] {session}  ✓ {n_exc} exc, {n_inh} inh")
            elif status == "skip":
                n_skip += 1
            elif status == "empty":
                log(f"[{k}/{len(files)}] {session}  ✓ No results")
            else:
                n_err += 1
                log(f"[{k}/{len(files)}] {session}  {status}")
    log("────────────────────────────────────────────────────────────")
    log(f"Processed: {n_ok} | Skipped: {n_skip} | Errors: {n_err}")

    if n_err:
        raise SystemExit(f"{n_err} session(s) failed — NOT writing {os.path.basename(OUT_PATH)}. "
                         f"A lookup missing sessions would silently shrink every downstream "
                         f"analysis that reads it.")

    # ── Combine into the unified lookup ──
    parts = sorted(glob.glob(os.path.join(RESULTS_DIR, "*_responders.parquet")))
    if len(parts) != len(files):
        raise SystemExit(f"{len(parts)} per-session files for {len(files)} inputs — refusing "
                         f"to write an incomplete lookup.")

    log(f"Combining {len(parts)} per-session files → {OUT_PATH}")
    combined = pd.concat((pd.read_parquet(f) for f in parts), ignore_index=True)

    # The old CSV carried a derived `_key` column (subject|cluster|state|stimulus). It is
    # not written here: figS3, its only consumer, builds the key itself, and as text it
    # cost 2.2 MB of the 3.2 MB parquet.
    for c in ("subject_expt_probe", "state", "stimulus"):
        combined[c] = combined[c].astype("category")
    combined.to_parquet(OUT_PATH, index=False, compression="zstd")
    log(f"DONE. {len(combined):,} rows, {os.path.getsize(OUT_PATH)/1e6:.0f} MB")
    log(f"  neurons: {combined.groupby(['subject_expt_probe','cluster_ids']).ngroups:,}")
    log(f"  excitatory rows: {int(combined['is_excitatory'].sum()):,} | "
        f"inhibitory rows: {int(combined['is_inhibitory'].sum()):,}")