# %% Unified responder detection — excitatory + inhibitory in one pass
# Nir-style: MWU per time bin vs pooled baseline, BH-FDR, run-length + bridging
#
# Tests both directions per (state × stimulus × cluster):
#   - excitated: alternative="greater" (response > baseline)
#   - inhibited: alternative="less"    (response < baseline)
#
# A neuron can be excitated for one stimulus/state and inhibited for another.
#
# Adapted for KR file format:
#   - column: fr_hz (not fr_kr_hz)
#   - path: disco-per-cl/psths/*_perCL_kr.csv
#
# Safety: serial processing, low-RAM (only baseline+response bins loaded),
#         REM minimum trial filter, gc after each file.

import os, glob, time, gc
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import warnings
warnings.filterwarnings('ignore', message='invalid value encountered in sqrt')

# ──────────────── CONFIG ────────────────
BASE_PATH   = "/Volumes/npx_nfs/shared_s3/disco-per-cl/psths"
RESULTS_DIR = os.path.join(BASE_PATH, "responders")
OUT_PATH    = os.path.join(BASE_PATH, "responders_lookup.csv")

BASE_WIN = (-1.000, 0.000)   # 1 second baseline
RESP_WIN = ( 0.000, 0.250)   # 0–250 ms response window

Q_BH       = 0.05    # BH FDR q
MIN_RUN_MS = 12.0    # minimum run length for significance
BRIDGE_MS  = 4.0     # bridge gaps up to this
REM_MIN_TRIALS = 2   # minimum trials for REM

# Columns to read from KR files (keep minimal for RAM)
USECOLS = [
    "trial_time", "cluster_ids", "bin_time", "fr_hz",
    "state", "stimulus", "subject_expt_probe",
]
DTYPES = {
    "trial_time": "float64",
    "cluster_ids": "int64",
    "bin_time": "float32",
    "fr_hz": "float32",
    "state": "category",
    "stimulus": "category",
    "subject_expt_probe": "string",
}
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
    df = pd.read_csv(path, usecols=USECOLS, dtype=DTYPES)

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
                M[t2row[r.trial_time], k] = float(r.fr_hz)

        # Keep only complete trials
        M = M[~np.isnan(M).any(axis=1)]
        if M.shape[0] < 2:
            continue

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

        sig_exc = longest_runs_mask(bh_fdr_mask(p_exc, q=Q_BH), min_len_bins, bridge_bins)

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

        sig_inh = longest_runs_mask(bh_fdr_mask(p_inh, q=Q_BH), min_len_bins, bridge_bins)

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


# ──────────────── MAIN ────────────────
if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(BASE_PATH, "*_perCL_kr.csv")))
    if not files:
        raise SystemExit(f"No *_perCL_kr.csv files found in {BASE_PATH}")

    log(f"Found {len(files)} KR files")
    log(f"Per-session output dir: {RESULTS_DIR}")
    # log(f"Combined output: {OUT_PATH}")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # wrote_header = os.path.exists(OUT_PATH) and os.path.getsize(OUT_PATH) > 0
    n_ok = 0
    n_err = 0
    n_skip = 0

    for i, path in enumerate(files, 1):
        fname = os.path.basename(path)
        session_name = fname.replace("_perCL_kr.csv", "")

        # Skip if already done
        out_file = os.path.join(RESULTS_DIR, f"{session_name}_responders.csv")
        if os.path.exists(out_file):
            n_skip += 1
            continue

        try:
            log(f"[{i}/{len(files)}] {fname} ...")
            result_df = process_one_file(path)

            if result_df is None:
                log("  ✓ No results")
                continue

            # Save per-session
            result_df.to_csv(out_file, index=False)
            n_exc = result_df['is_excitatory'].sum()
            n_inh = result_df['is_inhibitory'].sum()
            n_tot = len(result_df)
            log(f"  ✓ {n_tot} rows ({n_exc} exc, {n_inh} inh) → {os.path.basename(out_file)}")

            # # Append to combined — commented out, combine separately when all probes are done
            # mode = "w" if not wrote_header else "a"
            # header = not wrote_header
            # result_df.to_csv(OUT_PATH, index=False, mode=mode, header=header)
            # wrote_header = True

            del result_df
            n_ok += 1

        except Exception as e:
            log(f"  ✗ ERROR: {e}")
            import traceback; traceback.print_exc()
            n_err += 1

        gc.collect()

    log("────────────────────────────────────────────────────────────")
    log(f"DONE. Processed: {n_ok} | Skipped: {n_skip} | Errors: {n_err}")
    # # Combine all per-probe CSVs when ready:
    # # parts = sorted(glob.glob(os.path.join(RESULTS_DIR, "*_responders.csv")))
    # # pd.concat([pd.read_csv(f) for f in parts], ignore_index=True).to_csv(OUT_PATH, index=False)