"""Build psths_post_artifact/ from psths/ by masking the stimulus-offset transient and
re-smoothing. Reads psths/ only; nothing is written there.

The transient is a ~2 ms common-mode step from the solenoid driver turning off, so it is on
click and puff and not on flash. Masking the raw counts rather than the smoothed trace keeps
the causal kernel's forward reach out of the late window.
"""
# %% Mask the stimulus-offset electrical transient and re-smooth
#
# Builds psths_post_artifact/ from psths/. Nothing is written to psths/ — this script
# only reads it.
#
# WHAT THE ARTIFACT IS
#   A ~2 ms common-mode electrical transient, present on 89/294 probes, fired by the
#   solenoid driver turning off. GF's raw-AP survey puts its onset 5.8 ms after click
#   offset and 6.3 ms after puff offset; in the 5 ms PSTH grid it reads as a dip-spike-dip
#   at 202.5 / 207.5 / 212.5 ms with a tail to 217.5, back to noise by 222.5.
#   It is on click/puff (solenoid-driven) and NOT on flash (LED). Manual curation does
#   not remove it: it injects coincident spikes into existing units rather than forming
#   its own cluster.
#
# WHY MASK THE RAW COUNTS RATHER THAN THE SMOOTHED TRACE
#   prep_PSTHs smooths fr_hz with a CAUSAL half-Gaussian, sigma = 25 ms, 5 sigma cutoff
#   = 26 taps = 125 ms of forward reach. A 5-bin artifact therefore contaminates the
#   smoothed trace from 197.5 out to ~342.5 ms — 65% of LATE_WIN. Masking the smoothed
#   output would mean discarding all of that. Masking the convolution INPUT and
#   re-smoothing leaves every bin defined.
#
# NO NaNs ARE USED
#   A NaN fill would propagate across the full 125 ms kernel reach. Instead the mask is
#   boolean: masked entries are zeroed in the numerator and simultaneously zeroed in a
#   denominator that tracks surviving kernel mass,
#       fr_hz(t) = SUM_k KER[k]*hz(t-k)*ok(t-k) / SUM_k KER[k]*ok(t-k)
#   Where nothing is masked the denominator is exactly 1.0 and the result is
#   bit-identical to prep_PSTHs. That is asserted per probe, not assumed.
#
# CAUSALITY BUYS TWO THINGS
#   (1) Nothing before the mask can change, so EARLY_WIN, POST_STIM_OFF_WIN, AUC_WIN and
#       BASE_WIN are provably untouched — fr_hz is recomputed only for bin_time >= MASK_LO.
#   (2) It sidesteps the warm-up problem: prep_PSTHs smooths with 100 ms of pre-roll
#       (PETH_PRE 1.1 vs SAVE_PRE 1.0) that is NOT in the saved file, so a naive full
#       re-smooth would corrupt the first 125 ms. Restarting the convolution KSPAN before
#       MASK_LO gives every recomputed bin full kernel support.
#
# OUTPUT
#   spike_count   carried through UNMODIFIED -- true raw uint16 counts. Use artifact_bin
#                 to exclude the masked bins; nothing is deleted from the file.
#   artifact_bin  new boolean, which bins were excluded from the convolution
#   fr_hz         re-smoothed; differs from psths/ only on driven rows, 197.5-342.5 ms.
#                 The forward smear of the transient is removed across that whole span,
#                 which is the part that CANNOT be fixed by filtering at read time.
#   _avg          rebuilt exactly as prep_PSTHs does (fr_raw_hz, baseline_hz, fr_bs, fr_norm)
#
#   fr_raw_hz in _avg is spike_count-derived and so still contains the artifact in the
#   masked bins, by design -- filter on artifact_bin to exclude it.
#
# Resumable: probes already present in the output are skipped. That makes changing the
# window dangerous on a populated tree — WIPE IT FIRST, or you get two windows silently
# mixed in one directory. This has happened.

import os, sys, glob, time, gc
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

# ──────────────── CONFIG ────────────────
SRC = os.environ.get("DISCOFLOW_PSTH_IN",
                     "/Volumes/npx_nfs/shared_s3/disco-per-cl/psths")
DST = os.environ.get("DISCOFLOW_PSTH_OUT",
                     "/Volumes/npx_nfs/shared_s3/disco-per-cl/psths_post_artifact")

# THE MASK WINDOW — seconds post stimulus ONSET, half-open [lo, hi).
#
# GF's raw-AP survey (2026-09-24) puts the transient ONSET at 5.8 ms after click offset
# and 6.3 ms after puff offset, and recommends dropping -9 to +12 ms around it.
#
# ANCHORED TO ONSET, NOT TO stimulus_times.htsv's `offset`. A no-prior latency search over
# the full +/-1 s window puts the step at 202.5 ms in sessions programmed at 500 ms (Curry)
# and 1000 ms (Theo) as well as 200 ms (Tula) — there is NO step at their programmed
# offset + 5.8 ms. So `htsv.offset` does not give the true drive-off time outside the
# 200 ms cohort. Taking offset = 200 ms, where GF measured:
#     click  200 + 5.8 = 205.8   ->  [196.8, 217.8]
#     puff   200 + 6.3 = 206.3   ->  [197.3, 218.3]
# On the 5 ms grid both select the same five centres: 197.5 202.5 207.5 212.5 217.5.
# The 0.5 ms click/puff difference does not survive binning; it is kept per-stimulus below
# so a finer grid would still be handled correctly.
#
# Do NOT re-measure this on a high-passed trace: subtracting a 45 ms boxcar
# (uniform_filter1d size=9, what the notebooks use for display) puts flanking troughs at
# peak +/- 20 ms and makes the event look like it spans 187.5-227.5. That is the filter.
ONSET_MS  = {"click": 205.8, "fast_isi_click": 205.8, "puff": 206.3}
LEAD_MS   = float(os.environ.get("DISCO_ARTIFACT_LEAD",  9.0))    # drop this much before
TRAIL_MS  = float(os.environ.get("DISCO_ARTIFACT_TRAIL", 12.0))   # and this much after

def mask_window(stim):
    """[lo, hi) in seconds for one stimulus label."""
    c = ONSET_MS[stim]
    return (c - LEAD_MS) / 1000.0, (c + TRAIL_MS) / 1000.0

MASK_LO = min(mask_window(s)[0] for s in ONSET_MS)   # for logging / the lockfile
MASK_HI = max(mask_window(s)[1] for s in ONSET_MS)

# Solenoid-driven stimuli only. flash is LED-driven and has no transient; masking it
# would delete real signal (200-220 ms holds 63% of the Wake flash peak, and the NREM
# suppression at that latency). omission is the withheld click — nothing fires.
DRIVEN = {"click", "puff", "fast_isi_click"}

# The FAST_ISI animals reuse two labels: raw "click" is the 2.087 s train and raw "tone"
# is the withheld click. psths/ carries the RAW labels, so relabel before masking or the
# mask lands on the omission control. Mirrors cohort.STIMULUS_RENAMES / FAST_ISI.
RENAME = {"click": "fast_isi_click", "tone": "omission"}
FAST_ISI = {"ANPIX55-Batman", "ANPIX58-Waxey", "ANPIX59-Dua"}

# Must match prep_PSTHs exactly.
BIN_SIZE = 0.005
KR_SIG = 0.025
BASE_WIN = (-0.200, 0.0)
BASE_OFFSET = 0.5

# Probes are independent, so they parallelise cleanly. NFS bandwidth binds before CPU
# or RAM does (the biggest probe is ~327 M rows / ~9 GB), so more workers stops helping
# well before it starts hurting.
WORKERS = int(os.environ.get("DISCO_MASK_WORKERS", 12))

LOCK = os.path.join(DST, ".mask_running.lock")
# ────────────────────────────────────────


def causal_half_gaussian_kernel(sigma_s=KR_SIG, bin_s=BIN_SIZE, cutoff=5.0):
    """Identical to prep_PSTHs.causal_half_gaussian_kernel."""
    sigma_bins = sigma_s / bin_s
    K = int(np.ceil(cutoff * sigma_bins))
    k = np.arange(0, K + 1, dtype=float)
    ker = np.exp(-0.5 * (k / sigma_bins) ** 2)
    return ker / ker.sum()


KER = causal_half_gaussian_kernel()
KSPAN = (len(KER) - 1) * BIN_SIZE          # 0.125 s of forward reach


def smooth_renormalised(X, ok):
    """Causal smooth of X (n, T) Hz, renormalised over the taps ok marks as present.

    X must already be zeroed where ok is False. Where a row has ok all True the
    denominator is exactly 1.0 and this reduces to prep_PSTHs.causal_smooth_rows.
    """
    T = X.shape[1]
    out = np.empty_like(X)
    for i in range(X.shape[0]):
        num = np.convolve(X[i], KER, "full")[:T]
        den = np.convolve(ok[i].astype(float), KER, "full")[:T]
        out[i] = num / np.maximum(den, 1e-12)
    return out


def process(src_path):
    base = os.path.basename(src_path)
    subject = base.split("_")[0]
    df = pd.read_parquet(src_path)

    if subject in FAST_ISI:
        df["stimulus"] = df["stimulus"].astype(str).replace(RENAME).astype("category")

    bins = np.sort(df.bin_time.unique())
    T = len(bins)
    df = df.sort_values(["trial_time", "cluster_ids", "bin_time"],
                        kind="stable").reset_index(drop=True)
    if len(df) % T:
        raise RuntimeError(f"ragged bin grid in {base}")
    N = len(df) // T

    counts = df.spike_count.to_numpy(float).reshape(N, T)
    orig = df.fr_hz.to_numpy(float).reshape(N, T)
    stim = df.stimulus.to_numpy()[::T]
    driven = np.isin(stim, list(DRIVEN))

    ok = np.ones((N, T), bool)
    for lab in DRIVEN:
        rows_l = stim == lab
        if not rows_l.any():
            continue
        lo, hi = mask_window(lab)
        ok[np.ix_(rows_l, (bins >= lo) & (bins < hi))] = False

    # Causal kernel: only bins >= MASK_LO can change. Restart KSPAN earlier so every
    # recomputed bin sees a full 26-tap window.
    start = int(np.searchsorted(bins, MASK_LO - KSPAN - 1e-9))
    new = smooth_renormalised(np.where(ok, counts / BIN_SIZE, 0.0)[:, start:],
                              ok[:, start:])
    out = orig.copy()
    changed = bins >= MASK_LO
    out[:, changed] = new[:, changed[start:]]

    # Guards — fail the probe rather than write something wrong.
    if not np.array_equal(out[:, bins < MASK_LO], orig[:, bins < MASK_LO]):
        raise RuntimeError(f"{base}: pre-mask bins drifted (causality violated)")
    if not np.array_equal(out[~driven], orig[~driven]):
        raise RuntimeError(f"{base}: non-driven rows changed (flash/omission touched)")

    df["fr_hz"] = out.reshape(-1)
    df["artifact_bin"] = (~ok).reshape(-1)
    # DROP the masked bins, in BOTH signals. The re-smooth above already removes the
    # transient's contribution from the 125 ms of kernel reach beyond it (out to
    # ~342.5 ms); setting the masked bins themselves to NaN means no reconstructed value
    # is ever averaged as if it were data. Downstream means must be nan-aware, which is
    # the point — code that is not fails loudly rather than quietly averaging an invented
    # number.
    #
    # spike_count is masked too, not just fr_hz. Leaving raw counts intact would have kept
    # them auditable, but it leaves two live holes: detect_responders can be run with
    # DISCO_SIGNAL=spike_count, which would read the artifact straight back with no
    # warning, and fr_raw_hz in the _avg files is spike_count-derived. "Those bins are
    # gone" has to be true of the file, not a convention a reader must remember.
    # uint16 cannot hold NaN, so the column becomes float32 (2x that column's bytes).
    # The unmasked counts remain in psths/, which this script never writes to.
    # The masked bins keep NUMBERS, not NaN. fr_hz there is the renormalised-kernel
    # estimate (the artifact's own taps excluded); spike_count stays the true raw count.
    # artifact_bin is how a consumer excludes them -- explicitly, by filtering on the
    # flag -- rather than by tripping over NaN.
    #
    # NaN was tried and abandoned: six of seven downstream scripts treat NaN as "bad
    # data, drop or zero it", so it silently deleted every driven-stimulus responder
    # (detect_responders) and manufactured OFF periods (build_off_strata). Exclusion
    # has to be opt-in at the consumer, not a landmine in the file.
    df.to_parquet(os.path.join(DST, base), compression="zstd", index=False)

    # ── _avg, reproducing prep_PSTHs ──
    s = df[["state", "stimulus", "cluster_ids", "bin_time", "fr_hz", "spike_count"]]
    # mean() skips NaN, so a masked bin yields NaN only if it is masked on EVERY trial —
    # which is exactly the intent: the bin is dropped for that stimulus, not averaged away.
    # artifact_bin is NOT stored in _avg: it is a pure function of (stimulus, bin_time),
    # so config.artifact_bins() derives it wherever it is needed. Storing a derivable
    # flag in two files invites them to disagree.
    avg = (s.groupby(["state", "stimulus", "cluster_ids", "bin_time"],
                     as_index=False, observed=True)
             .agg(fr_hz=("fr_hz", "mean"), spike_count=("spike_count", "mean")))
    avg["fr_raw_hz"] = avg.pop("spike_count") / BIN_SIZE

    bl = s[(s.bin_time >= BASE_WIN[0]) & (s.bin_time < BASE_WIN[1])]
    bl = (bl.groupby(["state", "cluster_ids"], as_index=False, observed=True)["fr_hz"]
            .mean().rename(columns={"fr_hz": "baseline_hz"}))
    avg = avg.merge(bl, on=["state", "cluster_ids"], how="left")
    avg["fr_bs"] = avg.fr_hz - avg.baseline_hz
    avg["fr_norm"] = avg.fr_bs / (avg.baseline_hz + BASE_OFFSET)

    meta = df.drop_duplicates("cluster_ids").set_index("cluster_ids")
    for c in ["subject", "experiment", "probe", "depth", "histology",
              "region_base", "subject_expt_probe"]:
        avg[c] = avg.cluster_ids.map(meta[c])
    avg.to_parquet(os.path.join(DST, base.replace("_perCL_trials", "_perCL_avg")),
                   compression="zstd", index=False)
    return len(df), N


def main():
    os.makedirs(DST, exist_ok=True)
    # One writer only. Two instances silently interleave, and because each skips files
    # the other finished you end up with two mask windows in one tree and no way to tell
    # which file came from which. This has happened.
    if os.path.exists(LOCK):
        with open(LOCK) as fh:
            held = fh.read().strip()
        raise SystemExit(f"lock held: {LOCK} ({held}). Another run is active — check with\n"
                         f"  ps -eo pid,args | grep mask_offset_artifact\n"
                         f"and remove the lock only if no worker is alive.")
    with open(LOCK, "w") as fh:
        fh.write(f"pid={os.getpid()} host={os.uname().nodename} "
                 f"start={time.strftime('%F %T')} win={MASK_LO}-{MASK_HI}\n")
    try:
        files = sorted(glob.glob(f"{SRC}/*_perCL_trials.parquet"))
        todo = [f for f in files
                if not os.path.exists(os.path.join(DST, os.path.basename(f)))]
        print(f"{len(files)} probes: {SRC} -> {DST}", flush=True)
        print(f"mask [{MASK_LO*1000:.1f}, {MASK_HI*1000:.1f}) ms on {sorted(DRIVEN)}",
              flush=True)
        print(f"{len(files)-len(todo)} already present, {len(todo)} to build, "
              f"{WORKERS} workers", flush=True)
        t_all = time.time()
        done = 0
        if todo:
            with ProcessPoolExecutor(max_workers=WORKERS) as ex:
                fut = {ex.submit(process, f): f for f in todo}
                for f in as_completed(fut):
                    base = os.path.basename(fut[f])
                    done += 1
                    try:
                        nrow, N = f.result()
                        print(f"[{done}/{len(todo)}] {base}  {nrow:,} rows, "
                              f"{N:,} trial x unit", flush=True)
                    except Exception as e:
                        print(f"[{done}/{len(todo)}] {base}  ERR "
                              f"{type(e).__name__}: {e}", flush=True)
        print(f"DONE in {(time.time()-t_all)/60:.1f} min", flush=True)
    finally:
        if os.path.exists(LOCK):
            os.remove(LOCK)


if __name__ == "__main__":
    main()
