"""
Extract evoked LFPs from raw Neuropixels recordings.

For each (subject, experiment, probe), loads the LFP, applies same-column bipolar
re-referencing, assigns each bipolar channel to an anatomical region using the
per-probe boundaries CSV, and extracts peri-stimulus epochs around each
stimulus event. Two regional LFP readouts are computed and saved per
(structure, stimulus, state):

    1. Regional-mean readout: trial-wise average of all bipolar channels assigned
       to the region, then z-scored against the trial's pre-stimulus baseline.
    2. Peak-channel readout: a single representative channel per (region, stim)
       is selected as the one with the largest mean absolute deflection in the
       0-200 ms post-stimulus window, averaged across wake trials. The selection
       is held fixed across all vigilance states.

Output: evoked_lfps_<subject>_<experiment>_<probe>.csv with one row per
(structure, stimulus, state, time, readout) combination.

KEY METHODOLOGICAL CHOICES
--------------------------
* Bipolar derivation is stride-2 (`lfp[:, 2:] - lfp[:, :-2]`) to give same-column
  vertical pairs (40 um in NPX 1.0 geometry) rather than the alternating-column
  mix produced by `np.diff`. After regional averaging, this is mathematically
  equivalent (up to a normalization factor) to a within-region superficial-deep
  differential.
* Native time is computed from the actual sample times (`time_arr[start:end] -
  stim_time`) rather than `np.linspace(-PRE, POST, n_samples)`, which fixes a
  sub-millisecond alignment drift in the previous version.
* Resampling to the common 500 Hz grid is via linear interpolation. For evoked
  components <100 Hz this is well below Nyquist; high-frequency aliasing is
  negligible for the timescales of interest.
* White-matter and fiber-tract channels are excluded via `SKIP_LABELS`.
"""

import gc
# Trials come from trial_info.csv (build_trial_table.py), not from a merge performed
# here. See code/preprocessing/TRIAL_INFO.md.
import os
import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # put code/ on sys.path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.stats import sem

import ecephys.wne.utils as wne_utils
import wisc_ecephys_tools as wet


# ─── Common time grid ─────────────────────────────────────────────────────
PRE_TIME = 1.0
POST_TIME = 1.0
FS_COMMON = 500  # Hz
COMMON_TIME = np.arange(-PRE_TIME, POST_TIME, 1.0 / FS_COMMON)
N_COMMON = len(COMMON_TIME)
BASELINE_IDX = np.searchsorted(COMMON_TIME, 0)

# Window for peak-channel selection (wake-only) and z-scoring baseline
PEAK_WINDOW = (0.0, 0.2)  # seconds post-stimulus
PEAK_IDX = (COMMON_TIME >= PEAK_WINDOW[0]) & (COMMON_TIME <= PEAK_WINDOW[1])


# ─── Histology / region assignment ────────────────────────────────────────
SKIP_LABELS = {
    "int", "fiber tracts", "cc", "ec", "cpd", "em", "fa", "fp",
    "cing", "or", "opt", "ar", "cst", "ml", "tb", "bsc", "sup",
    "dscp", "scp", "vsp", "rust", "mcp", "py", "lfbs",
    "root", "lfbst", "eps", "amc", "act",
}


def strip_df_strings(df):
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    return df


def load_boundaries(path):
    df = strip_df_strings(pd.read_csv(path))
    return [(int(r["lo"]), int(r["hi"]), str(r["label"]).strip())
            for _, r in df.iterrows()]


def get_boundaries(base_path, probe):
    bp = os.path.join(base_path, f"{probe}_boundaries.csv")
    if os.path.exists(bp):
        print(f"    Using {probe}_boundaries.csv")
        return load_boundaries(bp)
    print(f"    No {probe}_boundaries.csv — skipping")
    return None


def assign_region(depth, boundaries):
    for lo, hi, label in boundaries:
        if lo <= depth < hi:
            if label.lower() in SKIP_LABELS:
                return None
            return label
    return None


# ─── Z-scoring and readouts ───────────────────────────────────────────────
def zscore_per_trial_per_channel(trials_arr):
    """
    trials_arr: (n_trials, N_COMMON, n_channels)
    Z-scores each trial × channel against its own pre-stimulus baseline.
    Returns array of same shape.
    """
    pre = trials_arr[:, :BASELINE_IDX, :]
    mu = np.nanmean(pre, axis=1, keepdims=True)
    std = np.nanstd(pre, axis=1, keepdims=True)
    std_safe = np.where(std > 0, std, 1.0)
    z = (trials_arr - mu) / std_safe
    # Where std was zero, fall back to mean-subtracted
    zero_std = (std == 0)
    if zero_std.any():
        z = np.where(np.broadcast_to(zero_std, z.shape),
                     trials_arr - mu, z)
    return z


def select_peak_channel(trials_z_wake):
    """
    trials_z_wake: (n_wake_trials, N_COMMON, n_channels), z-scored.
    Returns index (within the channel dimension) of the channel with the
    largest mean absolute deflection in PEAK_WINDOW, averaged across trials.
    Returns None if no usable wake trials.
    """
    if trials_z_wake.shape[0] == 0:
        return None
    mean_per_channel = np.nanmean(trials_z_wake, axis=0)        # (N_COMMON, n_ch)
    mad = np.nanmean(np.abs(mean_per_channel[PEAK_IDX, :]),
                     axis=0)                                     # (n_ch,)
    if not np.any(np.isfinite(mad)):
        return None
    return int(np.nanargmax(mad))


# ─── Subjects, experiments, probes ────────────────────────────────────────
# Cohort comes from code/cohort.py — this script used to carry its own 25-animal list,
# which is how the three stim-time consumers drifted apart in the first place.
from cohort import SUBJECTS, EXPERIMENTS, PROBES   # noqa: E402

VALID_STATES = ["W", "N", "R", "Arousal from N", "Arousal from R"]
WAKE_STATE = "W"

DATA_ROOT = os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3")
# Named for the referencing scheme, not an iteration number. "v2" recorded only that a
# sub-millisecond alignment drift had been fixed relative to some earlier run — a
# changelog entry, not something a reader can interpret. Bipolar vs monopolar vs CAR
# changes what the signal means, so that is what the directory says.
SAVE_DIRECTORY = os.path.join(DATA_ROOT, "disco-per-cl", "psths", "evoked_lfps_bipolar")


# ─── Main extraction loop ─────────────────────────────────────────────────
def main():
    os.makedirs(SAVE_DIRECTORY, exist_ok=True)
    nb = wet.get_sglx_project("discoflow")

    for subject in SUBJECTS:
        for experiment in EXPERIMENTS:
            print(f"\n=== {subject}, {experiment} ===")
            base_path = os.path.join(DATA_ROOT, experiment, subject)

            trial_info_path = os.path.join(base_path, "trial_info.csv")
            if not os.path.exists(trial_info_path):
                print("  No trial_info.csv. Skipping.")
                continue

            # trial_info.csv carries corrected onsets, canonical stimulus names, and the
            # arousal relabelling already applied — each trial appears exactly ONCE.
            #
            # This script previously built its own trial table and, unlike prep_PSTHs,
            # KEPT the arousal trials in the base N/R rows while ALSO appending relabelled
            # copies:
            #     stim_df["state"] = scoring_df["state"]        # arousal rows stay N / R
            #     stim_df = pd.concat([stim_df, arn, arr])      # ...and are added again
            # so every arousal trial was counted twice — inside the N/R average and inside
            # the "Arousal from" average. On Humphrey day2 that put 88 of 221 "NREM" LFP
            # trials (40%) into a state where the stimulus had actually woken the animal,
            # while the spiking side excluded them. The two panels of fig3 were therefore
            # built on different trial sets. Reading trial_info fixes that by construction.
            ti = pd.read_csv(trial_info_path)
            stim_df = ti.rename(columns={"ephys_time": "ephys_time"})[
                ["ephys_time", "stimulus", "state"]
            ].copy()

            for probe in PROBES:
                print(f"  --- {probe} ---")
                process_probe(nb, subject, experiment, probe, base_path, stim_df)


def process_probe(nb, subject, experiment, probe, base_path, stim_df):
    boundaries = get_boundaries(base_path, probe)
    if boundaries is None:
        return

    try:
        lfps = wne_utils.open_lfps(
            project=nb, subject=subject,
            experiment=experiment, probe=probe,
        )
    except Exception as e:
        print(f"    LFP load failed: {e}")
        return

    time_arr = lfps.coords["time"].values
    channels = lfps.coords["channel"].values
    lfp_data = lfps.values
    if hasattr(lfps, "data") and hasattr(lfps.data, "compute"):
        lfp_data = lfps.data.compute()

    native_fs = 1.0 / np.median(np.diff(time_arr[:1000]))
    print(f"    Native LFP fs: {native_fs:.0f} Hz, {lfp_data.shape[1]} channels")

    # Same-column bipolar (stride-2): yields N-2 bipolar channels at consistent
    # 40 um vertical pitch within a column.
    lfp_data = lfp_data[:, 2:] - lfp_data[:, :-2]
    channels_bipolar = channels[:-2]

    # Region assignment
    depths = channels_bipolar * 10
    assigned = [assign_region(d, boundaries) for d in depths]
    region_channels = {}
    for ch_i, struct in enumerate(assigned):
        if struct is not None:
            region_channels.setdefault(struct, []).append(ch_i)

    n_assigned = sum(len(v) for v in region_channels.values())
    n_skipped = sum(1 for s in assigned if s is None)
    print(f"    {n_assigned} channels -> {len(region_channels)} regions  "
          f"({n_skipped} skipped)")
    if not region_channels:
        return

    # ── Collect per-trial, per-channel data ──────────────────────────────
    # Key: (structure, stimulus, state) -> {"channels": [...], "trials": [(N_COMMON, n_ch) arrays]}
    evoked = {}

    for _, row in stim_df.iterrows():
        stim_time = row["ephys_time"]
        stimulus = row["stimulus"]
        state = row["state"]

        if state not in VALID_STATES:
            continue

        start_idx = np.searchsorted(time_arr, stim_time - PRE_TIME)
        end_idx = np.searchsorted(time_arr, stim_time + POST_TIME)
        if start_idx >= len(time_arr) or end_idx > len(time_arr):
            continue

        trial_lfp = lfp_data[start_idx:end_idx, :]
        n_samples = trial_lfp.shape[0]
        if n_samples < 10:
            continue

        # Use actual sample times (fixes sub-ms alignment drift vs. linspace)
        native_time = time_arr[start_idx:end_idx] - stim_time

        for struct, ch_indices in region_channels.items():
            n_ch = len(ch_indices)
            trial_resampled = np.full((N_COMMON, n_ch), np.nan)
            for j, ch_i in enumerate(ch_indices):
                f = interp1d(
                    native_time, trial_lfp[:, ch_i], kind="linear",
                    bounds_error=False, fill_value=np.nan,
                )
                trial_resampled[:, j] = f(COMMON_TIME)

            key = (struct, stimulus, state)
            if key not in evoked:
                evoked[key] = {"channels": list(ch_indices), "trials": []}
            evoked[key]["trials"].append(trial_resampled)

    if not evoked:
        del lfp_data, lfps
        gc.collect()
        return

    # ── Z-score per trial per channel; group by region ───────────────────
    # Per region, we'll need to identify the peak channel using wake trials,
    # so first organize the z-scored trials by region, with state tagging.
    region_state_z = {}  # struct -> stim -> state -> (n_trials, N_COMMON, n_ch)
    region_ch_indices = {}  # struct -> [global ch_indices]

    for (struct, stim, state), data in evoked.items():
        trials_arr = np.stack(data["trials"], axis=0)        # (n_t, N_COMMON, n_ch)
        trials_z = zscore_per_trial_per_channel(trials_arr)
        region_state_z.setdefault(struct, {}) \
                      .setdefault(stim, {})[state] = trials_z
        region_ch_indices[struct] = data["channels"]

    # ── Peak channel selection: per (struct, stim) using wake trials ─────
    peak_lookup = {}  # (struct, stim) -> int (channel index within region, or None)
    for struct, by_stim in region_state_z.items():
        for stim, by_state in by_stim.items():
            wake = by_state.get(WAKE_STATE)
            if wake is None or wake.shape[0] == 0:
                peak_lookup[(struct, stim)] = None
                continue
            peak_lookup[(struct, stim)] = select_peak_channel(wake)

    # ── Build output rows ────────────────────────────────────────────────
    combined_data = []
    for struct, by_stim in region_state_z.items():
        for stim, by_state in by_stim.items():
            peak_ch = peak_lookup.get((struct, stim))
            for state, trials_z in by_state.items():
                # (n_trials, N_COMMON, n_ch)

                # Regional-mean readout: average across channels per trial,
                # then mean and SEM across trials.
                regional_per_trial = np.nanmean(trials_z, axis=2)   # (n_t, N_COMMON)
                mean_regional = np.nanmean(regional_per_trial, axis=0)
                sem_regional = sem(regional_per_trial, axis=0,
                                   nan_policy="omit")

                # Peak-channel readout: extract that channel's z-scored trace,
                # average across trials.
                if peak_ch is not None:
                    peak_per_trial = trials_z[:, :, peak_ch]        # (n_t, N_COMMON)
                    mean_peak = np.nanmean(peak_per_trial, axis=0)
                    sem_peak = sem(peak_per_trial, axis=0,
                                   nan_policy="omit")
                else:
                    mean_peak = np.full(N_COMMON, np.nan)
                    sem_peak = np.full(N_COMMON, np.nan)

                # Emit rows for both readouts
                for i in range(N_COMMON):
                    t_i = round(float(COMMON_TIME[i]), 4)
                    combined_data.append({
                        "structure": struct,
                        "stimulus": stim,
                        "state": state,
                        "time": t_i,
                        "readout": "regional_mean",
                        "zscore_LFP": float(mean_regional[i]),
                        "SEM_LFP": float(sem_regional[i])
                                  if np.isfinite(sem_regional[i]) else np.nan,
                    })
                    combined_data.append({
                        "structure": struct,
                        "stimulus": stim,
                        "state": state,
                        "time": t_i,
                        "readout": "peak_channel",
                        "zscore_LFP": float(mean_peak[i])
                                     if np.isfinite(mean_peak[i]) else np.nan,
                        "SEM_LFP": float(sem_peak[i])
                                  if np.isfinite(sem_peak[i]) else np.nan,
                    })

    if combined_data:
        filename = f"evoked_lfps_{subject}_{experiment}_{probe}.csv"
        filepath = os.path.join(SAVE_DIRECTORY, filename)
        pd.DataFrame(combined_data).to_csv(filepath, index=False)
        n_combos = sum(len(by_state) for by_stim in region_state_z.values()
                       for by_state in by_stim.values())
        print(f"    Saved {filename}  ({n_combos} (struct,stim,state) combos)")

    del lfp_data, lfps, evoked, region_state_z
    gc.collect()


if __name__ == "__main__":
    main()
    print(f"\nDone. Common {FS_COMMON} Hz grid ({N_COMMON} time points).")
    print(f"Output dir: {SAVE_DIRECTORY}")