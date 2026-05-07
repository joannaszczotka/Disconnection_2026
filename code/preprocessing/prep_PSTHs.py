# -*- coding: utf-8 -*-
"""
Compute stimulus-locked PETHs per cluster: -1 to +1s, 5ms bins.

Smoothing: single causal half-Gaussian, σ = 25 ms (Steinmetz 2019 analysis pipeline).
No edge normalization (1s pre-stimulus buffer is >>3σ warm-up).

Histology: interval-based assignment from _boundaries.csv (lo/hi),
falls back to _scaled.csv → auto-generated boundaries if no _boundaries.csv exists.

Outputs per probe:
  *_perCL_avg.csv   — trial-averaged: fr_hz, fr_bs, fr_norm per state×stimulus×cluster×time
  *_perCL_kr.csv    — per-trial: smoothed Hz per trial×cluster×time
"""

import os, gc, re
import numpy as np
import pandas as pd
import xarray as xr

import wisc_ecephys_tools as wet
from ecephys.wne.sglx.utils import load_singleprobe_sorting

import scipy.signal as spsig
try:
    from scipy.signal import gaussian as _gauss
except ImportError:
    from scipy.signal.windows import gaussian as _gauss
spsig.gaussian = _gauss
from brainbox.singlecell import calculate_peths


# ===================== CONFIG =====================
DATA_ROOT  = '/Volumes/npx_nfs/shared_s3'
OUTPUT_DIR = '/Volumes/npx_nfs/shared_s3/disco-per-cl/psths'

#"ANPIX28-Francis", "ANPIX29-Madoc", "ANPIX30-Krapotkin", "ANPIX33-Arvid", "ANPIX34-Joker", "ANPIX35-Lucius", 

SUBJECTS = [
    "ANPIX36-Russell", "ANPIX37-Humphrey",
    "ANPIX38-Marcus", "ANPIX39-Roland", "ANPIX40-Bruce",
    "ANPIX41-Pipsqueak", "ANPIX42-Jabba", "ANPIX43-Cerebellino",
    "ANPIX44-Bert", "ANPIX45-Ernie", "ANPIX46-Goudacris",
    "ANPIX47-Wilson", "ANPIX48-Theo", "ANPIX49-Rambo",
    "ANPIX50-Zizou", "ANPIX51-Cilian", "ANPIX52-Curry",
    "ANPIX53-Ultimo",
]
EXPERIMENTS = ["discoflow-day1", "discoflow-day2", "discoflow-day3"]
PROBES = ['imec0', 'imec1', 'imec2', 'imec3', 'imec4', 'imec5']

ALLOWED_STATES = ['W', 'D', 'N', 'R', 'IS', 'Arousal from N', 'Arousal from R']

# Cortex bases for region_base simplification
# Subcortical labels pass through unchanged
CORTEX_BASES = ["VISp", "VISpm", "VISa", "VISam", "VISl",
                "SSp", "SSs", "MOp", "MOs", "AUD", "ACA", "RSP"]

PETH_PRE  = 1.1     # compute 1.1s before stim (extra 100ms for causal smooth warm-up)
PETH_POST = 1.0     # seconds after stimulus
SAVE_PRE  = 1.0     # trim to -1.0s when saving (warm-up discarded)
BIN_SIZE  = 0.005   # 5 ms bins

# Single causal smooth (Steinmetz analysis pipeline)
KR_SIG = 0.025      # σ = 25 ms

# Baseline for normalization (on trial-averaged trace)
BASE_WIN    = (-0.200, 0.000)   # 200 ms pre-stimulus
BASE_OFFSET = 0.5              # +0.5 Hz floor for normalization
# ==================================================


# ── String cleanup in case of sneaky trailing spaces ──

def strip_df_strings(df):
    """Strip whitespace from all string/object columns and column names."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)
    return df


# ── Region base simplification (cortex only) ──

def extract_region_base(region):
    """Simplify cortical labels: strip layers, subregions, suffixes.
    Subcortical labels pass through unchanged.
    
    Examples:
        VISp2/3      → VISp
        SSp-bfd      → SSp
        VISp_supra   → VISp
        MRN          → MRN  (subcortical, unchanged)
        SCdg         → SCdg (subcortical, unchanged)
    """
    if not isinstance(region, str):
        return None
    region = region.strip()
    # Take first part before dash: SSp-bfd → SSp
    base = region.split("-")[0].strip()
    # Strip _infra/_supra suffix
    base = re.sub(r'_(infra|supra)$', '', base)
    # Strip trailing layer digits: VISp2/3 → VISp, ACA6a → ACA
    base = re.sub(r'\d+[/\da-z]*$', '', base)
    # Check against known cortex bases
    if base in CORTEX_BASES:
        return base
    for cb in sorted(CORTEX_BASES, key=len, reverse=True):
        if base.startswith(cb):
            return cb
    # Subcortical: return cleaned string as-is
    return base


# ── Histology: interval-based assignment ──

def load_boundaries(bounds_csv):
    """Load _boundaries.csv with lo/hi columns."""
    return strip_df_strings(pd.read_csv(bounds_csv))


def load_scaled_as_boundaries(scaled_csv):
    """Fallback: convert _scaled.csv into lo/hi intervals."""
    H = pd.read_csv(scaled_csv)
    if not {'scaled_depth', 'labels'}.issubset(H.columns):
        cols = list(H.columns)
        if len(cols) >= 2:
            H = H.rename(columns={cols[0]: 'labels', cols[1]: 'scaled_depth'})
    H = H[['scaled_depth', 'labels']].dropna().copy()
    H = H.sort_values('scaled_depth').reset_index(drop=True)

    intervals = []
    prev_label = None
    for _, row in H.iterrows():
        if row['labels'] != prev_label:
            if intervals:
                intervals[-1]['hi'] = row['scaled_depth']
            intervals.append({'label': row['labels'], 'lo': row['scaled_depth']})
            prev_label = row['labels']
    intervals[-1]['hi'] = H['scaled_depth'].max() + 10
    return pd.DataFrame(intervals)


def assign_region(depth, boundaries):
    """Assign a single depth to a region via interval containment."""
    for _, iv in boundaries.iterrows():
        if iv['lo'] <= depth < iv['hi']:
            return iv['label']
    # Clamp to edges
    if depth < boundaries['lo'].iloc[0]:
        return boundaries['label'].iloc[0]
    return boundaries['label'].iloc[-1]


def build_histology_series(siksa, boundaries):
    """Map cluster_id → histology label and region_base using interval boundaries.
    Returns (hist_series, region_base_series) indexed by cluster_id.
    """
    props = siksa.properties[['cluster_id', 'depth']].copy()
    props['histology'] = props['depth'].apply(lambda d: assign_region(d, boundaries))
    props['region_base'] = props['histology'].apply(extract_region_base)
    props = props.set_index('cluster_id')
    return props['histology'], props['region_base']


# ── Causal half-Gaussian kernel (no edge normalization) ──

def causal_half_gaussian_kernel(sigma_s, bin_s, cutoff=5.0):
    sigma_bins = sigma_s / bin_s
    K = int(np.ceil(cutoff * sigma_bins))
    k = np.arange(0, K + 1, dtype=float)
    ker = np.exp(-0.5 * (k / sigma_bins) ** 2)
    ker /= ker.sum()
    return ker


def causal_smooth_rows(arr, ker):
    """Causal convolution along time axis. No edge normalization.
    arr: (N, T), ker: 1D causal kernel (sum=1).
    """
    N, T = arr.shape
    out = np.empty_like(arr, dtype=float)
    for i in range(N):
        out[i] = np.convolve(arr[i], ker, mode='full')[:T]
    return out


# ── Main ──

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    s3 = wet.get_sglx_project("shared")
    KER = causal_half_gaussian_kernel(KR_SIG, BIN_SIZE)

    for subject in SUBJECTS:
        for experiment in EXPERIMENTS:
            exp_root = os.path.join(DATA_ROOT, experiment, subject)
            scoring_path = os.path.join(exp_root, 'sscoring.csv')
            stim_path = os.path.join(exp_root, 'ephys_stimulus_times.csv')

            if not (os.path.exists(scoring_path) and os.path.exists(stim_path)):
                print(f"[skip] missing scoring/stimulus: {subject}/{experiment}")
                continue

            # ── Build trials table ──
            scoring = strip_df_strings(pd.read_csv(scoring_path))
            stimuli = strip_df_strings(pd.read_csv(stim_path))
            trials_raw = pd.concat([stimuli, scoring], axis=1)

            # Arousal split
            ar = trials_raw[trials_raw.get('arousal', 'N') == 'Y']
            afn = ar[ar['state'] == 'N'].copy(); afn['state'] = 'Arousal from N'
            afr = ar[ar['state'] == 'R'].copy(); afr['state'] = 'Arousal from R'
            base = trials_raw[trials_raw.get('arousal', 'N') != 'Y'].copy()
            trials = pd.concat([base, afn, afr], ignore_index=True)
            trials = trials[trials['state'].isin(ALLOWED_STATES)].reset_index(drop=True)

            for probe in PROBES:
                # ── Resolve histology file ──
                bounds_csv = os.path.join(exp_root, f'{probe}_boundaries.csv')
                scaled_csv = os.path.join(exp_root, f'{probe}_scaled.csv')

                if os.path.exists(bounds_csv):
                    boundaries = load_boundaries(bounds_csv)
                elif os.path.exists(scaled_csv):
                    boundaries = load_scaled_as_boundaries(scaled_csv)
                    print(f"[warn] no _boundaries.csv, auto-generated: "
                          f"{subject}/{experiment}/{probe}")
                else:
                    continue

                try:
                    # ── Load sorting ──
                    sglx_subject = wet.get_sglx_subject(subject)
                    siksa = load_singleprobe_sorting(
                        sglxSortingProject=s3, sglxSubject=sglx_subject,
                        experiment=experiment, probe=probe,
                        alias="full", sorting="sorting", postprocessing="postpro",
                        wneAnatomyProject=s3, allow_no_sync_file=True,
                    )
                    siksa = siksa.refine_clusters(
                        {"quality": {"good"}, "firing_rate": (0.05, float("inf"))},
                        include_nans=True,
                    )

                    vec = siksa.get_spike_vector(return_times=True)
                    spike_times = vec[0]
                    spike_clusters = vec[2][vec[1]]
                    cluster_ids = pd.unique(spike_clusters)

                    if len(cluster_ids) == 0:
                        print(f"[skip] no clusters: {subject}/{experiment}/{probe}")
                        continue

                    # ── Histology + depth ──
                    hist_series, region_base_series = build_histology_series(siksa, boundaries)
                    depth_series = siksa.properties.set_index('cluster_id')['depth']

                    # ── PETHs: -1 to +1s, 5ms bins, raw counts ──
                    peths, binned_counts = calculate_peths(
                        spike_times=spike_times,
                        spike_clusters=spike_clusters,
                        cluster_ids=cluster_ids,
                        align_times=trials['ephys_time'].values,
                        pre_time=PETH_PRE,
                        post_time=PETH_POST,
                        bin_size=BIN_SIZE,
                        smoothing=0,
                        return_fr=False,
                    )
                    binned_hz = binned_counts / BIN_SIZE
                    bin_time = peths.tscale
                    n_trials, n_clusters, n_bins = binned_hz.shape

                    # ── Single causal smooth, σ=25ms, per trial ──
                    X_sm = causal_smooth_rows(
                        binned_hz.reshape(-1, n_bins), KER
                    ).reshape(binned_hz.shape)

                    # ── Trim warm-up: discard bins before -SAVE_PRE ──
                    keep_bins = bin_time >= -SAVE_PRE
                    X_sm = X_sm[:, :, keep_bins]
                    bin_time = bin_time[keep_bins]
                    n_bins = bin_time.shape[0]

                    del binned_counts, binned_hz
                    gc.collect()

                    # ──────────────────────────────────────────────
                    # OUTPUT 1: Per-trial KR file (smoothed Hz)
                    # ──────────────────────────────────────────────
                    da_kr = xr.DataArray(
                        data=X_sm,
                        dims=['trial_time', 'cluster_ids', 'bin_time'],
                        coords={
                            'trial_time': trials['ephys_time'].values,
                            'cluster_ids': peths.cscale,
                            'bin_time': bin_time,
                            'state': ('trial_time', trials['state'].values),
                            'stimulus': ('trial_time', trials['stimulus'].values),
                            'subject': ('trial_time', [subject] * n_trials),
                            'probe': ('trial_time', [probe] * n_trials),
                            'experiment': ('trial_time', [experiment] * n_trials),
                        },
                    )
                    df_kr = da_kr.to_dataframe(name='fr_hz').reset_index()
                    df_kr['depth'] = df_kr['cluster_ids'].map(depth_series)
                    df_kr['histology'] = df_kr['cluster_ids'].map(hist_series)
                    df_kr['region_base'] = df_kr['cluster_ids'].map(region_base_series)
                    df_kr['subject_expt_probe'] = f"{subject}_{experiment}_{probe}"

                    out_kr = os.path.join(
                        OUTPUT_DIR,
                        f"{subject}_{experiment}_{probe}_perCL_kr.csv",
                    )
                    df_kr.to_csv(out_kr, index=False)
                    print(f"[kr] {out_kr}")

                    del df_kr, da_kr
                    gc.collect()

                    # ──────────────────────────────────────────────
                    # OUTPUT 2: Trial-averaged AVG file
                    # ──────────────────────────────────────────────
                    da_sm = xr.DataArray(
                        data=X_sm,
                        dims=['trial_time', 'cluster_ids', 'bin_time'],
                        coords={
                            'trial_time': trials['ephys_time'].values,
                            'cluster_ids': peths.cscale,
                            'bin_time': bin_time,
                            'state': ('trial_time', trials['state'].values),
                            'stimulus': ('trial_time', trials['stimulus'].values),
                        },
                    )
                    df_sm = da_sm.to_dataframe(name='fr_hz').reset_index()

                    # Average across trials: state × stimulus × cluster × time
                    avg = (df_sm
                           .groupby(['state', 'stimulus', 'cluster_ids', 'bin_time'],
                                    as_index=False)['fr_hz']
                           .mean())

                    # Baseline: mean fr_hz in [-200, 0) ms per state×cluster
                    # Pooled across stimuli (pre-stim rate shouldn't depend on stim identity)
                    bl_df = df_sm[
                        (df_sm['bin_time'] >= BASE_WIN[0]) &
                        (df_sm['bin_time'] < BASE_WIN[1])
                    ]
                    baseline = (bl_df
                                .groupby(['state', 'cluster_ids'],
                                         as_index=False)['fr_hz']
                                .mean()
                                .rename(columns={'fr_hz': 'baseline_hz'}))

                    avg = avg.merge(baseline,
                                    on=['state', 'cluster_ids'],
                                    how='left')

                    # Baseline-subtracted and normalized
                    avg['fr_bs'] = avg['fr_hz'] - avg['baseline_hz']
                    avg['fr_norm'] = avg['fr_bs'] / (avg['baseline_hz'] + BASE_OFFSET)

                    # Attach metadata
                    avg['subject'] = subject
                    avg['experiment'] = experiment
                    avg['probe'] = probe
                    avg['depth'] = avg['cluster_ids'].map(depth_series)
                    avg['histology'] = avg['cluster_ids'].map(hist_series)
                    avg['region_base'] = avg['cluster_ids'].map(region_base_series)
                    avg['subject_expt_probe'] = f"{subject}_{experiment}_{probe}"

                    out_avg = os.path.join(
                        OUTPUT_DIR,
                        f"{subject}_{experiment}_{probe}_perCL_avg.csv",
                    )
                    avg.to_csv(out_avg, index=False)
                    print(f"[avg] {out_avg}")

                    del X_sm, df_sm, da_sm, avg
                    gc.collect()

                except Exception as e:
                    print(f"[error] {subject}/{experiment}/{probe}: {e}")
                    import traceback; traceback.print_exc()
                    continue