# -*- coding: utf-8 -*-
"""
Compute stimulus-locked PETHs per cluster: -1 to +1s, 5ms bins.

Smoothing: single causal half-Gaussian, σ = 25 ms (Steinmetz 2019 analysis pipeline).
No edge normalization (1s pre-stimulus buffer is >>3σ warm-up).

Histology: interval-based assignment from _boundaries.csv (lo/hi),
falls back to _scaled.csv → auto-generated boundaries if no _boundaries.csv exists.

Trials come from trial_info.csv (built by build_trial_table.py), NOT from sscoring.csv +
ephys_stimulus_times.csv. That merge is subtle enough to have gone wrong in several
sessions — spurious detections, streams pasted out of step, one file 24 minutes off — so
it lives in exactly one place now and this script just consumes the result.

Outputs per probe (parquet, zstd):
  *_perCL_trials.parquet — per trial x cluster x bin: spike_count (RAW) + fr_hz (smoothed)
  *_perCL_avg.parquet    — trial-averaged per state x stimulus x cluster x bin:
                           fr_hz, fr_raw_hz, fr_bs, fr_norm

Both raw and smoothed are kept. Smoothing is a one-way door — raw -> smoothed is a
convolution you can redo in seconds, smoothed -> raw is impossible — so storing only the
smoothed trace would bake the sigma=25 ms causal kernel permanently into the data and make
any kernel-sensitivity question cost a full rerun. calculate_peths already returns the raw
counts; they used to be discarded three lines later.
"""

import os, gc, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # put code/ on sys.path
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
DATA_ROOT  = os.environ.get('DISCOFLOW_DATA_ROOT', '/Volumes/npx_nfs/shared_s3')
OUTPUT_DIR = os.environ.get('DISCOFLOW_PSTH_OUT',
                            f'{DATA_ROOT}/disco-per-cl/psths')

# Restrict a smoke test without editing the file:
#   DISCO_MAX_PROBES=2 python prep_PSTHs.py
MAX_PROBES = int(os.environ.get('DISCO_MAX_PROBES', '0')) or None

# Curation labels rebuilt from the published output for probes whose curation was lost
# (ANPIX27-Julius, all 6 probes — his cluster_info.tsv `group` column is entirely NaN).
# Applied to the sorting IN MEMORY; the raw data tree is never written to.
#
# This directory is LOCAL ONLY and deliberately not tracked in git — it is derived data,
# regenerable at any time with:
#     python code/qc/reconstruct_julius_curation.py
# That script carries the full provenance and the honest limitations of the reconstruction.
# If it is missing, restore_quality_if_missing() raises rather than silently analysing
# every cluster.
RECON_CURATION = Path(__file__).resolve().parents[1] / "reconstructed_curation"

from cohort import SUBJECTS, EXPERIMENTS, PROBES, ALLOWED_STATES   # noqa: E402

# Narrow a run without editing this file (comma-separated):
#   DISCO_SUBJECTS=ANPIX37-Humphrey DISCO_EXPERIMENTS=discoflow-day2 DISCO_MAX_PROBES=1
if os.environ.get('DISCO_SUBJECTS'):
    SUBJECTS = [x.strip() for x in os.environ['DISCO_SUBJECTS'].split(',') if x.strip()]
if os.environ.get('DISCO_EXPERIMENTS'):
    EXPERIMENTS = [x.strip() for x in os.environ['DISCO_EXPERIMENTS'].split(',') if x.strip()]

# Cortex bases for region_base simplification
# Subcortical labels pass through unchanged
CORTEX_BASES = ["VISp", "VISpm", "VISa", "VISam", "VISl",
                "SSp", "SSs", "MOp", "MOs", "ACA", "RSP"]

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


# ── Cluster curation ──

def restore_quality_if_missing(si_obj, subject, experiment, probe):
    """Repair an all-NaN `quality` property from the reconstructed labels, then verify.

    `refine_clusters(..., include_nans=True)` filters a property only where it has a valid
    value, so an all-NaN `quality` column turns {"quality": {"good"}} into "keep every
    cluster" — silently. That is how a rerun produced 342 clusters for Julius imec0 against
    the published 54, with nothing but a numpy FutureWarning to show for it.

    So: if a reconstructed label file exists for this probe, apply it; then refuse to
    continue if `quality` is still entirely NaN. Better to stop than to quietly analyse
    six times too many neurons.
    """
    q = si_obj.get_property("quality") if "quality" in si_obj.get_property_keys() else None
    if q is None:
        raise RuntimeError(f"{subject}/{experiment}/{probe}: no `quality` property at all")

    if pd.isna(q).all():
        f = RECON_CURATION / f"{subject}_{experiment}_{probe}_cluster_group.tsv"
        if f.exists():
            labels = pd.read_csv(f, sep="\t").set_index("cluster_id")["group"]
            ids = si_obj.get_unit_ids()
            missing = set(ids) - set(labels.index)
            if missing:
                raise RuntimeError(f"{subject}/{experiment}/{probe}: reconstructed curation "
                                   f"is missing {len(missing)} of {len(ids)} clusters; the "
                                   f"absent ones would come back as NaN and be kept")
            si_obj.set_property("quality", labels.reindex(ids).to_numpy())
            n_good = int((labels.reindex(ids) == "good").sum())
            print(f"[curation] {subject}/{experiment}/{probe}: quality was all-NaN, "
                  f"restored {len(ids)} labels from reconstructed file ({n_good} good)")
            q = si_obj.get_property("quality")
        else:
            raise RuntimeError(
                f"{subject}/{experiment}/{probe}: `quality` is 100% NaN and no reconstructed "
                f"curation exists. include_nans=True would keep EVERY cluster. Refusing — "
                f"restore cluster_group.tsv or add a reconstruction.")

    if pd.isna(q).all():
        raise RuntimeError(f"{subject}/{experiment}/{probe}: `quality` still all-NaN")
    return si_obj


# ── Output dtypes ──

def shrink(df):
    """Cast to compact dtypes before writing parquet.

    These frames are long-format: every row repeats the subject, experiment, probe and the
    35-character subject_expt_probe as text. As CSV that made the per-trial files 1.32 TB
    in total; as categorical parquet the same content is a couple of GB, and every
    downstream reader stops paying to parse text.
    """
    df = df.copy()
    for c in ('state', 'stimulus', 'subject', 'probe', 'experiment',
              'histology', 'region_base', 'subject_expt_probe'):
        if c in df:
            df[c] = df[c].astype('category')
    # Floats stay float64. float32 saved only ~13% after zstd (the categoricals and
    # columnar layout do the real work, 346 MB -> 24 MB) and it makes bin_time stop
    # landing on the nominal grid: -0.195 becomes -0.1949999928, so a downstream
    # `bin_time == -0.195` silently matches nothing. Not worth 13%.
    # Integer columns are exact, so those casts are free.
    for c, t in (('cluster_ids', 'int32'), ('trial_idx', 'int32'), ('arousal', 'int8')):
        if c in df:
            df[c] = df[c].astype(t)
    return df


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
    t_start = time.time()
    # Four bare `continue`s and a broad `except` used to mean this script always exited 0,
    # so a 175-of-179 run was indistinguishable from a complete one.
    written, skipped, errors, no_probe = [], [], [], []

    for subject in SUBJECTS:
        for experiment in EXPERIMENTS:
            exp_root = os.path.join(DATA_ROOT, experiment, subject)
            trial_info_path = os.path.join(exp_root, 'trial_info.csv')

            if not os.path.exists(trial_info_path):
                print(f"[skip] no trial_info.csv: {subject}/{experiment}")
                skipped.append((subject, experiment, 'no trial_info.csv'))
                continue

            # trial_info.csv already carries corrected onsets, canonical stimulus names,
            # the arousal relabelling, and spurious detections removed. Nothing to merge.
            trials = strip_df_strings(pd.read_csv(trial_info_path))
            trials = trials[trials['state'].isin(ALLOWED_STATES)].reset_index(drop=True)
            if trials.empty:
                print(f"[skip] no usable trials: {subject}/{experiment}")
                skipped.append((subject, experiment, 'no trials in ALLOWED_STATES'))
                continue

            for probe in (PROBES[:MAX_PROBES] if MAX_PROBES else PROBES):
                # ── Resolve histology file ──
                # _boundaries.csv is the only accepted histology source: it was used for
                # 179 of the 182 published probes and the old _scaled.csv fallback fired
                # zero times, so it has been removed rather than left as a silent path to
                # a differently-derived region assignment.
                bounds_csv = os.path.join(exp_root, f'{probe}_boundaries.csv')
                if not os.path.exists(bounds_csv):
                    no_probe.append((subject, experiment, probe))   # probe not implanted
                    continue
                boundaries = load_boundaries(bounds_csv)

                try:
                    # ── Load sorting ──
                    sglx_subject = wet.get_sglx_subject(subject)
                    siksa = load_singleprobe_sorting(
                        sglxSortingProject=s3, sglxSubject=sglx_subject,
                        experiment=experiment, probe=probe,
                        alias="full", sorting="sorting", postprocessing="postpro",
                        wneAnatomyProject=s3, allow_no_sync_file=True,
                    )
                    restore_quality_if_missing(siksa.si_obj, subject, experiment, probe)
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
                    if n_trials != len(trials):
                        raise RuntimeError(f"PETH returned {n_trials} trials for "
                                           f"{len(trials)} align times")

                    # ── Single causal smooth, σ=25ms, per trial ──
                    X_sm = causal_smooth_rows(
                        binned_hz.reshape(-1, n_bins), KER
                    ).reshape(binned_hz.shape)

                    # ── Trim warm-up: discard bins before -SAVE_PRE ──
                    keep_bins = bin_time >= -SAVE_PRE
                    X_sm = X_sm[:, :, keep_bins]
                    # RAW counts on the same grid — uint16 is ample for 5 ms bins and
                    # compresses to almost nothing next to the smoothed floats.
                    X_raw = binned_counts[:, :, keep_bins].astype('uint16')
                    bin_time = bin_time[keep_bins]
                    n_bins = bin_time.shape[0]

                    del binned_counts, binned_hz
                    gc.collect()

                    # ──────────────────────────────────────────────
                    # OUTPUT 1: Per-trial KR file (smoothed Hz)
                    # ──────────────────────────────────────────────
                    # One Dataset for both variables so the two arrays cannot fall out of
                    # register when flattened (they share dims and coords by construction).
                    DIMS = ['trial_time', 'cluster_ids', 'bin_time']
                    ds_tr = xr.Dataset(
                        data_vars={'fr_hz': (DIMS, X_sm), 'spike_count': (DIMS, X_raw)},
                        coords={
                            'trial_time': trials['ephys_time'].values,
                            'cluster_ids': peths.cscale,
                            'bin_time': bin_time,
                            'trial_idx': ('trial_time', trials['trial_idx'].values),
                            'state': ('trial_time', trials['state'].values),
                            'stimulus': ('trial_time', trials['stimulus'].values),
                            'arousal': ('trial_time', trials['arousal'].values),
                            'subject': ('trial_time', [subject] * n_trials),
                            'probe': ('trial_time', [probe] * n_trials),
                            'experiment': ('trial_time', [experiment] * n_trials),
                        },
                    )
                    df_tr = ds_tr.to_dataframe().reset_index()
                    df_tr['depth'] = df_tr['cluster_ids'].map(depth_series)
                    df_tr['histology'] = df_tr['cluster_ids'].map(hist_series)
                    df_tr['region_base'] = df_tr['cluster_ids'].map(region_base_series)
                    df_tr['subject_expt_probe'] = f"{subject}_{experiment}_{probe}"
                    df_tr = shrink(df_tr)

                    out_tr = os.path.join(
                        OUTPUT_DIR,
                        f"{subject}_{experiment}_{probe}_perCL_trials.parquet",
                    )
                    df_tr.to_parquet(out_tr, compression='zstd', index=False)
                    print(f"[trials] {out_tr}  ({len(df_tr):,} rows, "
                          f"{os.path.getsize(out_tr)/1e6:.1f} MB)")
                    written.append((subject, experiment, probe, len(df_tr)))

                    # ──────────────────────────────────────────────
                    # OUTPUT 2: Trial-averaged AVG file
                    # ──────────────────────────────────────────────
                    # Reuse df_tr rather than rebuilding the same frame a second time.
                    # observed=True is REQUIRED: shrink() makes state/stimulus categorical,
                    # and a categorical grouper otherwise emits the full cartesian product,
                    # injecting empty state x stimulus rows that never occurred.
                    df_sm = df_tr[['state', 'stimulus', 'cluster_ids', 'bin_time',
                                   'fr_hz', 'spike_count']]

                    avg = (df_sm
                           .groupby(['state', 'stimulus', 'cluster_ids', 'bin_time'],
                                    as_index=False, observed=True)
                           .agg(fr_hz=('fr_hz', 'mean'),
                                spike_count=('spike_count', 'mean')))
                    # Trial-mean UNSMOOTHED rate, alongside the smoothed one.
                    avg['fr_raw_hz'] = avg.pop('spike_count') / BIN_SIZE

                    # Baseline: mean fr_hz in [-200, 0) ms per state×cluster
                    # Pooled across stimuli (pre-stim rate shouldn't depend on stim identity)
                    bl_df = df_sm[
                        (df_sm['bin_time'] >= BASE_WIN[0]) &
                        (df_sm['bin_time'] < BASE_WIN[1])
                    ]
                    baseline = (bl_df
                                .groupby(['state', 'cluster_ids'],
                                         as_index=False, observed=True)['fr_hz']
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
                        f"{subject}_{experiment}_{probe}_perCL_avg.parquet",
                    )
                    shrink(avg).to_parquet(out_avg, compression='zstd', index=False)
                    print(f"[avg] {out_avg}  ({len(avg):,} rows)")

                    del X_sm, X_raw, df_tr, df_sm, ds_tr, avg
                    gc.collect()

                except Exception as e:
                    print(f"[error] {subject}/{experiment}/{probe}: {e}")
                    import traceback; traceback.print_exc()
                    errors.append((subject, experiment, probe, repr(e)))
                    continue

    # ── Run manifest ──────────────────────────────────────────────────────────
    # MERGE, never overwrite. This script is routinely run one subject at a time
    # (DISCO_SUBJECTS=...), and a plain to_csv would replace the whole inventory with just
    # that subject's rows. A run that writes nothing at all — e.g. a bad DISCO_SUBJECTS —
    # would empty it entirely, which is exactly what happened on 2026-09-17.
    COLS = ['subject', 'experiment', 'probe', 'n_rows']
    man = pd.DataFrame(written, columns=COLS)
    man_path = os.path.join(OUTPUT_DIR, 'prep_PSTHs_manifest.csv')
    if os.path.exists(man_path):
        prev = pd.read_csv(man_path)
        if not set(COLS) <= set(prev.columns):
            raise ValueError(f"{man_path} has unexpected columns {list(prev.columns)}; "
                             "refusing to overwrite it")
        if len(man):
            key = ['subject', 'experiment', 'probe']
            prev = prev.merge(man[key], on=key, how='left', indicator=True)
            prev = prev[prev._merge == 'left_only'].drop(columns='_merge')
        man = pd.concat([prev, man], ignore_index=True)
    man = man.sort_values(COLS[:3]).reset_index(drop=True)
    man.to_csv(man_path, index=False)

    print("\n" + "=" * 70)
    print(f"probes written : {len(written)}")
    print(f"probes errored : {len(errors)}")
    print(f"sessions skipped: {len(skipped)}")
    print(f"probes absent  : {len(no_probe)}  (not implanted — expected)")
    print(f"elapsed        : {(time.time() - t_start) / 60:.1f} min")
    print(f"manifest       : {man_path}")
    for subj, exp, why in skipped:
        print(f"  [skipped] {subj}/{exp}: {why}")
    for subj, exp, prb, err in errors:
        print(f"  [ERROR] {subj}/{exp}/{prb}: {err}")
    print("=" * 70)

    if errors or not written:
        sys.exit(1)