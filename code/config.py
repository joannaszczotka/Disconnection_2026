"""Variant-aware path resolution for the Disconnection pipeline.

Selected by the DISCO_VARIANT env var (default "main" = the published behaviour):
  main    — exclude arousal trials, both days      (submitted paper; paths == originals)
  arousal — include stimulus-evoked arousal trials
  day1    — restrict to discoflow-day1 sessions (with sleep deprivation)
  day2    — restrict to discoflow-day2 sessions (no sleep deprivation)

Every figure/table/preprocessing script imports PROCESSED / R_STATS / FIG_DIR / TAB_DIR
from here instead of hardcoding REPO_ROOT/"data"/... . For "main" these resolve to the
exact original locations, so main output is unchanged by construction.

psth_cache is variant-INVARIANT (it already holds all states incl. "Arousal from N/R"
and both days), so it is always the shared copy — never duplicated per variant. Day/
arousal selection is applied downstream via TRIAL_FILTER, not by copying the cache.

It is COHORT-invariant for the same reason: the cache holds every probe of the 31-animal
revision cohort, and build_psth_cache does no cross-probe computation, so the rows of a
published probe are identical whether or not the added animals are present. Cohort is a
read-time filter (config.select_cohort / DISCO_COHORT), never a second cache. Verified:
the input signature over the published 179 files reproduces the hash of the cache the
paper was built from, and data/processed/psth_cache_published179_frozen keeps a
byte-identical copy of that cache as the comparison baseline.

Usage in a script (one-time shim):
    import sys; from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # put code/ on path
    from config import PROCESSED, R_STATS, FIG_DIR, PSTH_CACHE, TRIAL_FILTER
"""
import os
from pathlib import Path

VARIANT = os.environ.get("DISCO_VARIANT", "main")
_VALID = {"main", "arousal", "day1", "day2", "off0600"}
if VARIANT not in _VALID:
    raise ValueError(f"DISCO_VARIANT={VARIANT!r} invalid; expected one of {sorted(_VALID)}")

# A SECOND, ORTHOGONAL axis (like DISCO_COHORT): which per-probe PSTH tree to read.
#   raw     psths/                — exactly as published, artifact present
#   masked  psths_post_artifact/  — the solenoid-offset transient masked out of the
#                                   solenoid-driven stimuli (click / puff / fast_isi_click);
#                                   flash is LED-driven and is left alone
# Orthogonal to DISCO_VARIANT on purpose: folding it in would need arousal_masked,
# day1_masked ... Outputs get a subfolder so raw and driven cannot overwrite each other.
# DEFAULT IS `masked` (2026-12-03). Every figure and table in the paper is the masked
# build, and the raw arm is incomplete -- the raw r_stats tree is missing the inputs for
# tables S4, S5, S6, S10 and fig. S19, so a bare run used to land in a build that cannot
# produce five of the paper's outputs. `raw` remains selectable for comparison.
# Unaffected: prep_PSTHs.py and mask_offset_artifact.py, which build the raw tree and do
# not read this setting at all, so the bootstrap order is unchanged.
ARTIFACT = os.environ.get("DISCO_ARTIFACT", "masked")
_VALID_ARTIFACT = {"raw", "masked"}
if ARTIFACT not in _VALID_ARTIFACT:
    raise ValueError(f"DISCO_ARTIFACT={ARTIFACT!r} invalid; expected one of {sorted(_VALID_ARTIFACT)}")

REPO = Path(__file__).resolve().parents[1]                 # code/ -> repo root

# ONE shared superset for ALL variants: data/processed holds every row (all states incl.
# arousal + both days), with an `arousal` flag. A variant is a FILTERED VIEW at read time
# (config.select_trials) — never a copy. So PROCESSED / PSTH_CACHE are always shared.
SHARED_PROCESSED = REPO / "data" / "processed"
PROCESSED  = SHARED_PROCESSED
PSTH_CACHE = SHARED_PROCESSED / "psth_cache"

# The per-probe PSTH tree. Every script reading *_perCL_trials/avg.parquet takes it from
# here rather than hardcoding a path, so DISCO_ARTIFACT switches the whole chain at once.
#
# In the "driven" tree fr_hz is NaN in the artifact bins (197.5-217.5 ms on click / puff /
# fast_isi_click) and re-smoothed beyond them. Any mean over a window containing those
# bins MUST be nan-aware: bare np.mean / ndarray.mean / .std return NaN for the whole
# window. pandas .mean() and np.nanmean are fine. See mask_offset_artifact.py.
_DATA_ROOT  = Path(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3"))
_PER_CL     = _DATA_ROOT / "disco-per-cl"
PSTH_DIR    = _PER_CL / ("psths" if ARTIFACT == "raw" else "psths_post_artifact")

# Sibling products live ONLY under psths/ and are NOT duplicated in the corrected tree:
# unified_responder_lookup.parquet, fsi_clusters.json, cosine_hybrid/, evoked_lfps_bipolar/,
# and whatever build_population_classes writes back. Read those from PSTH_SIBLINGS.
# Reading them from PSTH_DIR silently breaks under DISCO_ARTIFACT=driven.
PSTH_SIBLINGS = _PER_CL / "psths"

# Only OUTPUTS are genuinely per-variant (model fits, figures, tables) -> a <variant>
# subfolder under each existing output dir. No parallel data/variants/ tree.
if VARIANT == "main":
    R_STATS = REPO / "data" / "r_stats"
    FIG_DIR = REPO / "figures"
    TAB_DIR = REPO / "tables"
else:
    R_STATS = REPO / "data" / "r_stats" / VARIANT
    FIG_DIR = REPO / "figures" / VARIANT
    TAB_DIR = REPO / "tables" / VARIANT

# Where the revision-only producers write (build_psth_cache_flat, build_activation_events,
# build_prestim_activity, build_brainstem_baseline_fr). Untracked scratch tree, but it
# still must not be overwritten by a masked rerun.
# IN THE REPO, so a clone can reach it: 13 figure scripts read this, and while it lived
# in a sibling `revision/outputs` directory none of them could run from the data release.
# DISCO_REVISION_OUT points it back at a scratch tree for producers that write large
# intermediates not meant for the deposit.
SHARED_REVISION_OUT = Path(os.environ.get("DISCO_REVISION_OUT",
                                          REPO / "data" / "revision_outputs"))
REVISION_OUT = SHARED_REVISION_OUT

# Artifact-INVARIANT products stay shared and use SHARED_PROCESSED (the convention for
# trial-invariant files like fsi_clusters.json) rather than PROCESSED, which moves under
# DISCO_ARTIFACT.
#
# The evoked LFP is NOT listed here. A spike-band mask does not touch the LF band, but the
# transient is also in the bipolar evoked LFP (biphasic at 208->210 ms, absent in flash, significant
# per-animal in both stimuli and both readouts; bipolar attenuates it to 2-5% of the evoked
# response but does not remove it). It is therefore artifact-VARIANT and lives under
# PROCESSED, produced by preprocessing/mask_lfp_artifact.py.

# ARTIFACT composes on top of VARIANT, and "raw" adds nothing — so main+raw resolves to
# the literal published directories and reproduces them by construction.
#
# NOTE this splits PROCESSED and PSTH_CACHE, which VARIANT deliberately does NOT split.
# That is not an inconsistency: a VARIANT is a read-time filter over one superset, so
# sharing is correct there; an ARTIFACT setting changes the underlying data, so the
# derived products genuinely differ and must not collide.
if ARTIFACT != "raw":
    _A = f"artifact_{ARTIFACT}"
    PROCESSED    = SHARED_PROCESSED / _A
    PSTH_CACHE   = PROCESSED / "psth_cache"
    R_STATS      = R_STATS / _A
    FIG_DIR      = FIG_DIR / _A
    TAB_DIR      = TAB_DIR / _A
    REVISION_OUT = REVISION_OUT / _A

# Which trials enter the derived inputs. Consumed ONLY by preprocessing scripts;
# figures/tables just read whatever was built. "main" = current published selection.
TRIAL_FILTER = VARIANT

# config is pure path resolution — NO side effects on import. Scripts create their own
# output dirs (they already call FIG_DIR.mkdir(parents=True, exist_ok=True)).


# ── The stimulus-offset artifact mask ────────────────────────────────────────────
# A ~2 ms electrical transient from the solenoid driver turning off, at ~206 ms post
# ONSET on the solenoid-driven stimuli. mask_offset_artifact.py removes its contribution
# from fr_hz across 197.5-342.5 ms (the causal kernel's forward reach, which cannot be
# fixed by filtering at read time). The bins it sits in still hold NUMBERS -- an estimate
# from the surviving taps -- so anything that should not use an estimate excludes them
# HERE, explicitly.
#
# Derived, never stored: it is a pure function of (stimulus, bin_time), so a column in the
# parquet would be one more thing that can fall out of step with this definition.
#
# Returns all-False under DISCO_ARTIFACT=raw, so a raw run is untouched by construction
# and reproduces the published numbers.
ARTIFACT_STIMULI = {"click", "puff", "fast_isi_click"}   # solenoid-driven; flash is an LED
ARTIFACT_WIN_S   = (0.195, 0.220)                        # bin CENTRES 197.5 ... 217.5


def artifact_bins(stimulus, bin_time_s):
    """Boolean mask of bins to exclude. `stimulus` is a scalar or array-like aligned to
    `bin_time_s`; `bin_time_s` is in seconds. All-False when DISCO_ARTIFACT=raw."""
    import numpy as np
    t = np.asarray(bin_time_s, dtype=float)
    if ARTIFACT == "raw":
        return np.zeros(t.shape, dtype=bool)
    lo, hi = ARTIFACT_WIN_S
    in_win = (t >= lo) & (t < hi)
    s = np.asarray(stimulus, dtype=object)
    driven = (np.isin(s, list(ARTIFACT_STIMULI)) if s.ndim
              else np.full(t.shape, str(stimulus) in ARTIFACT_STIMULI))
    return in_win & driven


def select_trials(df, state_col="state", session_col="subject_expt_probe"):
    """Apply this variant's trial selection to a dataframe and add an integer
    `arousal` column (1 = stimulus-evoked arousal trial, 0 = non-arousal).

    Expects `state_col` with values among W / N / R / "Arousal from N" /
    "Arousal from R", and `session_col` = subject_expt_probe (day encoded in it).

    Policy per DISCO_VARIANT:
      main         exclude arousal-state rows (published behaviour); arousal=0; both days.
      day1 / day2  same as main, plus restrict to that session's rows.
      arousal      KEEP arousal-state rows, remap their state to the BASE state
                   (N / R) and set arousal=1; non-arousal rows keep their state, arousal=0.
                   -> all trials present under W/N/R with an arousal flag, so downstream
                      models can fit `y ~ ... + arousal + (1|neuron)` (Reviewer 5).
    """
    d = df.copy()
    s = d[state_col].astype(str)
    is_ar = s.str.startswith("Arousal")
    if VARIANT == "arousal":
        d[state_col] = s.str.replace(r"^Arousal from\s+", "", regex=True)  # 'Arousal from N' -> 'N'
        d["arousal"] = is_ar.astype(int)
        d = d[d[state_col].isin(["W", "N", "R"])].copy()
    else:
        d = d[~is_ar].copy()
        d["arousal"] = 0
        if VARIANT in ("day1", "day2"):
            d = d[d[session_col].astype(str).str.contains(VARIANT)].copy()
    return d


def select_cohort(df, session_col="subject_expt_probe"):
    """Restrict a dataframe to the cohort DISCO_COHORT selects.

    The caches are a superset (31 animals). Anything that reports an n, fits a model or
    draws a published panel passes through here, or it silently mixes the published
    cohort with the 7 animals added for the revision.

      extended  (default) all 31 animals — the revision cohort
      published            the frozen 24, INCLUDING dropping Lucius/Ernie day1, which
                           are added sessions of published animals
      standard             the 28 that ran the standard stimulus design: extended minus
                           the three FAST_ISI animals (Batman, Waxey, Dua). This is the
                           set the evoked analyses were already running on implicitly,
                           via the stimulus relabelling; see cohort.py

    Stimulus comparability is NOT handled here — it is handled once, at cache build
    time, by relabelling (see cohort.STIMULUS_RENAMES): the FAST_ISI animals' 2.087 s
    train click becomes `fast_isi_click` and their withheld-click slot becomes
    `omission`, so a script filtering ["flash","click","puff"] cannot pool them by
    accident. For code reading the per-probe parquets in psths/ directly, which still
    carry the raw labels, call relabel_stimuli() first.
    """
    import cohort as _cohort
    keep = df[session_col].astype(str).map(_cohort.in_cohort)
    return df[keep].copy()


def select_cohort_by(df, subject_col="subject", expt_col=None):
    """select_cohort for tables keyed by SUBJECT (+ experiment) rather than by probe.

    Several staged products carry `animal`/`subject` and `session`/`experiment` instead
    of a subject_expt_probe key (df_trials, popclass_data, the OFF per-trial CSV), and
    cohort.in_cohort cannot read those: it splits a probe key on "_" and needs three
    parts. Without this helper those figures had no way to express a cohort at all.

    `expt_col` matters only for DISCO_COHORT=published, which must also drop the ADDED
    sessions of published animals (Lucius/Ernie day1). Omit it and those sessions stay
    in, which is wrong for `published` and irrelevant for the other two cohorts.
    """
    import cohort as _cohort
    subj = df[subject_col].astype(str)
    if expt_col is None:
        keep = subj.map(lambda s_: _cohort.in_cohort(f"{s_}_x_x"))
    else:
        expt = df[expt_col].astype(str)
        keep = [_cohort.in_cohort(f"{a}_{b}_x") for a, b in zip(subj, expt)]
    return df[list(keep)].copy()


def relabel_stimuli(df, session_col="subject_expt_probe", stim_col="stimulus"):
    """Apply cohort.STIMULUS_RENAMES per animal to a RAW per-probe dataframe.

    psth_cache is already relabelled at build time, so this is only for code that reads
    psths/*_perCL_*.parquet directly. Idempotent and a no-op outside FAST_ISI animals.
    """
    import cohort as _cohort
    d = df.copy()
    stim = d[stim_col].astype(str).str.strip().str.lower()
    subj = d[session_col].astype(str).map(lambda k: _cohort.split_probe_key(k)[0])
    is_fast = subj.isin(_cohort.FAST_ISI)
    d[stim_col] = stim.where(~is_fast, stim.replace(_cohort.STIMULUS_RENAMES))
    return d


def cohort_counts(df, session_col="subject_expt_probe"):
    """(n_probes, n_subjects) actually present — for printing what a figure was built on."""
    keys = df[session_col].astype(str).unique()
    return len(keys), len({k.split("_")[0] for k in keys})


def describe():
    import cohort as _cohort
    return (f"DISCO_VARIANT={VARIANT}  DISCO_COHORT={_cohort.COHORT} "
            f"DISCO_ARTIFACT={ARTIFACT} ({len(_cohort.SUBJECTS)} animals)\n"
            f"  PSTH_DIR   = {PSTH_DIR}\n"
            f"  REVISION_OUT = {REVISION_OUT}\n"
            f"  PROCESSED  = {PROCESSED}\n"
            f"  R_STATS    = {R_STATS}\n"
            f"  PSTH_CACHE = {PSTH_CACHE}\n"
            f"  FIG_DIR    = {FIG_DIR}\n"
            f"  TAB_DIR    = {TAB_DIR}\n"
            f"  TRIAL_FILTER = {TRIAL_FILTER}")


if __name__ == "__main__":
    print(describe())
