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

REPO = Path(__file__).resolve().parents[1]                 # code/ -> repo root

# ONE shared superset for ALL variants: data/processed holds every row (all states incl.
# arousal + both days), with an `arousal` flag. A variant is a FILTERED VIEW at read time
# (config.select_trials) — never a copy. So PROCESSED / PSTH_CACHE are always shared.
SHARED_PROCESSED = REPO / "data" / "processed"
PROCESSED  = SHARED_PROCESSED
PSTH_CACHE = SHARED_PROCESSED / "psth_cache"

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

# Which trials enter the derived inputs. Consumed ONLY by preprocessing scripts;
# figures/tables just read whatever was built. "main" = current published selection.
TRIAL_FILTER = VARIANT

# config is pure path resolution — NO side effects on import. Scripts create their own
# output dirs (they already call FIG_DIR.mkdir(parents=True, exist_ok=True)).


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
            f"({len(_cohort.SUBJECTS)} animals)\n"
            f"  PROCESSED  = {PROCESSED}\n"
            f"  R_STATS    = {R_STATS}\n"
            f"  PSTH_CACHE = {PSTH_CACHE}\n"
            f"  FIG_DIR    = {FIG_DIR}\n"
            f"  TAB_DIR    = {TAB_DIR}\n"
            f"  TRIAL_FILTER = {TRIAL_FILTER}")


if __name__ == "__main__":
    print(describe())
