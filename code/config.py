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

Usage in a script (one-time shim):
    import sys; from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # put code/ on path
    from config import PROCESSED, R_STATS, FIG_DIR, PSTH_CACHE, TRIAL_FILTER
"""
import os
from pathlib import Path

VARIANT = os.environ.get("DISCO_VARIANT", "main")
_VALID = {"main", "arousal", "day1", "day2"}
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


def describe():
    return (f"DISCO_VARIANT={VARIANT}\n"
            f"  PROCESSED  = {PROCESSED}\n"
            f"  R_STATS    = {R_STATS}\n"
            f"  PSTH_CACHE = {PSTH_CACHE}\n"
            f"  FIG_DIR    = {FIG_DIR}\n"
            f"  TAB_DIR    = {TAB_DIR}\n"
            f"  TRIAL_FILTER = {TRIAL_FILTER}")


if __name__ == "__main__":
    print(describe())
