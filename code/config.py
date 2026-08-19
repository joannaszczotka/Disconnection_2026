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

# psth_cache: always the shared copy (all states + both days already present)
SHARED_PROCESSED = REPO / "data" / "processed"
PSTH_CACHE = SHARED_PROCESSED / "psth_cache"

if VARIANT == "main":
    PROCESSED = SHARED_PROCESSED
    R_STATS   = REPO / "data" / "r_stats"
    FIG_DIR   = REPO / "figures"
    TAB_DIR   = REPO / "tables"
else:
    _V = REPO / "data" / "variants" / VARIANT
    PROCESSED = _V / "processed"
    R_STATS   = _V / "r_stats"
    FIG_DIR   = REPO / "figures" / VARIANT
    TAB_DIR   = REPO / "tables" / VARIANT

# Which trials enter the derived inputs. Consumed ONLY by preprocessing scripts;
# figures/tables just read whatever was built. "main" = current published selection.
TRIAL_FILTER = VARIANT

# config is pure path resolution — NO side effects on import. Scripts create their own
# output dirs (they already call FIG_DIR.mkdir(parents=True, exist_ok=True)).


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
