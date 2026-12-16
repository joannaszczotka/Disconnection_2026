"""Artifact-aware paths for notebooks.

Notebooks hardcoded absolute paths (263 literals across 56 notebooks), so none of them
followed DISCO_ARTIFACT and all of them silently read the RAW tree. This re-exports the
repo's config so a notebook picks up the corrected products by setting one env var:

    DISCO_ARTIFACT=masked jupyter lab        # or os.environ before the import

Use:
    import sys; sys.path.insert(0, "<repo>/code")
    from nbpaths import PSTH_DIR, R_STATS, PROCESSED, REVISION_OUT, ARTIFACT

Everything is a str (notebooks mostly f-string these together); *_P variants are Paths.
Under DISCO_ARTIFACT=raw these are byte-for-byte the old hardcoded locations, so an
unmodified notebook behaves exactly as before.
"""
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "code"))

from config import (  # noqa: E402
    ARTIFACT, PSTH_DIR as _PSTH_DIR, PSTH_SIBLINGS as _PSTH_SIBLINGS,
    R_STATS as _R_STATS, PROCESSED as _PROCESSED,
    SHARED_PROCESSED as _SHARED, PSTH_CACHE as _PSTH_CACHE,
    REVISION_OUT as _REVISION_OUT, SHARED_REVISION_OUT as _SHARED_REV,
    FIG_DIR as _FIG_DIR, TAB_DIR as _TAB_DIR,
)

PSTH_DIR_P, R_STATS_P, PROCESSED_P = _PSTH_DIR, _R_STATS, _PROCESSED
PSTH_CACHE_P, REVISION_OUT_P = _PSTH_CACHE, _REVISION_OUT
SHARED_PROCESSED_P, FIG_DIR_P, TAB_DIR_P = _SHARED, _FIG_DIR, _TAB_DIR

PSTH_DIR     = str(_PSTH_DIR)
PSTH_SIBLINGS = str(_PSTH_SIBLINGS)     # always the RAW psths/ tree
R_STATS      = str(_R_STATS)
PROCESSED    = str(_PROCESSED)
PSTH_CACHE   = str(_PSTH_CACHE)
REVISION_OUT = str(_REVISION_OUT)
SHARED_REVISION_OUT = str(_SHARED_REV)  # shared arm; the fallback when no artifact twin
SHARED_PROCESSED = str(_SHARED)         # artifact-INVARIANT products (fsi_clusters)
FIG_DIR      = str(_FIG_DIR)
TAB_DIR      = str(_TAB_DIR)

__all__ = [n for n in dir() if n.isupper()]
