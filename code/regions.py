# %% ═══════════ Canonical region definitions for the revision ═══════════════
"""
Single source of truth for region groupings, so every revision analysis uses
the SAME sets (the audit found brainstem/region groupings disagreeing across
main_scripts/). Import from here instead of re-defining locally.

BRAINSTEM_BASES is the canonical list from the manuscript's Fig. 2
(code/figures/fig2_brainwide_responders_glmm.py, "Brainstem" group).

Deliberate choices vs the older nonresp_*/inh_hybrid BRAINSTEM_BASES:
  + INCLUDES the pons: PRNc (pontine reticular n., caudal) and P (pons), plus
    CUN (cuneiform) and RPF (retroparafascicular). The pons is the core
    REM-generating / atonia hub and was previously omitted from the brainstem
    occlusion analyses.
  + INCLUDES SNr, SNc (substantia nigra). Anatomically these ARE midbrain and so
    brainstem; they were previously excluded on functional grounds (basal-ganglia
    output / dopaminergic). They are kept in because they are the specificity
    control the REM argument needs: SNr is ~73% inhibitory, as GABAergic-dominant
    as MRN, yet its inhibitory neurons do NOT ramp in REM — so the ramp is
    reticular/tegmental-specific, not a generic property of inhibitory cells.
    REPORT SNr SEPARATELY from the reticular nuclei rather than pooling it.
  - EXCLUDES NOT (nucleus of the optic tract — visual pretectum), which is not part
    of the brainstem sensory-gating story.

Usage:
    from regions import CORTEX_BASES, BRAINSTEM_BASES
"""

# Cortex (11 areas; VISl excluded, matching off_stratified.py / cos_hybrid.py).
CORTEX_BASES = [
    "VISp", "VISpm", "VISa", "VISam", "SSp", "SSs",
    "MOp", "MOs", "AUD", "ACA", "RSP",
]

# ── Brainstem ────────────────────────────────────────────────────────────────
#
# TWO BUGS FIXED 2026-09-17, both found while adding the new brainstem animals.
#
# 1. "SC" never matched anything. `extract_region_base` passes subcortical labels
#    through UNCHANGED (its docstring says so: "SCdg -> SCdg"), so region_base is
#    SCig/SCiw/SCdg/... and never the bare "SC". Listing "SC" silently excluded
#    2,223 superior-colliculus units. 5,842 (matched) + 2,223 (SC) = 8,065, which is
#    the ~8,124 brainstem figure the manuscript reports — i.e. Fig. 2 counted SC and
#    this "single source of truth" did not. The subdivisions are now enumerated.
#
# 2. Real brainstem nuclei were absent from the list entirely. In the published
#    directory that cost INC 51, PRNr 41, V 25, PCG 16. In the animals added for the
#    revision it cost essentially the whole medullary and pontine gain — PCG 64,
#    MV 27, ND 24, SLD 16, PRNr 8, DT 8, IRN 6, MY 3, SUV 3 — so "the first medullary
#    recordings" and "+43% pontine units" would both have evaluated to zero.
#
# BRAINSTEM_SET is the only brainstem set. Superior colliculus counts as brainstem.
# There is deliberately no no-SC variant: one definition, applied everywhere, so a
# number can never depend on which set a given script happened to import.
#
# NOT brainstem, deliberately: CENT, SIM, CUL4, VeCB, IP, arb (cerebellum); MA (Allen
# CCF places it in pallidum / basal forebrain); ICB (fibre tract); SNr, SNc, NOT (as
# before). EW (Edinger-Westphal) is left OUT pending a call — midbrain oculomotor.
#
# EXCLUDED EVERYWHERE — do not add to any set:
#   AT  anterior tegmental nucleus. brainglobe allen_mouse_25um places it at
#       BS > MB > MBmot, so it is midbrain rather than thalamus, but the assignment is
#       too uncertain to rely on and it is dropped from all analyses (JS, 2026-09-21).
#       It slipped into a hand-written thalamic list once and halved the apparent
#       thalamic effect in the REM-arousal analysis (-10% -> -4%) before being caught.
EXCLUDE_REGIONS_ALWAYS = {"AT"}

BRAINSTEM_BASES = [
    # ── midbrain ──
    "MB",    # midbrain
    "MRN",   # midbrain reticular nucleus
    # Inferior colliculus. The histology labels the SUBDIVISIONS, never plain "IC", so
    # the bare label matched 0 of 196 units - the same failure SC had before it was
    # expanded. Auditory midbrain, so it matters directly for the click responses.
    # NB ICB is NOT included: the exclusion list below records it as a fibre tract
    # (brachium of the inferior colliculus), not IC grey matter.
    "IC", "ICc", "ICd", "ICe",
    "SNr", "SNc",   # substantia nigra — midbrain; report separately, see header
    "APN",   # anterior pretectal nucleus
    "RN",    # red nucleus
    "RPF",   # retroparafascicular nucleus
    "PAG",   # periaqueductal gray
    "NPC",   # nucleus of the posterior commissure
    "VTA",   # ventral tegmental area
    "CUN",   # cuneiform nucleus
    "INC",   # interstitial nucleus of Cajal          (added 2026-09)
    "ND",    # nucleus of Darkschewitsch              (added 2026-09)
    "RR",    # midbrain reticular n., retrorubral     (added 2026-09)
    # ── pons ──
    "P",     # pons
    "PRNc",  # pontine reticular nucleus, caudal
    "PRNr",  # pontine reticular nucleus, rostral     (added 2026-09)
    "PPT",   # pedunculopontine nucleus
    "CS",    # superior central nucleus raphe
    "PCG",   # pontine central gray                   (added 2026-09)
    "SLD",   # sublaterodorsal n. — REM atonia hub    (added 2026-09)
    "DT", "DTN",   # dorsal tegmental nucleus (DTN is the labelled form, 5 units)
    "V",     # motor nucleus of the trigeminal        (added 2026-09)
    # ── medulla ──
    "MY",    # medulla                                (added 2026-09)
    "IRN",   # intermediate reticular nucleus         (added 2026-09)
    "MV",    # medial vestibular nucleus              (added 2026-09)
    "SUV",   # superior vestibular nucleus            (added 2026-09)
    "LAV",   # lateral vestibular nucleus             (added 2026-09)
]

# Superior colliculus, enumerated because region_base never collapses to "SC".
SC_BASES = ["SCig", "SCiw", "SCdg", "SCdw", "SCop", "SCsg", "SCzo", "SCO"]

# Anatomical tiers, for reporting pontine / medullary counts separately.
MIDBRAIN_BASES = ["MB","MRN","IC","ICc","ICd","ICe","APN","RN","RPF","PAG","NPC",
                  "VTA","CUN","INC","ND","RR","SNr","SNc"]
PONS_BASES     = ["P","PRNc","PRNr","PPT","CS","PCG","SLD","DT","DTN","V"]
MEDULLA_BASES  = ["MY","IRN","MV","SUV","LAV"]

# Convenience sets
CORTEX_SET         = set(CORTEX_BASES)
BRAINSTEM_SET      = set(BRAINSTEM_BASES) | set(SC_BASES)   # SC INCLUDED
SC_SET             = set(SC_BASES)
MIDBRAIN_SET       = set(MIDBRAIN_BASES) | set(SC_BASES)
PONS_SET           = set(PONS_BASES)
MEDULLA_SET        = set(MEDULLA_BASES)
