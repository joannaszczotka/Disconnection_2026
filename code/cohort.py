"""Which sessions and trials the analysis covers. Single source of truth.

Imported rather than copy-pasted: this list used to live in prep_PSTHs.py,
build_trial_dataframe.py and extract_evoked_lfps.py with THREE different values (18, 25
and 25 subjects). prep_PSTHs was the short one, so 51 of 182 per-probe outputs were never
regenerated and stale files survived beside fresh ones in the same directory.

To add or remove an animal, edit here and nowhere else.

PROVENANCE (added 2026-09-17). The cohort is no longer what the paper was published on.
`SUBJECTS_PUBLISHED` is frozen and reproduces the published analysis; `SUBJECTS_ADDED`
holds animals recorded afterwards and folded in for the revision. `SUBJECTS` is the union
and is what every importer iterates. Set DISCO_COHORT=published to get the frozen set
back without editing anything, e.g. when regenerating a published figure, or
DISCO_COHORT=standard for the 28 animals that ran the standard stimulus design
(extended minus the three FAST_ISI animals) — see the DISCO_COHORT block below.
"""
import os

# ── The published cohort: 24 animals x {day1, day2}. FROZEN — do not edit. ──
#
# Four animals are day1 only by nature: Julius, Francis, Marcus, Roland.
# Madoc is day2 only and still has no day1 trial_info.csv, so its day1 is skipped.
# Lucius and Ernie WERE day2 only at publication; their day1 sessions were scored on
# 2026-09-16 and are now included — see ADDED_SESSIONS below. That is a cohort change,
# not a bug fix: it adds 9 probes that the published numbers did not contain.
SUBJECTS_PUBLISHED = [
    "ANPIX27-Julius", "ANPIX28-Francis", "ANPIX29-Madoc", "ANPIX30-Krapotkin",
    "ANPIX33-Arvid", "ANPIX34-Joker", "ANPIX35-Lucius", "ANPIX36-Russell",
    "ANPIX37-Humphrey", "ANPIX38-Marcus", "ANPIX39-Roland", "ANPIX40-Bruce",
    "ANPIX41-Pipsqueak", "ANPIX42-Jabba", "ANPIX43-Cerebellino", "ANPIX44-Bert",
    "ANPIX45-Ernie", "ANPIX46-Goudacris", "ANPIX47-Wilson", "ANPIX48-Theo",
    "ANPIX50-Zizou", "ANPIX51-Cilian", "ANPIX52-Curry", "ANPIX53-Ultimo",
]

# ── Added for the revision, recorded Nov–Dec 2025, all day1 only. ──
#
# All seven join the cohort and the psths/ inventory. They differ in DESIGN, not in
# quality, and PARADIGM below records which is which. Two consequences, both real:
#   * Spontaneous/intrinsic measures pool freely across all of them — the brainstem E/I
#     CCG classification and ceiling utilisation are computed from spontaneous activity,
#     so stimulus design is irrelevant there. This is where Batman and Dua earn their
#     keep: they carry 626 of the 787 new brainstem units and every medullary unit.
#   * EVOKED measures must be stimulus-matched. Batman/Waxey/Dua deliver clicks as a
#     ~2.09 s isochronous train (s.d. 15-78 ms), not the published 15-17 s interleaved
#     schedule, so their clicks are a distinct condition and must be labelled as one
#     rather than pooled. An animal without flash or puff contributes no trials to those
#     analyses, which is harmless; pooling two click REGIMES is not.
SUBJECTS_ADDED = [
    "ANPIX54-Robin",    # multimodal
    "ANPIX55-Batman",   # CLICK ONLY, fast ISI — the medullary + pontine animal
    "ANPIX58-Waxey",    # click + tone (omission), fast ISI
    "ANPIX59-Dua",      # click + tone (omission), fast ISI — 294 brainstem units
    "ANPIX60-Mina",     # multimodal — only 54 units over 3 probes, unusually low
    "ANPIX63-Tula",     # multimodal
    "ANPIX67-Terra",    # multimodal
]

# Animals whose click schedule is the fast isochronous train rather than the published
# 15-17 s interleaved design. Gate evoked click analyses on this.
FAST_ISI = {"ANPIX55-Batman", "ANPIX58-Waxey", "ANPIX59-Dua"}

# Sex. The published 24 are all male; five of the seven added animals are female, which is
# what lets R3.10 be answered with data rather than a justification. Recorded here rather
# than in a notebook so every figure can mark it -- the reviewer asks specifically about
# cohort composition, and it should not live in one sentence of one reply.
#
# Reach into the analyses is uneven and worth knowing before quoting an n:
#   Mina, Tula, Terra  multimodal -> enter the click/flash/puff analyses
#   Tula, Terra        also yield REM
#   Waxey, Dua         FAST_ISI, so click+omission only -> absent from df_responders
FEMALE = {"ANPIX58-Waxey", "ANPIX59-Dua", "ANPIX60-Mina",
          "ANPIX63-Tula", "ANPIX67-Terra"}


def sex(subject):
    """'F' or 'M' for a subject id (accepts a subject_expt_probe and takes the head)."""
    return "F" if str(subject).split("_")[0] in FEMALE else "M"

# DISCO_COHORT selects which cohort the ACTIVE analysis covers:
#   extended  (default) the 31-animal revision cohort = published + added
#   published            the frozen 24-animal set the paper was submitted on
#   standard             the 28 animals that ran the STANDARD stimulus design, i.e.
#                        extended minus FAST_ISI (Batman, Waxey, Dua) = the published
#                        24 + Robin, Mina, Tula, Terra
#
# `standard` exists because the evoked analyses were ALREADY running on exactly this set
# without saying so. The FAST_ISI animals' stimuli are relabelled at cache-build time
# (click -> fast_isi_click, tone -> omission), so anything filtering on
# {click, flash, puff} drops them silently: df_responders.parquet holds 28 subjects and
# zero FAST_ISI rows. Selecting `standard` makes that emergent n an explicit,
# printable choice rather than a side effect of a stimulus-label filter — and it also
# removes those animals from SPONTANEOUS measures, which the label filter does not.
#
# Use `extended` for intrinsic/spontaneous measures (brainstem E/I, ceiling utilisation):
# the FAST_ISI animals carry most of the new brainstem and every medullary unit, and
# stimulus design is irrelevant there. Use `standard` for anything evoked where the n
# has to be stated.
#
# Invalid values raise rather than silently falling back to 31 animals — a typo here
# would put the wrong n in a rebuttal.
COHORT = os.environ.get("DISCO_COHORT", "extended").lower()
_VALID_COHORTS = {"extended", "published", "standard"}
if COHORT not in _VALID_COHORTS:
    raise ValueError(
        f"DISCO_COHORT={COHORT!r} invalid; expected one of {sorted(_VALID_COHORTS)}"
    )

SUBJECTS = SUBJECTS_PUBLISHED + SUBJECTS_ADDED
if COHORT == "published":
    SUBJECTS = list(SUBJECTS_PUBLISHED)
elif COHORT == "standard":
    SUBJECTS = [s_ for s_ in SUBJECTS if s_ not in FAST_ISI]

# Sessions belonging to a PUBLISHED animal that were added after publication. Keeping
# these listed means "why did this animal gain probes" always has an answer.
ADDED_SESSIONS = {
    ("ANPIX35-Lucius", "discoflow-day1"),   # scored 2026-09-16, 4 probes
    ("ANPIX45-Ernie",  "discoflow-day1"),   # scored 2026-09-16, 5 probes
}

# Stimulus design per animal, MEASURED from trial_info.csv on 2026-09-17, not assumed.
# "multimodal" = flash + puff + click, the design most of the cohort runs. The published
# 24 are NOT uniformly multimodal — four early animals carry a movie stimulus, Madoc
# carries USVs, and Francis has no click at all. Anything that pools across animals by
# stimulus has to read this rather than assume.
PARADIGM = {
    # --- published, non-standard designs ---
    "ANPIX27-Julius":     "click+flash+movie",
    "ANPIX28-Francis":    "flash+movie",              # visual trials only were scored
    "ANPIX29-Madoc":      "click+flash+movie+usv",    # the only USV session
    "ANPIX30-Krapotkin":  "click+flash+movie+puff",
    # --- added, non-standard designs ---
    "ANPIX55-Batman":     "click-only",               # 3327 clicks, no flash, no puff
    "ANPIX58-Waxey":      "click-omission",           # click + tone (withheld click)
    "ANPIX59-Dua":        "click-omission",
}
# everything else runs the standard flash + puff + click design
PARADIGM.update({s_: "multimodal" for s_ in SUBJECTS if s_ not in PARADIGM})

# Stimuli that exist anywhere in the dataset, with how many sessions carry each:
#   click 49 | flash 47 | puff 44 | movie 5 | tone 2 | usv 1
STIMULI = ["click", "flash", "puff", "movie", "tone", "usv"]

# DO NOT validate trial_info.csv against ephys_stimulus_times.csv. That CSV is a legacy
# ALIGNMENT REFERENCE ONLY and is known-wrong for several sessions — Francis d1 has
# 226/293 labels wrong (its onsets are the visual-only htsv list pasted beside the full
# protocol's label list), Madoc d2 is off by +23.79 min, Russell d2 carries two spurious
# click detections that shift 154 rows. trial_info.csv is built by build_trial_table.py
# from stimulus_times.parquet anchored on stimulus_times.htsv, and is the correct file.
# Every session was audited and signed off in code/session_stim_policy.csv (41 rows);
# read that before concluding anything looks wrong here.
#
# Francis d1 therefore has no click legitimately: only its visual trials were ever
# scored, and its 295 interleaved auditory trials stay out by design.

# Animals deliberately and permanently excluded, so the question stops coming back:
#   ANPIX49-Rambo    — was in the published dataset, dropped 2026-09-15 (3 probes)
#   ANPIX17-Leo      — pilot era, no trial_info.csv
#   ANPIX1-Sputnik   — pilot era, no trial_info.csv
EXCLUDED = ["ANPIX49-Rambo", "ANPIX17-Leo", "ANPIX1-Sputnik"]

# Probes with no _boundaries.csv are treated by prep_PSTHs as "probe not implanted".
# For these two that label is WRONG: they were implanted, but the histology was too poor
# to find the track, so they can never be localised and will never produce a parquet.
# Boundaries files that exist for a probe which did NOT record in that session.
# Theo's day2 run (03-19-2024) wrote only imec1 and imec3; an imec2 trace was
# filed under day2 anyway. prep_PSTHs must not be asked to build it.
SPURIOUS_BOUNDARIES = {("ANPIX48-Theo", "discoflow-day2", "imec2")}

UNLOCALIZABLE = {("ANPIX54-Robin", "imec5"), ("ANPIX58-Waxey", "imec4")}

# discoflow-day3 exists on disk but is a DIFFERENT experiment (the _RT sessions) with no
# sleep scoring, so it must not be swept in by widening this list.
EXPERIMENTS = ["discoflow-day1", "discoflow-day2"]

PROBES = ["imec0", "imec1", "imec2", "imec3", "imec4", "imec5"]

# Sleep/wake states that enter the analysis. Scoring files also contain 'T', and a couple
# of typos ('NN', 'W?'), which this filter drops.
ALLOWED_STATES = ["W", "D", "N", "R", "IS",
                  "Arousal from N", "Arousal from R", "Arousal from IS"]


def provenance(subject):
    """'published', 'added', or 'excluded' — so any output can keep its identity."""
    if subject in SUBJECTS_PUBLISHED:
        return "published"
    if subject in SUBJECTS_ADDED:
        return "added"
    return "excluded" if subject in EXCLUDED else "unknown"


def split_probe_key(key):
    """'ANPIX59-Dua_discoflow-day1_imec5' -> ('ANPIX59-Dua', 'discoflow-day1', 'imec5').

    The per-probe key (`subject_expt_probe`) is the only identifier carried by the
    derived caches, so cohort membership has to be decidable from it alone.
    """
    parts = str(key).split("_")
    if len(parts) < 3:
        raise ValueError(f"not a subject_expt_probe key: {key!r}")
    return parts[0], parts[1], parts[2]


def in_published(key):
    """Was this per-probe key part of the PUBLISHED analysis?

    False for an added animal AND for an added session of a published animal
    (Lucius/Ernie day1), which is why this cannot be a plain subject-name test.
    """
    subject, expt, _ = split_probe_key(key)
    if subject not in SUBJECTS_PUBLISHED:
        return False
    return (subject, expt) not in ADDED_SESSIONS


def in_cohort(key):
    """Is this per-probe key inside the cohort DISCO_COHORT currently selects?"""
    subject, _, _ = split_probe_key(key)
    if subject in EXCLUDED:
        return False
    if COHORT == "published":
        return in_published(key)
    # `standard` and `extended` both keep the added sessions of published animals
    # (Lucius/Ernie day1); they differ only in whether FAST_ISI animals are in
    # SUBJECTS, which the membership test below already reflects.
    return subject in SUBJECTS


# ── Stimulus labels that mean different things in different animals ──────────
#
# The FAST_ISI animals reuse two labels for events that are NOT what the published
# cohort's labels mean, so pooling on the raw label silently mixes designs:
#
#   click  in Batman/Waxey/Dua is one pulse of a 2.087 s isochronous train, not the
#          published 15-17 s interleaved click. Renamed -> "fast_isi_click".
#   tone   in Waxey/Dua is the OMISSION slot: a withheld click, i.e. silence. Renamed
#          -> "omission". Verified from trial_info (2026-09-17): the train period is
#          2.087 s and every tone event sits on the click grid (median deviation 0.093
#          periods). NB the logged marker precedes the EXPECTED click time by ~195 ms,
#          so anything measuring a response to the omission must realign (+199 ms) —
#          see revision/build_waxey_expected.py.
#
# Do NOT confuse this with Francis/Madoc, whose 'tone' label is renamed to 'click'
# upstream in build_trial_table.py because for them it IS the standard click.
#
# Labels are lowercase because the pipeline lowercases `stimulus`; a mixed-case label
# would be silently inconsistent downstream.
#
# Renaming rather than dropping keeps the data available and self-documenting: every
# consumer that filters STIMULI = ["flash", "click", "puff"] ignores these by
# construction, with no per-script change.
STIMULUS_RENAMES = {
    "click": "fast_isi_click",
    "tone":  "omission",
}


def rename_stimuli(subject, stim):
    """Apply this animal's stimulus-label corrections to a lowercase stimulus Series.

    No-op for every animal outside FAST_ISI, so it is safe to call unconditionally.
    """
    if subject not in FAST_ISI:
        return stim
    return stim.replace(STIMULUS_RENAMES)


# ── Manifest for the R layer ────────────────────────────────────────────────
#
# config.R cannot import this module, and hand-copying the lists into R is exactly the
# drift this file exists to prevent (three different SUBJECTS lists once cost 51 stale
# per-probe outputs). So the lists are EXPORTED to a small CSV that config.R reads:
#
#     python code/cohort.py            # regenerates code/cohort_manifest.csv
#
# Generated, not hand-edited. Regenerate it whenever SUBJECTS_*/FAST_ISI/EXCLUDED or
# ADDED_SESSIONS change; config.R applies the same in_cohort rules to its rows.
MANIFEST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "cohort_manifest.csv")


def write_manifest(path=None):
    """Write subject, provenance, fast_isi, added_session for the R layer."""
    import csv
    path = path or MANIFEST_PATH
    added = {}
    for subj, expt in ADDED_SESSIONS:
        added.setdefault(subj, []).append(expt)
    rows = []
    for s_ in SUBJECTS_PUBLISHED + SUBJECTS_ADDED + EXCLUDED:
        rows.append({
            "subject": s_,
            "provenance": provenance(s_),
            "fast_isi": int(s_ in FAST_ISI),
            "added_sessions": ";".join(sorted(added.get(s_, []))),
        })
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["subject", "provenance", "fast_isi",
                                           "added_sessions"])
        w.writeheader()
        w.writerows(rows)
    return path, len(rows)


if __name__ == "__main__":
    p, n = write_manifest()
    print(f"wrote {p} ({n} subjects)")
