"""Which sessions and trials the analysis covers. Single source of truth.

Imported rather than copy-pasted: this list used to live in prep_PSTHs.py,
build_trial_dataframe.py and extract_evoked_lfps.py with THREE different values (18, 25
and 25 subjects). prep_PSTHs was the short one, so 51 of 182 per-probe outputs were never
regenerated and stale files survived beside fresh ones in the same directory.

To add or remove an animal, edit here and nowhere else.
"""

# The published cohort: 24 animals x {day1, day2}.
#
# Six animals are single-day by nature: Julius, Francis, Marcus and Roland are day1 only;
# Madoc, Lucius and Ernie are day2 only. Their missing day simply has no trial_info.csv
# and is skipped.
SUBJECTS = [
    "ANPIX27-Julius", "ANPIX28-Francis", "ANPIX29-Madoc", "ANPIX30-Krapotkin",
    "ANPIX33-Arvid", "ANPIX34-Joker", "ANPIX35-Lucius", "ANPIX36-Russell",
    "ANPIX37-Humphrey", "ANPIX38-Marcus", "ANPIX39-Roland", "ANPIX40-Bruce",
    "ANPIX41-Pipsqueak", "ANPIX42-Jabba", "ANPIX43-Cerebellino", "ANPIX44-Bert",
    "ANPIX45-Ernie", "ANPIX46-Goudacris", "ANPIX47-Wilson", "ANPIX48-Theo",
    "ANPIX50-Zizou", "ANPIX51-Cilian", "ANPIX52-Curry", "ANPIX53-Ultimo",
]

# discoflow-day3 exists on disk (one session, ANPIX28-Francis) but is NOT in the paper and
# has no sleep scoring, so it must not be swept in by widening this list.
EXPERIMENTS = ["discoflow-day1", "discoflow-day2"]

PROBES = ["imec0", "imec1", "imec2", "imec3", "imec4", "imec5"]

# Sleep/wake states that enter the analysis. Scoring files also contain 'T', and a couple
# of typos ('NN', 'W?'), which this filter drops.
ALLOWED_STATES = ["W", "D", "N", "R", "IS", "Arousal from N", "Arousal from R"]
