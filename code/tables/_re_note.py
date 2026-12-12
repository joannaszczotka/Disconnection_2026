"""Collapse a per-row "Random effects" column into a footnote sentence.

WHY THIS EXISTS. The random-effects ladder backs off per model -- the richest structure
is kept only where it is non-singular -- so the structure genuinely differs from row to
row, and a footnote naming one model would be false for the others. That is the argument
that put it in a column. It does not survive contact with the actual spread: in most of
these tables ONE structure holds for the large majority of rows, and a whole column to
record a handful of exceptions costs more width than it returns. Table S14 was the
extreme, nine cells to record a single deviation.

So: state the dominant structure in the note, mark the exceptions with a symbol. The
sentence is built from the same values that are in the rows, so the note cannot drift
from the table.

NOT EVERY TABLE. Table S1 keeps its column: 20/16/4/2 across four structures is a real
split with no default to quote, and daggers on half the rows read worse than a column.
"""
from collections import Counter

SYMBOLS = ["†", "‡", "§", "¶"]   # dagger, double dagger, section, pilcrow


def collapse_re(frames, label_cols, re_key="Random effects", dominant=True):
    """`dominant=False` marks EVERY structure with its own symbol instead of assuming a
    default. Table S1 needs that: 20/16/4/2 across four structures has no majority, so
    "X throughout, except ..." would misdescribe nearly half the rows."""
    """Drop `re_key` from each frame; mark non-dominant rows in that frame's label
    column; return the footnote sentence. `frames` and `label_cols` are parallel lists.
    Frames are modified in place. Returns "" when there is nothing to collapse."""
    vals = [str(v) for f in frames if re_key in f.columns for v in f[re_key]]
    if not vals:
        return ""
    counts = Counter(vals)
    ranked = counts.most_common()
    if dominant:
        dom = ranked[0][0]
        rest = ranked[1:]
    else:
        dom = None
        rest = ranked
    sym = {v: SYMBOLS[i] for i, (v, _) in enumerate(rest) if i < len(SYMBOLS)}
    for f, lc in zip(frames, label_cols):
        if re_key not in f.columns:
            continue
        if lc not in f.columns:
            raise KeyError(f"label column {lc!r} not in {list(f.columns)}")
        marks = f[re_key].astype(str).map(lambda v: sym.get(v, ""))
        f[lc] = [f"{a} {b}".rstrip() for a, b in zip(f[lc].astype(str), marks)]
        f.drop(columns=[re_key], inplace=True)
    # Some rows carry a NOT-FITTED marker in this field rather than a structure
    # ("insufficient", "FAILED", "not fitted (...)"). Printing those after "except"
    # reads as though they were a random-effects structure, which they are not.
    def _phrase(v):
        low = v.strip().lower()
        if low.startswith("not fitted") or low in ("insufficient", "failed", "", "nan"):
            return "not fitted" if low != "insufficient" else "not fitted (too few animals)"
        return v
    if dom is not None:
        note = f"Random effects were {dom} throughout"
        if sym:
            note += ", except " + "; ".join(f"{s} {_phrase(v)}" for v, s in sym.items())
    else:
        note = "Random effects, per row: " + "; ".join(
            f"{s} {_phrase(v)}" for v, s in sym.items())
    return note + ". "


# ── publication terms, not column names (2026-11-30) ────────────────────────────────────
# The random-effects key prints the fitted model's formula verbatim, so without this a
# reader of a Science supplementary table sees `neuron_uid` and `subject_expt_probe` --
# database identifiers that mean nothing outside this repository. Spacing is normalised at
# the same time: "(pos_c|session)+(1|neuron_uid)" is correct and unreadable.
# Every table producer should pass any formula text through this before it reaches a page.
TERMS = {
    "neuron_uid": "neuron",
    "subject_expt_probe": "probe insertion",
    "sep_stim": "probe insertion \u00d7 stimulus",
    "probe_stim": "probe insertion \u00d7 stimulus",
    "sep": "probe insertion",
    "pos_c": "position",
    "is_resp": "responder status",
    "has_off": "OFF period present",
    "off_stratum": "OFF stratum",
    "late_fr": "pre-stimulus rate",
    "rem_class": "phasic/tonic class",
    "peak_cos": "peak cosine similarity",
    "n_active_trials": "active trials",
    "n_persister": "persisting neurons",
    "n_units": "neurons",
}


def humanise(text):
    """Column identifiers -> the terms the paper uses; tidy the formula spacing."""
    import re as _re
    if not text:
        return text
    for k in sorted(TERMS, key=len, reverse=True):
        text = _re.sub(rf"\b{_re.escape(k)}\b", TERMS[k], text)
    text = _re.sub(r"\s*\|\s*", " | ", text)
    text = _re.sub(r"\)\s*\+\s*\(", ") + (", text)
    return text
