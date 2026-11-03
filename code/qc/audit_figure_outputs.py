#!/usr/bin/env python
"""Is every rendered figure in FIG_DIR current, reproducible, and properly backed?

This answers the question you ask right before submitting: of the files actually sitting
in figures/<artifact>/, which ones were produced by code that still exists, which are
older than the code that makes them, which have no producer at all, and which draw a
significance marker that no fitted model stands behind.

It is deliberately a SEPARATE tool from audit_figure_stats.py, which asks only "where do
this script's stars come from". This one starts from the OUTPUT FILES rather than the
scripts, because the failure that actually bites is a stale PNG from a renamed script
sitting in the directory looking exactly like a current one.

WHAT EACH VERDICT MEANS
  CURRENT   output exists and is newer than its producer
  STALE     output exists but its producer has been edited since -- re-render it
  MISSING   producer exists, output does not -- it has never been run here
  ORPHAN    output exists, no producer claims it. Usually a rename that left the old
            render behind. These are the dangerous ones: nothing errors, and the file
            looks current to a human assembling a supplement.

COHORT. FIG_DIR does NOT fork on DISCO_COHORT, so figures needing a non-default cohort
share a directory with everything else and nothing in the file records which one made it.
Three figures are known to need a non-standard cohort (S2 extended, S25 unfiltered,
S28 published); a blanket re-render under the wrong one overwrites them silently. This
tool reads the required cohort out of each script's docstring and reports it, so the
mismatch is at least visible.

ARTIFACT. Flags any reference to the raw-pinned constants (PSTH_SIBLINGS,
SHARED_PROCESSED, SHARED_REVISION_OUT) in code rather than in comments. Such a reference
is not automatically wrong -- pre-stimulus quantities are artifact-invariant by
construction and a raw read of them is correct -- but it must be deliberate, so the tool
surfaces it for a human rather than judging it.

Usage:
  python code/qc/audit_figure_outputs.py                 # table
  python code/qc/audit_figure_outputs.py --csv out.csv   # machine-readable
  python code/qc/audit_figure_outputs.py --problems      # only what needs action
"""

import argparse
import csv
import os
import re
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code"))
import config as _cfg  # noqa: E402

FIGS = REPO / "code" / "figures"
OUT_DIR = Path(_cfg.FIG_DIR)

IMG_EXT = (".png", ".pdf")

# A figure script names its outputs as FIG_DIR / "name.png" or via an f-string with a
# suffix variable. Capture the literal part; a placeholder becomes a glob.
OUT_PAT = re.compile(r'FIG_DIR\s*/\s*f?["\']([^"\']+\.(?:png|pdf))["\']')
PLACEHOLDER = re.compile(r"\{[^}]*\}")

# Stars drawn on a panel, and where inference could come from.
STAR_DRAW = re.compile(r'''["'](\*{1,3})["']''')
P_DRAWN = re.compile(r'(ax|axL|axR|fig)\.(text|set_title|annotate)\([^\n]*'
                     r'(\$?P\$?\s*=|p\s*=\s*\{|p-?val)', re.I)
R_READ = re.compile(r'R_STATS|r_stats|TAB_DIR|table_s\d|lmm_|glmm_|_contrasts|emmeans', re.I)
INLINE_TEST = re.compile(r'stats\.(ttest|wilcoxon|mannwhitney|ranksums|chi2|fisher|'
                         r'kruskal|pearsonr|spearmanr|binomtest)', re.I)

# Raw-pinned constants. Referenced in CODE (not a comment) they deserve a human look.
PINNED = re.compile(r'\b(PSTH_SIBLINGS|SHARED_PROCESSED|SHARED_REVISION_OUT)\b')

COHORT_HINT = re.compile(r'DISCO_COHORT\s*=\s*([a-z]+)', re.I)


def code_lines(text):
    """Source lines with comments and docstrings crudely stripped.

    Crude is the right amount here: the question is only whether a NAME is used in code
    or merely discussed in prose, and fig3_psth.py discusses SHARED_PROCESSED at length
    in a comment explaining a past mistake. An AST walk would be exact but would also
    miss the same name inside an f-string.
    """
    out, in_doc, delim = [], False, None
    for ln in text.splitlines():
        s = ln.strip()
        if in_doc:
            if delim in s:
                in_doc = False
            continue
        if s.startswith(('"""', "'''")):
            delim = s[:3]
            if not (len(s) > 3 and s.endswith(delim)):
                in_doc = True
            continue
        out.append(ln.split("#", 1)[0])
    return "\n".join(out)


def declared_outputs(text):
    """Output basenames a script writes, with {placeholders} turned into globs.

    An over-broad glob is DROPPED. Five scripts build a name entirely from variables
    (FIG_DIR / f"{name}.png"), which yields "*.png" -- and a producer claiming "*.png"
    claims every figure in the directory, so every stale render looks owned and ORPHAN
    comes back empty. That is exactly how the renamed-script leftovers hid. Same guard,
    and same reason, as the one in audit_data_provenance.py.
    """
    names = set()
    for m in OUT_PAT.finditer(text):
        g = PLACEHOLDER.sub("*", m.group(1))
        if len(g.replace("*", "").rsplit(".", 1)[0]) < 4:
            continue
        names.add(g)
    return names


def matches(declared, actual):
    """Does a declared name (possibly a glob) cover this actual filename?"""
    if "*" not in declared:
        return declared == actual
    import fnmatch
    return fnmatch.fnmatch(actual, declared)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--problems", action="store_true",
                    help="only rows needing action (STALE / MISSING / ORPHAN / stats gaps)")
    args = ap.parse_args()

    scripts = sorted(p for p in FIGS.glob("*.py") if not p.name.startswith("_"))
    present = {p.name: p for p in OUT_DIR.glob("*") if p.suffix in IMG_EXT}

    rows, claimed = [], set()

    for sp in scripts:
        text = sp.read_text(errors="replace")
        code = code_lines(text)
        decl = declared_outputs(text)

        # which real files does this script claim?
        mine = sorted(n for n in present if any(matches(d, n) for d in decl))
        claimed.update(mine)

        # stats provenance
        stars = bool(STAR_DRAW.search(code)) or bool(P_DRAWN.search(code))
        reads_r = bool(R_READ.search(code))
        inline = bool(INLINE_TEST.search(code))
        if stars and not reads_r:
            stats = "STARS, NO R"
        elif stars and reads_r:
            stats = "stars from R"
        elif inline and not reads_r:
            stats = "inline test only"
        else:
            stats = "no inference"

        pinned = sorted(set(PINNED.findall(code)))
        coh = COHORT_HINT.search(text)
        cohort = coh.group(1).lower() if coh else "standard?"
        cohort_aware = bool(re.search(r"select_cohort|in_cohort", code))

        png = [n for n in mine if n.endswith(".png")]
        if not decl:
            verdict, age = "NO OUTPUT DECLARED", ""
        elif not png:
            verdict, age = "MISSING", ""
        else:
            newest = max(present[n].stat().st_mtime for n in png)
            verdict = "CURRENT" if newest >= sp.stat().st_mtime else "STALE"
            age = datetime.fromtimestamp(newest).strftime("%m-%d %H:%M")

        rows.append(dict(
            figure=sp.stem, verdict=verdict, rendered=age, n_files=len(mine),
            stats=stats, cohort=cohort, cohort_filter="yes" if cohort_aware else "NO",
            raw_pinned=",".join(pinned) or "-",
            outputs=";".join(png) or "-"))

    for n in sorted(set(present) - claimed):
        if not n.endswith(".png"):
            continue
        rows.append(dict(
            figure="(none)", verdict="ORPHAN",
            rendered=datetime.fromtimestamp(present[n].stat().st_mtime).strftime("%m-%d %H:%M"),
            n_files=1, stats="-", cohort="-", cohort_filter="-", raw_pinned="-", outputs=n))

    problem = {"STALE", "MISSING", "ORPHAN", "NO OUTPUT DECLARED"}
    shown = [r for r in rows if (r["verdict"] in problem
                                 or r["stats"] in ("STARS, NO R", "inline test only")
                                 or r["cohort_filter"] == "NO")] if args.problems else rows

    print(f"FIG_DIR: {OUT_DIR}")
    print(f"{len(scripts)} producers | {len([n for n in present if n.endswith('.png')])} png rendered\n")
    hdr = f"{'figure':42s} {'verdict':9s} {'rendered':12s} {'stats':16s} {'cohort':10s} {'filt':5s} raw-pinned"
    print(hdr); print("-" * len(hdr))
    for r in sorted(shown, key=lambda r: (r["verdict"] != "ORPHAN", r["figure"])):
        print(f"{r['figure']:42s} {r['verdict']:9s} {r['rendered']:12s} "
              f"{r['stats']:16s} {r['cohort']:10s} {r['cohort_filter']:5s} {r['raw_pinned']}")

    tally = {}
    for r in rows:
        tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
    print("\n" + "  ".join(f"{k}={v}" for k, v in sorted(tally.items())))
    bad = [r for r in rows if r["stats"] == "STARS, NO R"]
    if bad:
        print(f"\nSTARS WITHOUT A FITTED MODEL ({len(bad)}): "
              + ", ".join(r["figure"] for r in bad))

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            wr.writeheader(); wr.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
