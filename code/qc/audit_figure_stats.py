"""Where does every number on a figure come from, and does it match the paper's framework?

THE STANDARD (Statistical methods, "General framework"): group-level inference uses
mixed-effects models that respect the nesting (neurons within probes within sessions
within animals), fitted in R (lme4/lmerTest) or Python (statsmodels), with multiple
comparisons controlled by Benjamini-Hochberg FDR within a pre-specified family.

The operational rule agreed 2026-11-02: ANY SIGNIFICANCE MARKER DRAWN ON A FIGURE must
come from such a model, fitted in code/analysis/*.R, and be read by the figure script
from data/r_stats/. A figure that computes its own p-value inline and prints a star on
it is the case this audit exists to find.

Three columns matter and they are not the same question:
  stars        does the figure DRAW a significance marker -- an asterisk, OR a
               P value printed into a panel via ax.text/set_title/annotate?
  inline test  does it compute a p-value itself (scipy/statsmodels)?
  reads R      does it read fitted contrasts from data/r_stats/?

A figure can legitimately compute an inline test for a descriptive annotation while
taking its stars from R -- figS18_subcortical_cosine does exactly that -- so the audit
reports all three rather than collapsing them into a verdict.

Usage:
    python code/qc/audit_figure_stats.py            # table
    python code/qc/audit_figure_stats.py --detail   # with the offending lines
"""
import argparse
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FIGDIR = REPO / "code" / "figures"

# A DRAWN significance marker is an asterisk string. "n.s." alone does NOT count:
# figS26 carries it in a verdict-colour dict and a printed legend while drawing no
# stars at all, and counting it produced a false violation.
STAR_DRAW = re.compile(r'''["'](\*{1,3})["']''')
# A P VALUE PRINTED ON A PANEL is a significance marker too. figS26 renders its
# inference as "P = 0.001" inside ax.text rather than as an asterisk, and an
# asterisk-only matcher let it through -- a reader does not distinguish the glyph.
P_DRAWN = re.compile(r'(ax|axL|axR|fig)\.(text|set_title|annotate)\([^\n]*'
                     r'(\$?P\$?\s*=|p\s*=\s*\{|p-?val)', re.I)
# an inline test that produces a p-value
TESTS = ("mannwhitneyu", "wilcoxon", "ttest_1samp", "ttest_rel", "ttest_ind",
         "chi2_contingency", "binomtest", "fisher_exact", "kstest", "ks_2samp",
         "pearsonr", "spearmanr", "mixedlm", "smf.ols", "smf.mixedlm", "smf.logit")
TEST_RE = re.compile("|".join(re.escape(t) for t in TESTS), re.I)
# reading fitted output from the R layer
# Reading FITTED output. TAB_DIR/table_*.csv counts: fig1 reads its contrasts from
# tables/table_s1_arousal_glmm.csv, which 1_arousal_glmm.R writes and its own docstring
# calls "source of truth for stats". Omitting that pattern made fig1 look non-compliant.
R_READ = re.compile(r'R_STATS|r_stats|TAB_DIR|table_s\d|lmm_|glmm_|_contrasts|emmeans',
                    re.I)
PVAL_PRINT = re.compile(r'p\s*=\s*\{|P\s*=\s*\{|pvalue|\bp_?val\b|:\.\d+[ef]?\}.*p', re.I)


def scan(path):
    src = path.read_text(errors="replace")
    lines = src.splitlines()
    stars, tests, rreads = [], [], []
    for i, l in enumerate(lines, 1):
        if l.lstrip().startswith("#"):
            continue
        if STAR_DRAW.search(l) or P_DRAWN.search(l):
            stars.append((i, l.strip()))
        m = TEST_RE.search(l)
        if m:
            tests.append((i, m.group(0).lower(), l.strip()))
        if R_READ.search(l):
            rreads.append((i, l.strip()))
    return stars, tests, rreads


def verdict(stars, tests, rreads):
    if not stars and not tests:
        return "no inference"
    if stars and not rreads:
        return "VIOLATION: stars, no R"
    if stars and rreads:
        return "stars from R"
    if tests and not rreads:
        return "inline p, no stars"
    return "inline p + reads R"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", action="store_true")
    args = ap.parse_args()

    rows = []
    for p in sorted(FIGDIR.glob("*.py")):
        s, t, r = scan(p)
        rows.append((p.name, s, t, r, verdict(s, t, r)))

    order = {"VIOLATION: stars, no R": 0, "inline p, no stars": 1,
             "inline p + reads R": 2, "stars from R": 3, "no inference": 4}
    rows.sort(key=lambda x: (order[x[4]], x[0]))

    w = max(len(r[0]) for r in rows)
    print(f"{'figure script'.ljust(w)}  {'verdict':<24} {'tests used'}")
    print("-" * (w + 70))
    for name, s, t, r, v in rows:
        used = ",".join(sorted({x[1] for x in t})) or "-"
        print(f"{name.ljust(w)}  {v:<24} {used[:46]}")
        if args.detail and v.startswith("VIOLATION"):
            for i, l in s[:4]:
                print(f"{'':>{w}}    star  L{i}: {l[:84]}")
            for i, nm, l in t[:4]:
                print(f"{'':>{w}}    test  L{i}: {l[:84]}")

    print()
    for v in order:
        hit = [r[0] for r in rows if r[4] == v]
        if hit:
            print(f"{v:<24} {len(hit):2d}  {', '.join(hit)[:92]}")


if __name__ == "__main__":
    main()
