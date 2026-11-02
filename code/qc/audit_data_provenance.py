#!/usr/bin/env python
"""Which data products do the notebooks read, and can anyone else rebuild them?

WHY THIS EXISTS
---------------
The revision notebooks read from two places: `Disconnection/data/`, which is
gitignored and hosted on GIN, and `manuscript/revision/outputs/`, which as of
2026-10-31 is on no remote at all. A reviewer cloning the repo gets the code and
nothing the code reads. Worse, some products have no producer anywhere on disk --
they were written by inline session heredocs that are gone -- so even shipping the
code would not let anyone regenerate them.

This script answers, for every file the notebooks read:

    tier  SHIPPABLE   a producer lives in code/; upload the file, anyone can rebuild it
    tier  HARVEST     a producer exists only in the untracked revision/ scratch tree;
                      it must be moved into code/ (repoint paths) before it counts
    tier  ORPHAN      no producer anywhere. Either reverse-engineer one from the
                      schema or ship the file with an explicit "provenance lost" note
    tier  RAW         derives from the 144 GB per-trial tree, which cannot be hosted;
                      the notebook needs a cached intermediate instead

Matching is by BASENAME, deliberately. Paths in the notebooks are f-strings built
from a dozen different prefix variables ({REV}, {REVx}, {MAN}/revision/outputs,
_cfg.REVISION_OUT, ...) and resolving those statically is a losing game; basenames
in this project are unique enough to be the better key. A basename that resolves to
more than one file on disk is reported rather than silently picked.

USAGE
    python code/qc/audit_data_provenance.py                 # summary by tier
    python code/qc/audit_data_provenance.py --by-notebook   # what each notebook needs
    python code/qc/audit_data_provenance.py --csv out.csv   # the full table
"""
import argparse, ast, fnmatch, json, os, re, sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]              # .../Disconnection
MAN  = REPO.parent                                      # .../manuscript
SCRATCH = MAN / "revision"                              # untracked producer graveyard

DATA_EXT = {".parquet", ".csv", ".npz", ".npy", ".json", ".h5", ".zarr", ".feather", ".tsv"}
IMG_EXT = {".png", ".pdf", ".svg", ".eps", ".tif", ".tiff"}
SAVEFIG = re.compile(r"savefig|saveFig|plt\.imsave|fig\.write_image")

# Products derived from the per-trial tree, which is too large to host.
RAW_TREES = ("_perCL_trials.parquet", "_perCL.parquet")

# R writers too. And note these fire on the FILE, not the call site: a script that
# builds its output name through a helper -- 9_cosinesimilarity_lmm.R does
# write.csv(df, file.path(BASE, with_suffix("lmm_contrasts.csv"))) -- still contains the
# bare literal, so filename-in-a-writer-file is the test, not filename-in-a-write-call.
WRITE_CALLS = re.compile(r"to_parquet|to_csv|to_feather|savez|np\.save|json\.dump"
                         r"|write_parquet|write\.csv|saveRDS|write_csv|fwrite")

# Things that are code or config, not data products, however much they look like one.
SKIP = re.compile(r"^(cohort_manifest|session_stim_policy|settings|opts|params|meta)\.", re.I)

# A name built as f"{probe}_heat.npy" leaves "_heat.npy" behind once the prefix is
# stripped; so does any literal still carrying a {placeholder}. Those are fragments of
# a path, not products, and counting them inflates the orphan list with phantoms.
def is_fragment(name, on_disk):
    if "{" in name or "}" in name:
        return True
    if " " in name:                       # prose spliced into an f-string, e.g.
        return True                       # f"missing {X}.parquet" or "run section 7 first"
    return name.startswith(("_", "*")) and not on_disk


# Reference data we did not generate and will not host: the Allen CCF volume and its
# structure tree. A reviewer gets these from the Allen Institute, not from us.
EXTERNAL = {"annotation_volume_10um_by_index.npy", "structure_tree_safe_2017.csv",
            "structure_tree_safe_2017_v2.csv"}


def load_policy():
    """Per-product release decisions: ship_as_is, not_shipped, reconstruct.

    Kept as a CSV next to this script rather than a literal here, because the list is
    a record of editorial decisions -- it wants dates and reasons, and it will be
    read by people auditing the release, not only by this script.

    Returns (skip_products, skip_notebooks, ship_as_is). A ship_as_is product has no
    producer BY DECISION, so it is reported in its own tier and does not count toward
    "cannot be rebuilt": that number should mean unresolved work, not settled policy.
    """
    f = Path(__file__).with_name("release_policy.csv")
    skip_p, skip_nb, asis = {}, {}, {}
    if not f.exists():
        return skip_p, skip_nb, asis
    import csv as _csv
    lines = [l for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")]
    for row in _csv.DictReader(lines):
        d, k, pat, why = row["disposition"], row["kind"], row["pattern"], row["reason"]
        if d == "ship_as_is":
            asis[pat] = why
        elif d == "not_shipped":
            (skip_p if k == "product" else skip_nb)[pat] = why
    return skip_p, skip_nb, asis


def resolves_to(name, producer_index):
    """Producers that write `name`, including under an f-string prefix.

    build_activation_events.py writes np.save(SH / f"{tag}_snip_real.npy"), so the
    index holds the fragment "_snip_real.npy" while the notebook reads the resolved
    "snip_real.npy". Matching only on equality put 4.2 GB in the orphan pile that in
    fact has a producer, so a fragment ending in "_<name>" counts as a hit.
    """
    if name in producer_index:
        return producer_index[name]
    tail = "_" + name
    for frag, who in producer_index.items():
        if frag.startswith(("_", "*")) and frag.endswith(tail.lstrip("_")) and frag != name:
            if frag.endswith(tail) or frag.lstrip("*") == tail:
                return who
    # Runtime-assembled names: "popclass_glmm_anova_*.csv" written by an R sprintf
    # matches the real "popclass_glmm_anova_phasic_slope.csv" on disk. Checked last so
    # an exact producer always wins over a pattern.
    hits = [(frag, who) for frag, who in producer_index.items()
            if "*" in frag and fnmatch.fnmatch(name, frag)]
    if hits:
        # most specific wins: the pattern with the most literal (non-wildcard) text
        hits.sort(key=lambda kv: -len(kv[0].replace("*", "")))
        return hits[0][1]
    return None


def nb_sources(p):
    """Yield the source of each code cell, or the whole file for a .py."""
    if p.suffix in (".py", ".R", ".r"):      # .R too: the cosine and OFF models are R
        yield p.read_text(errors="replace")
        return
    try:
        nb = json.loads(p.read_text(errors="replace"))
    except Exception:
        return
    for c in nb.get("cells", []):
        if c.get("cell_type") == "code":
            yield "".join(c.get("source", []))


# A name is assembled at runtime in three different ways across this repo, and until
# 2026-11-02 only the first was understood:
#   python   f"pvalues_baseline_{state}_{stim}.csv"
#   R        sprintf("popclass_glmm_anova_%s%s.csv", cls, OUT_SUFFIX)
#   R        paste0("popclass_glmm_contrasts", OUT_SUFFIX, ".csv")
# The %s form and the paste0 form both read as "writes nothing anyone reads", which
# wrongly put 5_baselineslog_lmm.R and 8_unit_classes_glmm.R on the orphan list even
# though figS10 and fig4_popclass read their outputs by name. Producers are therefore
# ALSO indexed as glob patterns, matched against real filenames in resolves_to().
PLACEHOLDER = re.compile(r"\{[^}]*\}|%[-+ #0]*\d*(?:\.\d+)?[sdifgeExX]")
PASTE = re.compile(r"\bpaste0?\s*\(([^()]*)\)")
LITERAL = re.compile(r'^\s*["\'](.*)["\']\s*$', re.S)


def pattern_ok(pat):
    """Reject patterns too permissive to identify a producer.

    `9_cosinesimilarity_lmm.R` contains a bare "*.csv"; indexed as a producer pattern
    it claims every CSV in the repo, which is worse than no match at all. Require a
    real literal stem, and drop prose that merely contains a star.
    """
    if " " in pat or "\t" in pat:
        return False
    # Path(".csv").stem is ".csv", not "", so a bare "*.csv" would pass a naive check.
    lit = pat.replace("*", "")
    suffix = Path(pat.replace("*", "x")).suffix
    stem = lit[:-len(suffix)] if suffix and lit.endswith(suffix) else lit
    return len(stem) >= 3


def as_pattern(base):
    """Runtime-substituted name -> glob pattern, or None if nothing was substituted."""
    if not PLACEHOLDER.search(base):
        return None
    pat = re.sub(r"\*+", "*", PLACEHOLDER.sub("*", base))
    if Path(pat.replace("*", "x")).suffix not in DATA_EXT:
        return None
    return pat if pattern_ok(pat) else None


def paste_patterns(src):
    """Names built by R's paste0()/paste(): join the literals, star the variables."""
    out = set()
    for m in PASTE.finditer(src):
        parts = []
        for arg in m.group(1).split(","):
            lit = LITERAL.match(arg)
            parts.append(lit.group(1) if lit else "*")
        joined = re.sub(r"\*+", "*", "".join(parts)).rsplit("/", 1)[-1]
        if "*" not in joined:
            continue                       # fully literal: the normal scan has it
        if Path(joined.replace("*", "x")).suffix in DATA_EXT and pattern_ok(joined):
            out.add(joined)
    return out


def referenced_names(src, patterns=False):
    """Basenames of data files a source text reads or writes.

    Deliberately regex rather than AST: half these cells are f-strings spliced from
    variables that only exist at runtime, so an AST walk sees no constant to read.

    `patterns` additionally yields glob forms for runtime-assembled names. It is set
    only when indexing PRODUCERS, so the product and notebook-needs tallies -- which
    count real files -- are unchanged by it.
    """
    out = set()
    for m in re.finditer(r'["\']([^"\'\n]{0,200}?)["\']', src):
        s = m.group(1)
        if "*" in s:                                    # glob pattern, keep the tail
            s = s.split("*")[-1]
            if s.startswith("_") and s.endswith(".parquet"):
                out.add("*" + s)
            continue
        base = s.rsplit("/", 1)[-1]
        if patterns:
            pat = as_pattern(base)
            if pat and not SKIP.match(pat):
                out.add(pat)
        # f"{tag}_snip_real.npy" -> "_snip_real.npy": drop the runtime placeholder so
        # the literal part can be matched against what a notebook reads back.
        base = re.sub(r"\{[^}]*\}", "", base)
        if Path(base).suffix in DATA_EXT and not SKIP.match(base):
            out.add(base)
    if patterns:
        out |= {q for q in paste_patterns(src) if not SKIP.match(q)}
    return out


def index_disk():
    """basename -> [paths] over the places products actually live."""
    idx = defaultdict(list)
    roots = [MAN / "revision" / "outputs", REPO / "data", MAN / "revision" / "cache"]
    for r in roots:
        if not r.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(r):
            dirnames[:] = [d for d in dirnames if not d.startswith((".", "__"))]
            for fn in filenames:
                if Path(fn).suffix in DATA_EXT:
                    idx[fn].append(Path(dirpath) / fn)
    return idx


def index_producers(root, label):
    """basename -> [scripts under `root` that WRITE it]."""
    idx = defaultdict(list)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if not d.startswith((".", "__")) and not d.startswith("_backup")]
        for fn in filenames:
            if not fn.endswith((".py", ".ipynb", ".R", ".r")):
                continue     # the cosine LMM is R, and it writes lmm_contrasts.csv
            p = Path(dirpath) / fn
            if p.resolve() == Path(__file__).resolve():   # this file names every
                continue                                  # product it reports on
            try:
                text = "".join(nb_sources(p))
            except Exception:
                continue
            if not WRITE_CALLS.search(text):
                continue
            for name in referenced_names(text, patterns=True):
                idx[name].append((label, p))
    return idx


def figure_makers():
    """Scripts and notebooks that write an image, with the images and data each names.

    The published figures come from code/figures/figN_*.py; the revision-reply panels
    are drawn inside notebooks instead. Both count as figure makers here, because the
    question this answers -- "what produced the panel printed in the paper?" -- does
    not care which of the two shapes the producer has.
    """
    out = []
    roots = [REPO / "code" / "figures", REPO / "code" / "tables",
             REPO / "code" / "analysis", REPO / "notebooks"]
    for root in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.suffix not in (".py", ".ipynb"):
                continue
            if any(part.startswith(("_backup", ".", "__")) for part in p.parts):
                continue
            text = "".join(nb_sources(p))
            if not SAVEFIG.search(text):
                continue
            imgs, data = set(), set()
            for m in re.finditer(r'["\']([^"\'\n]{0,200}?)["\']', text):
                base = re.sub(r"\{[^}]*\}", "", m.group(1).rsplit("/", 1)[-1])
                if Path(base).suffix in IMG_EXT:
                    imgs.add(base)
            data = {n for n in referenced_names(text)}
            out.append((p.relative_to(REPO), sorted(imgs), sorted(data)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--by-notebook", action="store_true")
    ap.add_argument("--chain", action="store_true",
                    help="figure maker -> images it writes -> data it reads")
    ap.add_argument("--csv")
    args = ap.parse_args()

    notebooks = sorted(
        p for p in (REPO / "notebooks").rglob("*.ipynb")
        if ".ipynb_checkpoints" not in p.parts
        and not any(part.startswith("_backup") for part in p.parts)
    )

    skip_prod, skip_nb, ship_asis = load_policy()
    notebooks = [nb for nb in notebooks if str(nb.relative_to(REPO)) not in skip_nb]

    disk = index_disk()
    prod_repo = index_producers(REPO / "code", "repo")
    prod_scratch = index_producers(SCRATCH, "scratch") if SCRATCH.exists() else {}

    needs = defaultdict(set)                            # basename -> {notebook rel paths}
    for nb in notebooks:
        for src in nb_sources(nb):
            for name in referenced_names(src):
                needs[name].add(str(nb.relative_to(REPO)))

    rows, fragments = [], 0
    for name in sorted(needs):
        paths = disk.get(name, [])
        if is_fragment(name, bool(paths)):
            fragments += 1
            continue
        size = sum(p.stat().st_size for p in paths[:1]) if paths else 0
        made_in_repo = resolves_to(name, prod_repo)
        made_in_scratch = resolves_to(name, prod_scratch)
        if name in skip_prod:
            tier = "NOT_SHIPPED"
        elif name in ship_asis:
            tier = "SHIP_AS_IS"
        elif name in EXTERNAL:
            tier = "EXTERNAL"
        elif name.startswith("*") or name.endswith(RAW_TREES):
            tier = "RAW"
        elif made_in_repo:
            tier = "SHIPPABLE"
        elif made_in_scratch:
            tier = "HARVEST"
        else:
            tier = "ORPHAN"
        rows.append(dict(
            name=name, tier=tier, size=size, n_readers=len(needs[name]),
            on_disk=len(paths),
            producer=";".join(str(p.relative_to(MAN)) for _, p in
                              (made_in_repo or made_in_scratch or [])[:3]),
            readers=";".join(sorted(needs[name])),
        ))

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print(f"wrote {args.csv}")

    if args.chain:
        tier_of = {r["name"]: r["tier"] for r in rows}
        for path, imgs, data in figure_makers():
            tiers = {tier_of.get(d) for d in data} - {None}
            blocked = tiers & {"ORPHAN", "RAW"}
            print(f"\n{'!! ' if blocked else '   '}{path}")
            for i in imgs[:8]:
                print(f"      writes  {i}")
            if len(imgs) > 8:
                print(f"      writes  ... and {len(imgs) - 8} more")
            for d in data:
                t = tier_of.get(d)
                if t and t != "SHIPPABLE":
                    print(f"      reads   [{t:11s}] {d}")
        return

    if args.by_notebook:
        by_nb = defaultdict(list)
        for r in rows:
            for nb in r["readers"].split(";"):
                by_nb[nb].append(r)
        for nb in sorted(by_nb):
            bad = [r for r in by_nb[nb] if r["tier"] != "SHIPPABLE"]
            flag = "OK " if not bad else f"{len(bad):2d} blocked"
            print(f"{flag}  {nb}")
            for r in sorted(bad, key=lambda r: r["tier"]):
                print(f"           [{r['tier']:9s}] {r['name']}")
        return

    def human(n):
        for u in ("B", "K", "M", "G"):
            if n < 1024 or u == "G":
                return f"{n:.0f}{u}" if u == "B" else f"{n:.1f}{u}"
            n /= 1024

    order = ["ORPHAN", "HARVEST", "RAW", "EXTERNAL", "NOT_SHIPPED", "SHIP_AS_IS",
             "SHIPPABLE"]
    for tier in order:
        sub = [r for r in rows if r["tier"] == tier]
        if not sub:
            continue
        tot = sum(r["size"] for r in sub)
        print(f"\n=== {tier}  ({len(sub)} products, {human(tot)}) ===")
        for r in sorted(sub, key=lambda r: -r["size"]):
            miss = "" if r["on_disk"] else "  !! NOT ON DISK"
            prod = f"  <- {r['producer'].split(';')[0]}" if r["producer"] else ""
            print(f"  {human(r['size']):>7}  {r['n_readers']:3d} readers  "
                  f"{r['name']}{prod}{miss}")

    print(f"\n{len(notebooks)} notebooks, {len(rows)} distinct data products "
          f"({fragments} path fragments ignored)")
    print(f"policy (code/qc/release_policy.csv): {len(skip_prod)} products and "
          f"{len(skip_nb)} notebooks not shipped, {len(ship_asis)} shipped as-is")
    blocked = [r for r in rows if r["tier"] in ("ORPHAN", "RAW")]
    print(f"{len(blocked)} products cannot be rebuilt by a reviewer today")


if __name__ == "__main__":
    main()
