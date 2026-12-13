"""
Build per-region PSTH parquet caches from raw per-cluster averaged CSVs.

Reads all *_perCL_avg.parquet files in a single pass, applies region-grouping
rules for both cortical and subcortical regions, and writes one parquet per
region into separate cortex/ and subcort/ subdirectories. The figure script
(fig3_psth_lfp.py) reads these parquets — never the raw per-probe files.

Note the region grouping here is NOT the same as the `region_base` column that
prep_PSTHs writes. `extract_region_base` was written for cortex, where it pools layers
correctly; subcortical labels "pass through unchanged", which leaves LSc/LSr unpooled,
SCdg..SCzo unpooled, and collapses CA1/CA2/CA3 to "CA" (its regex strips trailing
digits). This script re-derives grouping from the `histology` column, which retains the
full label, so it is the authoritative subcortical grouping. Do not replace it by
filtering the per-probe files on region_base.

This combines what used to be two separate cache builders (build_cortex_cache.py
and build_subcort_cache.py) into one script that processes each input file once.

Inputs:
    DATA_ROOT/disco-per-cl/psths/*_perCL_avg.parquet

Outputs:
    data/processed/psth_cache/cortex/group_<REGION>.parquet
    data/processed/psth_cache/subcort/group_<REGION>.parquet
    data/processed/psth_cache/meta.json

The signature-based skip covers both the grouping rules AND the input inventory, so new
or changed per-probe files force a rebuild. Use FORCE_REBUILD=True to rebuild regardless.
DATA_ROOT can be overridden via DISCOFLOW_DATA_ROOT.
"""

import gc
import glob
import sys
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # code/ on path
import cohort

# ─── Paths ────────────────────────────────────────────────────────────────
DATA_ROOT = Path(os.environ.get(
    "DISCOFLOW_DATA_ROOT",
    "/Volumes/npx_nfs/shared_s3",
))
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import PSTH_DIR, PSTH_SIBLINGS, PSTH_CACHE   # DISCO_ARTIFACT switches these
AVG_GLOB = str(PSTH_DIR / "*_perCL_avg.parquet")

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PSTH_CACHE

FORCE_REBUILD = False

# ─── Schema ───────────────────────────────────────────────────────────────
SUBJ_COL = "subject_expt_probe"
CLUST_COL = "cluster_ids"
HISTO_COL = "histology"
BIN_COL = "bin_time"
STATE_COL = "state"
STIM_COL = "stimulus"

METRIC_COLS = ["fr_hz", "fr_bs", "fr_norm"]
EXTRA_COLS = ["depth", "region_base", "baseline_hz", "fr_raw_hz"]
REQUIRED = [SUBJ_COL, CLUST_COL, HISTO_COL, BIN_COL, STATE_COL, STIM_COL]

# ─── Region grouping rules ────────────────────────────────────────────────
# Cortex: layer-pooling — VISp matches VISp1, VISp2/3, ..., VISp6b.
# Specific patterns (VISpm, VISam) listed before general (VISp, VISa) so the
# specific rule wins via first-match-wins logic in assign_region_group.
CORTEX_RULES = {
    "VISpm": [r"^VISpm"],
    "VISam": [r"^VISam"],
    "VISp":  [r"^VISp"],
    "VISa":  [r"^VISa"],
    "VISl":  [r"^VISl"],
    "VISrl": [r"^VISrl"],
    "RSP":   [r"^RSP"],
    "MOp":   [r"^MOp"],
    "MOs":   [r"^MOs"],
    "ACA":   [r"^ACA"],
    "SSp":   [r"^SSp"],
}

# Subcortical: mostly single-region matches, no layer pooling.
SUBCORT_RULES = {
    # hippocampal
    "CA1":  [r"^CA1"],   "CA2":  [r"^CA2"],   "CA3":  [r"^CA3"],
    "DG":   [r"^DG"],    "HPF":  [r"^HPF"],   "SUB":  [r"^SUB"],
    "POST": [r"^POST"],
    # basal ganglia
    "CP":   [r"^CP"],    "SNr":  [r"^SNr"],   "SNc":  [r"^SNc"],
    "LS":   [r"^LS"],    "STR":  [r"^STR"],   "GP":   [r"^GP"],
    "PAL":  [r"^PAL"],   "SF":   [r"^SF$"],
    # midbrain / brainstem
    "MB":   [r"^MB"],    "VTA":  [r"^VTA"],   "SC":   [r"^SC(?!O)"],
    "MRN":  [r"^MRN"],   "IC":   [r"^IC"],    "APN":  [r"^APN"],
    "PPT":  [r"^PPT"],   "RN":   [r"^RN"],    "RPF":  [r"^RPF"],
    "PAG":  [r"^PAG"],   "NOT":  [r"^NOT"],   "NPC":  [r"^NPC"],
    "CS":   [r"^CS$"],   "PRNc": [r"^PRNc"],  "P":    [r"^P$"],
    # thalamus
    "LP":   [r"^LP$"],   "MD":   [r"^MD$"],   "VAL":  [r"^VAL"],
    "PO":   [r"^PO$"],   "LG":   [r"^LG"],    "MG":   [r"^MG"],
    "VPM":  [r"^VPM"],   "VPL":  [r"^VPL"],   "LD":   [r"^LD$"],
    "RT":   [r"^RT$"],   "VM":   [r"^VM$"],   "CL":   [r"^CL$"],
    "CM":   [r"^CM$"],   "PF":   [r"^PF$"],   "PCN":  [r"^PCN"],
    "CUN":  [r"^CUN"],   "PVT":  [r"^PVT"],
    # cerebellum
    "CUL":  [r"^CUL"],   "CENT": [r"^CENT"],  "CB":   [r"^CB"],
    # other
    "ZI":   [r"^ZI"],    "LH":   [r"^LH$"],   "MH":   [r"^MH$"],
}

TIERS = {"cortex": CORTEX_RULES, "subcort": SUBCORT_RULES}

# Subcortical FAMILY, one level coarser than region_group. 10_subcx_cos_lmm.R filters on it
# (THAL_FAMS = Thal_FO/Thal_HO, BS_FAMS = BS), so the cosine producers must emit it: the
# pre-2026 out-of-repo producer did, the DISCO_COSINE_TIER port did not, and the LMM failed
# with "'match' requires vector arguments" -- R resolving the absent column to stats::family.
#
# Membership is identical to figures/fig3_psth.py FAMILIES, which orders the per-family fig3
# panels; only the labels differ (fig3 uses filename ids). Verified against the pre-fix
# product: Thal_FO, Thal_HO and CB match exactly, BG/BS/Other are supersets with no region
# reassigned. Keep the two in step. Note CUN is BRAINSTEM here, despite sitting under the
# "thalamus" comment in SUBCORT_RULES above.
SUBCORT_FAMILIES = {
    "HPF":     ["CA1", "CA2", "CA3", "DG", "SUB", "POST", "HPF"],
    "BG":      ["CP", "SNr", "SNc", "LS", "GP", "PAL", "SF"],
    "Thal_HO": ["LP", "MD", "VAL", "PO", "PF", "CL", "CM", "VM", "LD", "PCN", "PVT", "RT"],
    "Thal_FO": ["LG", "MG", "VPM", "VPL"],
    "BS":      ["SC", "MRN", "PAG", "IC", "APN", "VTA", "RN", "NPC", "MB",
                "PPT", "RPF", "CS", "PRNc", "P", "NOT", "CUN"],
    "CB":      ["CUL", "CENT", "CB"],
    "Other":   ["ZI", "LH", "MH"],
}
FAMILY_OF = {r: f for f, rs in SUBCORT_FAMILIES.items() for r in rs}


def assign_family(region_series):
    """region_group -> subcortical family, '' where unmapped (cortex regions, blanks)."""
    return region_series.astype(str).str.strip().map(FAMILY_OF).fillna("")


# ─── Region assignment ────────────────────────────────────────────────────
def assign_region_group(histo_series, rules):
    """First-match-wins assignment of each row to a region group, or '' if no match."""
    s = histo_series.astype(str).str.strip()
    out = pd.Series("", index=s.index, dtype=object)
    unassigned = pd.Series(True, index=s.index)
    for grp, pats in rules.items():
        if not unassigned.any():
            break
        mask = pd.Series(False, index=s.index)
        for pat in pats:
            mask |= s.str.match(pat, na=False)
        take = mask & unassigned
        out.loc[take] = grp
        unassigned.loc[take] = False
    return out


# ─── Cache signature ──────────────────────────────────────────────────────
def input_inventory():
    """(name, size, mtime) for every input file — what makes the signature input-aware."""
    return sorted(
        (os.path.basename(f), os.path.getsize(f), int(os.path.getmtime(f)))
        for f in glob.glob(AVG_GLOB)
    )


def compute_signature():
    """Hash the grouping rules AND the input inventory.

    Hashing only the rules meant the cache was considered current whenever the rules had
    not changed — so after the per-probe files were regenerated this script printed
    "Cache up to date" and returned, leaving a cache built from the previous run. The
    inputs have to be part of the signature or the skip is a staleness bug.
    """
    payload = {
        "tiers": {tier: rules for tier, rules in TIERS.items()},
        "metrics": METRIC_COLS,
        "extras": EXTRA_COLS,
        "inputs": input_inventory(),
    }
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cache_is_current(meta_path, signature):
    if not meta_path.exists():
        return False
    try:
        old = json.loads(meta_path.read_text())
        return old.get("signature") == signature
    except Exception:
        return False


# ─── Main ─────────────────────────────────────────────────────────────────
def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for tier in TIERS:
        (CACHE_DIR / tier).mkdir(exist_ok=True)

    meta_path = CACHE_DIR / "meta.json"
    signature = compute_signature()

    if not FORCE_REBUILD and cache_is_current(meta_path, signature):
        print(f"Cache up to date at {CACHE_DIR}")
        print("Set FORCE_REBUILD=True to rebuild.")
        return

    # The cache is deliberately the SUPERSET of every cohort: build_psth_cache does no
    # cross-probe computation, so a published probe's rows are identical with or without
    # the added animals present. Cohort is applied at READ time (config.select_cohort).
    # Building a scoped cache would put two different caches at one path.
    if cohort.COHORT != "extended":
        raise SystemExit(
            f"DISCO_COHORT={cohort.COHORT!r} but the psth cache is cohort-invariant.\n"
            "Build it unscoped (the full 31-animal superset) and filter at read time:\n"
            "    from config import select_cohort\n"
            "    df = select_cohort(df)\n"
            "The frozen published cache is at data/processed/psth_cache_published179_frozen."
        )

    avg_files = sorted(glob.glob(AVG_GLOB))
    if not avg_files:
        raise RuntimeError(f"No avg files found at: {AVG_GLOB}")

    # Vet every input against cohort.py. The glob is unfiltered, so without this an
    # excluded animal (Rambo) or a stray experiment (discoflow-day3, a different
    # experiment) reappearing in psths/ would enter the cache unnoticed.
    vetted, skipped, unknown = [], [], []
    for f in avg_files:
        subject, expt, _ = cohort.split_probe_key(os.path.basename(f))
        prov = cohort.provenance(subject)
        if prov == "excluded":
            skipped.append((os.path.basename(f), f"excluded animal ({subject})"))
        elif prov == "unknown":
            unknown.append((os.path.basename(f), f"unknown animal ({subject})"))
        elif expt not in cohort.EXPERIMENTS:
            unknown.append((os.path.basename(f), f"experiment not in cohort ({expt})"))
        else:
            vetted.append(f)
    if unknown:
        print(f"\n{len(unknown)} input file(s) not accounted for in cohort.py:")
        for name, why in unknown:
            print(f"    {name}: {why}")
        raise SystemExit(
            "Refusing to build. Add them to cohort.py (SUBJECTS_ADDED / EXCLUDED) "
            "so the cache membership stays traceable."
        )
    for name, why in skipped:
        print(f"  skip {name}: {why}")
    avg_files = vetted

    n_pub = sum(1 for f in avg_files if cohort.in_published(os.path.basename(f)))
    subs = {cohort.split_probe_key(os.path.basename(f))[0] for f in avg_files}
    print(f"Found {len(avg_files)} avg files  "
          f"({n_pub} published + {len(avg_files) - n_pub} added, {len(subs)} animals)")

    # Verify schema against the first file (parquet metadata only — no data read)
    import pyarrow.parquet as pq
    test_cols = pq.ParquetFile(avg_files[0]).schema_arrow.names
    test_df = pd.DataFrame(columns=test_cols)
    for c in REQUIRED + METRIC_COLS:
        assert c in test_df.columns, (
            f"Missing column {c!r}. Have: {test_df.columns.tolist()}"
        )
    keep_cols = list(dict.fromkeys(
        REQUIRED + METRIC_COLS + [c for c in EXTRA_COLS if c in test_df.columns]
    ))

    # Buckets: tier → region → list of dataframes
    buckets = {tier: {g: [] for g in rules} for tier, rules in TIERS.items()}
    failures = []
    n_relabelled = {}
    n_total = 0
    n_kept = {tier: 0 for tier in TIERS}

    for i, path in enumerate(avg_files, 1):
        try:
            df = pd.read_parquet(path, columns=keep_cols)
            n_total += len(df)
            df[STATE_COL] = df[STATE_COL].astype(str).str.strip()
            df[STIM_COL] = df[STIM_COL].astype(str).str.strip().str.lower()

            # Relabel stimuli that are not comparable across the cohort. Doing this
            # HERE, once, rather than in each of the ~12 consumers, is deliberate: a row
            # that never carries the label "click" cannot be pooled into a click figure
            # by a consumer that does not filter. See cohort.STIMULUS_RENAMES for what
            # these events actually are and how it was verified.
            #   click -> fast_isi_click   (2.087 s train, not the 15-17 s design)
            #   tone  -> omission         (a withheld click, i.e. silence)
            # Renamed, not dropped: the rows stay available for the train/omission
            # analyses, and every consumer filtering on ["flash","click","puff"]
            # ignores them by construction.
            subject, _, _ = cohort.split_probe_key(os.path.basename(path))
            if subject in cohort.FAST_ISI:
                before = df[STIM_COL].copy()
                df[STIM_COL] = cohort.rename_stimuli(subject, df[STIM_COL])
                for old_lab, new_lab in cohort.STIMULUS_RENAMES.items():
                    n = int((before == old_lab).sum())
                    if n:
                        k = (subject, f"{old_lab} -> {new_lab}")
                        n_relabelled[k] = n_relabelled.get(k, 0) + n

            # Assign each row to at most one tier (rules are mutually exclusive
            # in practice — cortex labels don't match subcort patterns and
            # vice versa).
            for tier, rules in TIERS.items():
                df["_region_group"] = assign_region_group(df[HISTO_COL], rules)
                assigned = df[df["_region_group"] != ""]
                if assigned.empty:
                    continue
                n_kept[tier] += len(assigned)
                for g, sub in assigned.groupby("_region_group", sort=False):
                    buckets[tier][g].append(sub)
        except Exception as e:
            print(f"  FAIL {os.path.basename(path)}: {e}")
            failures.append((os.path.basename(path), repr(e)))

        if i % 50 == 0:
            gc.collect()
            kept_str = " ".join(f"{tier}:{n_kept[tier]:,}" for tier in TIERS)
            print(f"  {i}/{len(avg_files)} files | total:{n_total:,} | {kept_str}")

    print(f"\nTotal: {n_total:,} rows scanned")
    if n_relabelled:
        print("  relabelled non-comparable stimuli (cohort.STIMULUS_RENAMES):")
        for (subj, how), n in sorted(n_relabelled.items()):
            print(f"      {subj:24s} {how:28s} {n:>10,} rows")

    # Write parquet per region per tier
    written = {tier: {} for tier in TIERS}
    for tier, rules in TIERS.items():
        out_dir = CACHE_DIR / tier
        for g in rules:
            if not buckets[tier][g]:
                continue
            df_g = pd.concat(buckets[tier][g], ignore_index=True)
            outpath = out_dir / f"group_{g}.parquet"
            df_g.to_parquet(outpath, index=False, compression="zstd")
            written[tier][g] = str(outpath.relative_to(REPO_ROOT))
            print(f"  {tier}/{g:6s}  {df_g.shape[0]:>9,} rows  →  "
                  f"{outpath.relative_to(CACHE_DIR)}")

    # Discover states actually present
    states_found = set()
    for tier in TIERS:
        for g, p in written[tier].items():
            pq = pd.read_parquet(REPO_ROOT / p, columns=[STATE_COL])
            states_found |= set(pq[STATE_COL].dropna().unique())

    # Save meta
    meta = {
        "signature": signature,
        "tiers": {
            tier: {
                "groups": sorted(written[tier].keys()),
                "paths": written[tier],
            }
            for tier in TIERS
        },
        "states": sorted(states_found),
        # Who is in this cache. The signature is only a hash, so without this there is
        # no way to ask a cache on disk which cohort it was built from.
        "cohort": {
            "name": "superset",
            "n_probes": len(avg_files),
            "n_probes_published": n_pub,
            "n_probes_added": len(avg_files) - n_pub,
            "n_subjects": len(subs),
            "read_time_filter": "config.select_cohort / DISCO_COHORT",
            "stimuli_relabelled_at_build": {
                "why": "same label, different stimulus; renamed so no consumer can pool "
                       "them into a published comparison by omission",
                "map": {"click": "fast_isi_click", "tone": "omission"},
                "applies_to": sorted(cohort.FAST_ISI),
                "rows_by_animal": {f"{k[0]} {k[1]}": v for k, v in n_relabelled.items()}            },
        },
        "inputs": input_inventory(),
        "schema": {
            "subj_col": SUBJ_COL,
            "clust_col": CLUST_COL,
            "histo_col": HISTO_COL,
            "bin_col": BIN_COL,
            "state_col": STATE_COL,
            "stim_col": STIM_COL,
            "metric_cols": METRIC_COLS,
            "group_col": "_region_group",
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    if failures:
        # A cache silently missing a few probes is worse than no cache: every figure
        # built on it would be quietly short of neurons.
        print(f"\n{len(failures)} input file(s) FAILED — cache is incomplete:")
        for name, err in failures:
            print(f"    {name}: {err}")
        print("Refusing to report success. Fix the inputs and rebuild.")
        sys.exit(1)

    print(f"\nDONE. Cache written to {CACHE_DIR}")
    print(f"States: {sorted(states_found)}")
    for tier in TIERS:
        empty = [g for g in TIERS[tier] if g not in written[tier]]
        print(f"  {tier}: {len(written[tier])} groups written, "
              f"{len(empty)} empty ({empty if empty else '—'})")


if __name__ == "__main__":
    main()