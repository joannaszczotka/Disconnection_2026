#!/usr/bin/env python
"""
Stage the NFS per-trial products into the repo tree, where the R analysis layer reads them.

Two R scripts read repo-relative directories that NO script populated -- the recipe lived
only in data/r_stats/off_lmm/inputs/README.md as "drop the four prepared files into the
subfolders below". So a masked rerun produced every upstream product and then failed on
missing inputs:

    10_subcx_cos_lmm.R          PROCESSED/cosine_curves/{cosine_hybrid_subcort,
                                cosine_wake_template_subcort}/
    fig4_cosine.py, figS19a,    PROCESSED/cosine_curves/{cosine_hybrid,
    build_cos_for_r.py          cosine_wake_template_crossstate}/
    11_OFF_class_BH_slope_lmm.R R_STATS/off_lmm/inputs/{cosine_hybrid_per_trial,
                                off_truncation_aligned,population_classes_v14_200ms_per_trial}/

The cortex/subcort split is the DISCO_COSINE_TIER port: build_cosine.py and
build_cosine_wake_template.py now emit a `_subcort` suffixed directory for the subcortical
tier, and 10_subcx_cos_lmm.R reads that pair -- not the cortex pair, which this docstring
used to claim. Staging only the cortex pair left the subcortical LMM failing on a missing
input after its six-hour producer had run correctly.

Artifact-aware: sources come from config.PSTH_DIR, destinations from config.PROCESSED /
config.R_STATS, so raw stages to the published locations and masked to artifact_masked/.

The OFF detector arm is pinned: `off_truncation_aligned__quantile_fixed`, matching the
2026-09-18 raw staging (see its PROVENANCE.txt for why quantile_fixed and not
quantile_pertrial -- the per-trial threshold tracked sleep depth and inverted OFF
detectability). Staging a different arm silently changes Table S10.
"""
import shutil, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PSTH_DIR, PROCESSED, R_STATS, ARTIFACT

OFF_ARM = "off_truncation_aligned__quantile_fixed"

# (source dir under PSTH_DIR, dest dir, [files])
JOBS = [
    ("cosine_hybrid", PROCESSED / "cosine_curves" / "cosine_hybrid",
     ["cosine_curves.csv", "time_grid.csv", "progress.txt"]),
    ("cosine_wake_template_crossstate", PROCESSED / "cosine_curves" / "cosine_wake_template_crossstate",
     ["cosine_curves.csv", "time_grid.csv", "progress.txt"]),
    # Subcortical tier -- the pair 10_subcx_cos_lmm.R actually reads. Assembled from shards
    # by the producers, so there is no progress.txt to carry across.
    ("cosine_hybrid_subcort", PROCESSED / "cosine_curves" / "cosine_hybrid_subcort",
     ["cosine_curves.csv", "time_grid.csv"]),
    ("cosine_wake_template_subcort", PROCESSED / "cosine_curves" / "cosine_wake_template_subcort",
     ["cosine_curves.csv", "time_grid.csv"]),
    ("cosine_hybrid_per_trial", R_STATS / "off_lmm" / "inputs" / "cosine_hybrid_per_trial",
     ["per_trial_cosine.csv", "time_grid.csv"]),
    (OFF_ARM, R_STATS / "off_lmm" / "inputs" / "off_truncation_aligned",
     ["per_trial.csv", "time_courses.csv", "time_grid.csv"]),
    ("population_classes_v14_200ms_per_trial",
     R_STATS / "off_lmm" / "inputs" / "population_classes_v14_200ms_per_trial",
     ["per_trial.csv"]),
]


# Dirs whose cosine_curves.csv must carry a `family` column (10_subcx_cos_lmm.R filters on
# THAL_FAMS/BS_FAMS). The out-of-repo producer emitted it; the DISCO_COSINE_TIER port did
# not, so products assembled before that fix have `region` but no `family`, and the LMM dies
# with "'match' requires vector arguments" -- R resolving the absent column to stats::family.
# family is a pure function of region, so deriving it here is exactly equivalent to
# re-running the six-hour producer, and it is a no-op once the emitted column is present.
NEEDS_FAMILY = ("cosine_hybrid_subcort", "cosine_wake_template_subcort")


def backfill_family(dest):
    import pandas as pd
    from build_psth_cache import FAMILY_OF
    fp = dest / "cosine_curves.csv"
    if not fp.exists():
        return
    d = pd.read_csv(fp)
    if "family" in d.columns:
        print(f"    family: already present ({d.family.nunique()} values)")
        return
    if "region" not in d.columns:
        print("    !! no `region` column -- cannot derive family"); return
    fam = d["region"].astype(str).str.strip().map(FAMILY_OF)
    unmapped = sorted(d.loc[fam.isna(), "region"].astype(str).unique())
    if unmapped:
        print(f"    !! {len(unmapped)} region(s) have no family: {unmapped}")
    cols = list(d.columns)
    d.insert(cols.index("region") + 1, "family", fam.fillna(""))
    d.to_csv(fp, index=False)
    print(f"    family: derived for {len(d):,} rows -> "
          f"{dict(d.family.value_counts())}")


def main():
    print(f"DISCO_ARTIFACT={ARTIFACT}\n  src  {PSTH_DIR}\n  dest {PROCESSED} | {R_STATS}\n")
    staged = missing = 0
    for src_name, dest, files in JOBS:
        src = PSTH_DIR / src_name
        if not src.is_dir():
            print(f"  !! source missing: {src}"); missing += 1; continue
        dest.mkdir(parents=True, exist_ok=True)
        for fn in files:
            s = src / fn
            if not s.exists():
                # progress.txt is cosmetic; the CSVs are not
                lvl = "   (optional)" if fn == "progress.txt" else "  !! REQUIRED"
                print(f"{lvl} absent: {src_name}/{fn}")
                if fn != "progress.txt":
                    missing += 1
                continue
            shutil.copy2(s, dest / fn)
            staged += 1
            print(f"  staged {src_name}/{fn}  ({s.stat().st_size/1e6:.1f} MB)")
        (dest / "PROVENANCE.txt").write_text(
            f"Staged {time.strftime('%Y-%m-%d %H:%M')} by stage_r_inputs.py\n"
            f"DISCO_ARTIFACT={ARTIFACT}\nSource: {src}\n"
            + (f"OFF detector arm pinned to quantile_fixed.\n" if src_name == OFF_ARM else ""))
        if src_name in NEEDS_FAMILY:
            backfill_family(dest)
    print(f"\n  {staged} files staged, {missing} required sources missing")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
