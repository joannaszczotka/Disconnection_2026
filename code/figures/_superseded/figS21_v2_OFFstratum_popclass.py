"""

NOT the shipping figure (JS, 2026-10-28): the popclass supplement ships as
figS21_OFFonset_popclass.py, which groups on OFF ONSET BIN. This stratum-based version
is kept as the control that answers the reference-contamination objection -- its
reference is `clean + pre_only` rather than `~has_truncating_off` -- but the onset-bin
grouping is the one that reads. Note the cosine supplement went the OTHER way: there
the v2/stratum version (figS20b_v2) is what ships, inside the S18 composite.

figS20 **V2** — population-class composition by OFF stratum (NREM cortex).

Side-by-side alternative to figS21_OFFonset_popclass.py, which is left untouched. The
Sankey renderer, class colours and labels are IMPORTED from the original, so the only
thing that differs is how trials are grouped.

WHY (same two reasons as figS20b_v2):
  1. The original's reference is `~has_truncating_off` -- trials with no OFF onsetting
     50-200 ms. Only 4.4% of those have no OFF at all (19.6% under oo_threshold); the
     rest average 2-3 OFFs elsewhere in the trial. The class composition is therefore
     being compared against trials that also had OFFs.
  2. Three onset bins cannot express an OFF that was already underway at the stimulus.
     Those split into two opposite cases -- released before the response (+2.23 Hz) and
     still covering it (+0.54 Hz) -- against +1.41 for no OFF.

Reference here = `clean` + `pre_only` (no OFF from the stimulus onward).

Inputs   data/r_stats/off_qf/off_lmm/inputs/off_truncation_aligned/per_trial.csv
         data/r_stats/off_lmm/inputs/population_classes_v14_200ms_per_trial/per_trial.csv
Outputs  figures/figS21_v2_stratum_class_composition[_<threshold>].{png,pdf}

Run: python code/figures/figS21_v2_OFFstratum_popclass.py --no-show
"""
import argparse, sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figS21_OFFonset_popclass import (          # one definition, not a copy
    draw_sankey, CLASS_COLORS, CLASS_LABELS, metrics, sankey_cols, extra_pc_cols)

FIG_DIR = _cfg.FIG_DIR
OFF_PATH = _cfg.R_STATS / "off_qf" / "off_lmm" / "inputs" / "off_truncation_aligned" / "per_trial.csv"
PC_PATH  = _cfg.R_STATS / "off_lmm" / "inputs" / "population_classes_v14_200ms_per_trial" / "per_trial.csv"
KEY_COLS = ["subject_expt_probe", "region", "stimulus", "state", "trial_idx"]

REFERENCE = ["clean", "pre_only"]

# "OFF at onset" merges at_onset_released + at_onset_spanning (2026-10-28, JS).
# Splitting them on whether the OFF ended before 50 ms read as a time-range statement
# and collided with the onset_* strata below, which really are time ranges. The two
# sub-strata remain in the staged per-trial data; this merge is display-only, so the
# released-vs-spanning contrast can be recovered without re-staging.
AT_ONSET = ("at_onset_released", "at_onset_spanning")


def _sel(df, key):
    """Subset by a stratum key, which may be a single name or several merged."""
    keys = [key] if isinstance(key, str) else list(key)
    return df[df.stratum.isin(keys)]


# Kept separate; see the note in figS20b_v2.
STRATA = [("at_onset_released", "OFF ends\nbefore 50 ms"),
          ("at_onset_spanning", "OFF spans\nthe response"),
          ("onset_0_50",        "onset 0–50 ms"),
          ("onset_50_200",      "onset 50–200 ms"),
          ("onset_post200",     "onset >200 ms")]


def load(threshold):
    pc = pd.read_csv(PC_PATH)
    # popclass per_trial.csv is keyed by subject_expt_probe and has NO subject/
    # experiment columns, so select_cohort_by raised KeyError here (both figS20
    # scripts, fixed 2026-10-28). The probe-keyed select_cohort is the right one.
    _n0 = len(pc); pc = _cfg.select_cohort(pc)
    print(f"[cohort] popclass {_n0:,} -> {len(pc):,} rows")
    thr = threshold if threshold is not None else sorted(pc.threshold.unique())[0]
    pc = pc[pc.threshold == thr]
    print(f"  popclass threshold = {thr}")
    off = pd.read_csv(OFF_PATH, on_bad_lines="skip")
    # Cohort: READ-TIME filter (config.select_cohort / DISCO_COHORT).
    _n0 = len(off); off = _cfg.select_cohort_by(off, "subject", "experiment")
    print(f"[cohort] off_per_trial {_n0:,} -> {len(off):,} rows")
    m = off.merge(pc[KEY_COLS + metrics + extra_pc_cols], on=KEY_COLS, how="inner")
    n = m[m.state == "N"].dropna(subset=metrics + ["late_fr"]).copy()
    # the *_nong columns are DERIVED, exactly as the original does it -- they are not
    # in the popclass file. ongoer is not mutually exclusive with the other classes.
    n["early_only_also_ong"] = (n.ongoer - n.persister_also_ong
                                - n.newcomer_also_ong).clip(lower=0)
    n["persister_nong"]  = (n.persister  - n.persister_also_ong).clip(lower=0)
    n["early_only_nong"] = (n.early_only - n.early_only_also_ong).clip(lower=0)
    n["newcomer_nong"]   = (n.newcomer   - n.newcomer_also_ong).clip(lower=0)
    return n, list(dict.fromkeys(metrics + sankey_cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", default=None)
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()

    nrem, cols = load(a.threshold)
    print(f"NREM trials {len(nrem):,}")
    print(nrem.drop_duplicates(KEY_COLS).stratum.value_counts().to_string())

    stims = [s for s in ["click", "flash", "puff"] if s in nrem.stimulus.unique()]
    ns, nc = len(stims), len(STRATA)
    fig = plt.figure(figsize=(4.3*nc + 2, 4.5*ns + 4.0*ns + 1.2))
    outer = fig.add_gridspec(2, 1, height_ratios=[4.5*ns, 4.0*ns], hspace=.18,
                             left=.06, right=.97, top=.975, bottom=.04)

    # ── A: Sankey, reference vs each stratum ────────────────────────────────
    gs_a = outer[0].subgridspec(ns, nc, hspace=.55, wspace=.55)
    for ri, stim in enumerate(stims):
        sd = nrem[nrem.stimulus == stim]
        pm_ref = (sd[sd.stratum.isin(REFERENCE)]
                    .groupby("subject_expt_probe")[cols].mean().reset_index())
        for ci, (key, lab) in enumerate(STRATA):
            ax = fig.add_subplot(gs_a[ri, ci])
            pm = (_sel(sd, key).groupby("subject_expt_probe")[cols]
                    .mean().reset_index())
            if len(pm) == 0 or len(pm_ref) == 0:
                ax.text(.5, .5, "no data", ha="center", va="center",
                        transform=ax.transAxes, fontsize=11, color="0.5")
                ax.set_xticks([]); ax.set_yticks([])
            else:
                rv = np.array([pm_ref[c].mean() for c in sankey_cols])
                hv = np.array([pm[c].mean()     for c in sankey_cols])
                draw_sankey(ax, rv/rv.sum(), hv/hv.sum(), sankey_cols)
            if ri == 0:
                ax.set_title(lab, fontsize=12, fontweight="bold", pad=12, color="0.15")
            if ci == 0:
                ax.text(-.55, .5, stim.upper(), transform=ax.transAxes, fontsize=16,
                        fontweight="bold", ha="center", va="center", rotation=90,
                        color="0.15")
    axA = fig.add_subplot(outer[0], frameon=False); axA.set_xticks([]); axA.set_yticks([])
    axA.text(-.03, 1.03, "A", transform=axA.transAxes, fontsize=20,
             fontweight="bold", ha="left", va="bottom")

    # ── B: per-probe trajectories across the strata ─────────────────────────
    gs_b = outer[1].subgridspec(ns, len(metrics), hspace=.45, wspace=.28)
    xs = np.arange(nc)
    for ri, stim in enumerate(stims):
        sd = nrem[nrem.stimulus == stim]
        ref = (sd[sd.stratum.isin(REFERENCE)]
                 .groupby("subject_expt_probe")[cols].mean())
        for ci, met in enumerate(metrics):
            ax = fig.add_subplot(gs_b[ri, ci]); col = CLASS_COLORS[met]
            pms = [_sel(sd, k).groupby("subject_expt_probe")[met].mean()
                   for k, _ in STRATA]
            probes = sorted(set().union(*[set(p.index) for p in pms])) if pms else []
            traj = np.full((len(probes), nc), np.nan)
            for pi, p in enumerate(probes):
                for bi, pm in enumerate(pms):
                    traj[pi, bi] = pm.get(p, np.nan)
            if met in ref and len(ref[met].dropna()) >= 4:
                r = ref[met].dropna()
                ax.axhspan(r.quantile(.25), r.quantile(.75), color="0.84", alpha=.65, zorder=1)
                ax.axhline(r.median(), color="0.35", ls="--", lw=1.3, zorder=2)
            for pi in range(len(probes)):
                ax.plot(xs, traj[pi], color=col, alpha=.18, lw=.8, zorder=3)
                ax.scatter(xs, traj[pi], color=col, s=10, alpha=.4,
                           edgecolor="none", zorder=4)
            ax.plot(xs, np.nanmedian(traj, axis=0), color="black", lw=3.5, zorder=10)
            ax.set_xticks(xs)
            ax.set_xticklabels([l.replace("\n", " ") for _, l in STRATA],
                               rotation=38, ha="right", fontsize=8.5)
            if ri == 0: ax.set_title(CLASS_LABELS.get(met, met), fontsize=12.5,
                                     fontweight="bold", pad=10)
            if ci == 0: ax.set_ylabel(stim.upper(), fontsize=13, fontweight="bold")
            for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    axB = fig.add_subplot(outer[1], frameon=False); axB.set_xticks([]); axB.set_yticks([])
    axB.text(-.03, 1.03, "B", transform=axB.transAxes, fontsize=20,
             fontweight="bold", ha="left", va="bottom")

    # No suptitle (2026-10-28): collided with the panel letters; see figS20b_v2.
    if not a.no_save:
        sfx = f"_{a.threshold}" if a.threshold else ""
        for ext in ("png", "pdf"):
            p = FIG_DIR / f"figS21_v2_stratum_class_composition{sfx}.{ext}"
            fig.savefig(p, bbox_inches="tight"); print(f"✓ {p}")
    if a.no_show: plt.close(fig)
    else: plt.show()


if __name__ == "__main__":
    main()
