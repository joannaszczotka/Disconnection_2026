"""

Figure S20: OFF-onset stratified class composition (NREM cortex).

One figure, two sections:
  A. Sankey: 3 stims (rows) x 3 OFF onset bins (cols).
     4-class mutually exclusive decomposition (persister, early-only,
     newcomer, ongoer) using *_nong columns.
  B. Class trajectories: 3 stims (rows) x 4 classes (cols).
     Per-probe spaghetti vs per-stim no-OFF IQR reference band.

Inputs:
  data/r_stats/off_lmm/inputs/
      population_classes_v14_200ms_per_trial/per_trial.csv
      off_truncation_aligned/per_trial.csv

Outputs:
  figures/figS21_off_onset_class_composition[_<threshold>].{png,pdf}

Usage:
  python code/figures/figS21_OFFonset_popclass.py
  python code/figures/figS21_OFFonset_popclass.py --threshold p95
  python code/figures/figS21_OFFonset_popclass.py --no-show
"""

import argparse
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# -- Paths ----------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
FIG_DIR   = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

IN_DIR       = _cfg.R_STATS / "off_lmm" / "inputs"
PATH_ALIGNED = IN_DIR / "off_truncation_aligned" / "per_trial.csv"
PC_DIR       = IN_DIR / "population_classes_v14_200ms_per_trial"
PC_PATH      = PC_DIR / "per_trial.csv"

KEY_COLS = ["subject_expt_probe", "region", "stimulus", "state", "trial_idx"]

# -- Config ---------------------------------------------------------------
DEFAULT_THRESHOLD = "bs1sd"

ONSET_BINS = [(50, 100), (100, 150), (150, 200)]
BIN_LABELS = [f"{lo}\u2013{hi} ms" for lo, hi in ONSET_BINS]

metrics       = ["persister", "early_only", "newcomer", "ongoer"]
extra_pc_cols = ["persister_also_ong", "newcomer_also_ong"]
sankey_cols   = ["persister_nong", "early_only_nong", "newcomer_nong", "ongoer"]

# -- Palette --------------------------------------------------------------
COL_PERS  = "#5BCB7A"
COL_NEW   = "#2DD0CC"
COL_EARLY = "#EE5887"
COL_ONG   = "#F5A623"

CLASS_COLORS = {
    "persister":       COL_PERS,
    "early_only":      COL_EARLY,
    "newcomer":        COL_NEW,
    "ongoer":          COL_ONG,
    "persister_nong":  COL_PERS,
    "early_only_nong": COL_EARLY,
    "newcomer_nong":   COL_NEW,
}
CLASS_LABELS = {
    "persister":       "persister",
    "early_only":      "early-only",
    "newcomer":        "newcomer",
    "ongoer":          "ongoer",
    "persister_nong":  "persister",
    "early_only_nong": "early-only",
    "newcomer_nong":   "newcomer",
}

# -- Style ----------------------------------------------------------------
mpl.rcParams.update({
    "font.family":       "Arial",
    "font.size":         12,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.9,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})


# -- draw_sankey ----------------------------------------------------------
def draw_sankey(ax, no_vals, has_vals, class_keys):
    no_vals  = np.asarray(no_vals,  dtype=float)
    has_vals = np.asarray(has_vals, dtype=float)
    no_cum   = np.concatenate([[0.0], np.cumsum(no_vals)])
    has_cum  = np.concatenate([[0.0], np.cumsum(has_vals)])

    x_no, x_has, bar_w = 0.0, 1.0, 0.16

    for i, cls in enumerate(class_keys):
        col = CLASS_COLORS[cls]
        ax.fill_between([x_no - bar_w/2, x_no + bar_w/2],
                        no_cum[i], no_cum[i+1],
                        color=col, alpha=0.95, lw=0)
        ax.fill_between([x_has - bar_w/2, x_has + bar_w/2],
                        has_cum[i], has_cum[i+1],
                        color=col, alpha=0.95, lw=0)

        xr = np.linspace(x_no + bar_w/2, x_has - bar_w/2, 100)
        t  = (xr - xr.min()) / (xr.max() - xr.min())
        w  = 0.5 - 0.5 * np.cos(t * np.pi)
        y_bot = no_cum[i]   * (1 - w) + has_cum[i]   * w
        y_top = no_cum[i+1] * (1 - w) + has_cum[i+1] * w
        ax.fill_between(xr, y_bot, y_top, color=col, alpha=0.28, lw=0)

        mid_no  = (no_cum[i]  + no_cum[i+1])  / 2
        mid_has = (has_cum[i] + has_cum[i+1]) / 2
        ax.text(x_no - bar_w/2 - 0.06, mid_no,
                f"{CLASS_LABELS[cls]}\n{no_vals[i]*100:.1f}%",
                ha="right", va="center", fontsize=9.5, color=col,
                fontweight="bold")
        ax.text(x_has + bar_w/2 + 0.06, mid_has,
                f"{has_vals[i]*100:.1f}%",
                ha="left", va="center", fontsize=9.5, color=col,
                fontweight="bold")

        delta = (has_vals[i] - no_vals[i]) * 100
        if abs(delta) >= 0.1:
            arrow = "\u2191" if delta > 0 else "\u2193"
            mid_y = (mid_no + mid_has) / 2
            ax.text(0.5, mid_y, f"{arrow} {abs(delta):.1f} pp",
                    ha="center", va="center", fontsize=8.5,
                    color="0.2", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2",
                              facecolor="white", edgecolor="0.7",
                              alpha=0.85))

    ax.set_xticks([x_no, x_has])
    ax.set_xticklabels(["no-OFF", "has-OFF"], fontsize=10, fontweight="bold")
    ax.set_xlim(x_no - 0.40, x_has + 0.40)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([])
    for sp in ["left", "top", "right", "bottom"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=0)


# -- Data loading ---------------------------------------------------------
def load_class_off(threshold):
    print(f"Reading {PC_PATH.name} (threshold={threshold})...")
    pc_all = pd.read_csv(PC_PATH)
    # popclass per_trial.csv is keyed by subject_expt_probe and has NO subject/
    # experiment columns, so select_cohort_by raised KeyError here (both figS20
    # scripts, fixed 2026-10-28). The probe-keyed select_cohort is the right one.
    _n0 = len(pc_all); pc_all = _cfg.select_cohort(pc_all)
    print(f"[cohort] popclass {_n0:,} -> {len(pc_all):,} rows")
    pc_thr = pc_all[pc_all["threshold"] == threshold]

    print(f"Reading {PATH_ALIGNED.name}...")
    off_df = pd.read_csv(PATH_ALIGNED, on_bad_lines="skip")
    # Cohort: READ-TIME filter (config.select_cohort / DISCO_COHORT).
    _n0 = len(off_df); off_df = _cfg.select_cohort_by(off_df, "subject", "experiment")
    print(f"[cohort] off_per_trial {_n0:,} -> {len(off_df):,} rows")

    cols = KEY_COLS + metrics + extra_pc_cols
    merged = off_df.merge(pc_thr[cols], on=KEY_COLS, how="inner")

    nrem = (merged[merged["state"] == "N"]
            .dropna(subset=metrics + ["late_fr"])
            .copy())

    nrem["early_only_also_ong"] = (nrem["ongoer"]
                                   - nrem["persister_also_ong"]
                                   - nrem["newcomer_also_ong"]).clip(lower=0)
    nrem["persister_nong"]  = (nrem["persister"]
                               - nrem["persister_also_ong"]).clip(lower=0)
    nrem["early_only_nong"] = (nrem["early_only"]
                               - nrem["early_only_also_ong"]).clip(lower=0)
    nrem["newcomer_nong"]   = (nrem["newcomer"]
                               - nrem["newcomer_also_ong"]).clip(lower=0)

    print(f"  NREM trials: {len(nrem):,}  "
          f"(has-OFF: {nrem['has_truncating_off'].sum():,}, "
          f"no-OFF: {(~nrem['has_truncating_off']).sum():,})")
    return nrem


# -- Figure builder -------------------------------------------------------
def make_fig19(nrem, threshold_label):
    stims = [s for s in ["click", "flash", "puff"]
             if s in nrem["stimulus"].unique()]
    n_stims = len(stims)
    needed_cols = list(dict.fromkeys(metrics + sankey_cols))

    sankey_height = 4.5 * n_stims
    traj_height   = 4.0 * n_stims
    total_h = sankey_height + traj_height + 1.2
    fig = plt.figure(figsize=(20, total_h))

    outer = fig.add_gridspec(
        2, 1,
        height_ratios=[sankey_height, traj_height],
        hspace=0.18, left=0.06, right=0.97, top=0.96, bottom=0.04
    )

    # Section A: Sankeys
    gs_a = outer[0].subgridspec(n_stims, 3, hspace=0.55, wspace=0.55)
    for ri, stim in enumerate(stims):
        sd = nrem[nrem["stimulus"] == stim]
        pm_no = (sd[~sd["has_truncating_off"]]
                 .groupby("subject_expt_probe")[needed_cols]
                 .mean().reset_index())

        for ci, (lo, hi) in enumerate(ONSET_BINS):
            ax = fig.add_subplot(gs_a[ri, ci])
            in_bin = (sd["has_truncating_off"]
                      & (sd["first_off_onset_ms"] >= lo)
                      & (sd["first_off_onset_ms"] <  hi))
            pm_has = (sd[in_bin]
                      .groupby("subject_expt_probe")[needed_cols]
                      .mean().reset_index())

            if len(pm_has) == 0:
                ax.text(0.5, 0.5, "no data in this bin",
                        ha="center", va="center", transform=ax.transAxes,
                        fontsize=11, color="0.5")
                ax.set_xticks([]); ax.set_yticks([])
            else:
                no_vals  = np.array([pm_no[c].mean()  for c in sankey_cols])
                has_vals = np.array([pm_has[c].mean() for c in sankey_cols])
                no_vals  = no_vals  / no_vals.sum()
                has_vals = has_vals / has_vals.sum()
                draw_sankey(ax, no_vals, has_vals, sankey_cols)

            if ri == 0:
                ax.set_title(f"OFF onset: {lo}\u2013{hi} ms",
                             fontsize=12.5, fontweight="bold", pad=12,
                             color="0.15")
            if ci == 0:
                ax.text(-0.55, 0.5, stim.upper(),
                        transform=ax.transAxes, fontsize=16,
                        fontweight="bold", ha="center", va="center",
                        rotation=90, color="0.15")

    ax_a_label = fig.add_subplot(outer[0], frameon=False)
    ax_a_label.set_xticks([]); ax_a_label.set_yticks([])
    ax_a_label.text(-0.03, 1.04, "A",
                    transform=ax_a_label.transAxes,
                    fontsize=20, fontweight="bold", ha="left", va="bottom")

    # Section B: Class trajectories
    gs_b = outer[1].subgridspec(n_stims, 4, hspace=0.45, wspace=0.28)
    for ri, stim in enumerate(stims):
        sd = nrem[nrem["stimulus"] == stim]
        pm_no_stim = (sd[~sd["has_truncating_off"]]
                      .groupby("subject_expt_probe")[needed_cols]
                      .mean().reset_index())

        for ci, met in enumerate(metrics):
            ax  = fig.add_subplot(gs_b[ri, ci])
            col = CLASS_COLORS[met]

            no_off_pm = pm_no_stim.set_index("subject_expt_probe")[met]

            bin_pms = []
            for (lo, hi) in ONSET_BINS:
                in_bin = (sd["has_truncating_off"]
                          & (sd["first_off_onset_ms"] >= lo)
                          & (sd["first_off_onset_ms"] <  hi))
                bin_pms.append(sd[in_bin]
                               .groupby("subject_expt_probe")[met].mean())

            all_probes = sorted(set().union(*[set(b.index) for b in bin_pms]))
            traj = np.full((len(all_probes), 3), np.nan)
            for pi, p in enumerate(all_probes):
                for bi, bin_pm in enumerate(bin_pms):
                    traj[pi, bi] = bin_pm.get(p, np.nan)
            x_pos = [0, 1, 2]

            if len(no_off_pm) >= 4:
                no_med    = no_off_pm.median()
                no_iqr_lo = no_off_pm.quantile(0.25)
                no_iqr_hi = no_off_pm.quantile(0.75)
                ax.axhspan(no_iqr_lo, no_iqr_hi, color="0.84",
                           alpha=0.65, zorder=1)
                ax.axhline(no_med, color="0.35", ls="--", lw=1.3, zorder=2)

            for pi in range(len(all_probes)):
                ax.plot(x_pos, traj[pi], color=col, alpha=0.18, lw=0.8,
                        zorder=3)
                ax.scatter(x_pos, traj[pi], color=col, s=10, alpha=0.4,
                           edgecolor="none", zorder=4)

            med = np.nanmedian(traj, axis=0)
            ax.plot(x_pos, med, color="black", lw=3.5, zorder=10)
            ax.scatter(x_pos, med, color=col, s=130,
                       edgecolor="black", lw=2, zorder=11)

            ax.set_xticks(x_pos)
            ax.set_xticklabels(BIN_LABELS, fontsize=9.5)
            ax.set_xlim(-0.4, 2.4)
            ax.tick_params(length=3)

            if ri == 0:
                ax.set_title(CLASS_LABELS[met], fontsize=12.5, color=col,
                             fontweight="bold", pad=10)
            if ci == 0:
                ax.text(-0.32, 0.5, stim.upper(),
                        transform=ax.transAxes, fontsize=16,
                        fontweight="bold", ha="center", va="center",
                        rotation=90, color="0.15")
                ax.set_ylabel("Proportion\n(per-probe mean)", fontsize=10.5)
            if ri == n_stims - 1:
                ax.set_xlabel("OFF onset bin", fontsize=10.5)

    ax_b_label = fig.add_subplot(outer[1], frameon=False)
    ax_b_label.set_xticks([]); ax_b_label.set_yticks([])
    ax_b_label.text(-0.03, 1.04, "B",
                    transform=ax_b_label.transAxes,
                    fontsize=20, fontweight="bold", ha="left", va="bottom")

    # No suptitle / section subtitles (2026-10-28): they collided with the panel
    # letters and the column titles. The manuscript caption carries this text.
    return fig


# -- Main -----------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Figure 19: OFF-onset class comp")
    ap.add_argument("--threshold", default=DEFAULT_THRESHOLD,
                    choices=["bs1sd", "p95"])
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    do_save = not args.no_save
    do_show = not args.no_show
    thr = args.threshold

    thr_suffix = "" if thr == DEFAULT_THRESHOLD else f"_{thr}"

    print(f"REPO_ROOT: {REPO_ROOT}")
    print(f"FIG_DIR:   {FIG_DIR}")
    print(f"threshold: {thr}\n")

    nrem = load_class_off(thr)
    print("\nPer-stim NREM trial counts (no-OFF / has-OFF):")
    print(nrem.groupby(["stimulus", "has_truncating_off"])
              .size().unstack(fill_value=0))
    print()

    fig = make_fig19(nrem, threshold_label=thr)

    if do_save:
        p_png = FIG_DIR / f"figS21_off_onset_class_composition{thr_suffix}.png"
        p_pdf = FIG_DIR / f"figS21_off_onset_class_composition{thr_suffix}.pdf"
        fig.savefig(p_png, dpi=300, bbox_inches="tight")
        fig.savefig(p_pdf,            bbox_inches="tight")
        print(f"\u2713 Saved {p_png}")
        print(f"\u2713 Saved {p_pdf}")

    if do_show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()