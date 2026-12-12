"""

SUPERSEDED (2026-10-28) by figS20b_v2_cos_by_OFF_stratum.py. Kept as the producer of record for the
grouping the first submission used; it is NOT maintained or rendered. The figure that
ships is the v2 one: its reference is `clean + pre_only` (no OFF from the stimulus
onward) rather than `~has_truncating_off`, which carried ~19,000 NREM trials that do
have OFFs, merely outside the 50-200 ms window.

Figure S18b: Cosine trajectory by OFF onset (NREM cortex).

One figure, one panel per stimulus in a uniform 2-column grid (A = all pooled).
Panel count follows the stimuli present in the data, so it grew from 4 to 6 when the
FAST_ISI relabel split out `fast_isi_click` and `omission` -- the layout adapts, but
those two carry only 38-554 trials per OFF-onset bin and are near-uninterpretable.

All panels show within-state cosine similarity (NREM template):
  - wake reference (black)
  - NREM no-OFF (blue)
  - NREM with OFF onset in 50-100, 100-150, 150-200 ms (red shades)

Inputs:
  data/r_stats/off_lmm/inputs/
      off_truncation_aligned/per_trial.csv
      cosine_hybrid_per_trial/per_trial_cosine.csv
      cosine_hybrid_per_trial/time_grid.csv

Outputs:
  figures/figS20b_cosine_by_off_onset.{png,pdf}

Usage:
  python code/figures/figS20b_cos_by_OFF_onset.py
  python code/figures/figS20b_cos_by_OFF_onset.py --no-show
"""

import argparse
import warnings
from math import ceil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ── Paths ─────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
FIG_DIR   = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

PSTH_DIR     = _cfg.R_STATS / "off_lmm" / "inputs"
PATH_ALIGNED = PSTH_DIR / "off_truncation_aligned" / "per_trial.csv"
COS_DIR      = PSTH_DIR / "cosine_hybrid_per_trial"
COS_CURVES   = COS_DIR / "per_trial_cosine.csv"
COS_TIME     = COS_DIR / "time_grid.csv"

KEY_COLS   = ["subject_expt_probe", "region", "stimulus", "state", "trial_idx"]
ONSET_BINS = [(50, 100), (100, 150), (150, 200)]

COL_NO   = "#3B7BB0"
COL_WAKE = "#101010"


# ── Style ─────────────────────────────────────────────────────────────────
mpl.rcParams.update({
    "font.family":       "Arial",
    "font.size":         14,
    "axes.titlesize":    16,
    "axes.labelsize":    14,
    "xtick.labelsize":   12,
    "ytick.labelsize":   12,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    1.0,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})


# ── Helpers ───────────────────────────────────────────────────────────────
def load_cosine_off():
    print(f"Reading {COS_CURVES.name}...")
    cos_df = pd.read_csv(COS_CURVES)
    # Cohort: READ-TIME filter (config.select_cohort / DISCO_COHORT).
    _n0 = len(cos_df); cos_df = _cfg.select_cohort(cos_df)
    print(f"[cohort] cosine_curves {_n0:,} -> {len(cos_df):,} rows")
    TIME = pd.read_csv(COS_TIME)["time_s"].to_numpy()
    cos_cols = sorted(
        [c for c in cos_df.columns if c.startswith("cos_")],
        key=lambda c: int(c.split("_")[1])
    )
    assert len(cos_cols) == len(TIME)

    print(f"Reading {PATH_ALIGNED.name}...")
    off_aligned = pd.read_csv(PATH_ALIGNED, on_bad_lines="skip")
    # Cohort: READ-TIME filter (config.select_cohort / DISCO_COHORT).
    _n0 = len(off_aligned); off_aligned = _cfg.select_cohort_by(off_aligned, "subject", "experiment")
    print(f"[cohort] off_per_trial {_n0:,} -> {len(off_aligned):,} rows")

    cos_aligned = off_aligned.merge(
        cos_df[KEY_COLS + cos_cols], on=KEY_COLS, how="inner"
    )
    nrem_ca = cos_aligned[cos_aligned["state"] == "N"].copy()
    wake_ca = cos_df[cos_df["state"] == "W"].copy()
    return nrem_ca, wake_ca, cos_cols, TIME


def probe_mean_trace(sub, cos_cols):
    if len(sub) == 0:
        return None, None, 0
    pm = sub.groupby("subject_expt_probe")[cos_cols].mean().to_numpy()
    mn = np.nanmean(pm, axis=0)
    n_probes = np.sum(np.isfinite(pm), axis=0).clip(min=1)
    se = np.nanstd(pm, axis=0, ddof=1) / np.sqrt(n_probes)
    return mn, se, len(sub)


def plot_cosine_panel(ax, w_sub, n_sub, cos_cols, TIME, title,
                      show_ylabel=True, show_xlabel=True,
                      legend_fontsize=11, panel_letter=None,
                      title_fontsize=16, letter_fontsize=19, lw_scale=1.0,
                      label_fontsize=None, legend_loc="upper right"):
    """Sizes are parameterised (2026-10-28) so the composite can shrink this panel
    into a narrow column; the defaults reproduce the standalone figure exactly."""
    bin_colors = plt.cm.Reds(np.linspace(0.85, 0.45, len(ONSET_BINS)))

    mn, se, n = probe_mean_trace(w_sub, cos_cols)
    if mn is not None:
        ax.fill_between(TIME * 1000, mn - se, mn + se,
                        color=COL_WAKE, alpha=0.15, lw=0)
        ax.plot(TIME * 1000, mn, color=COL_WAKE, lw=3.0 * lw_scale,
                label=f"wake (n = {n:,} trials)", zorder=10)

    mn, se, n = probe_mean_trace(n_sub[~n_sub["has_truncating_off"]], cos_cols)
    if mn is not None:
        ax.fill_between(TIME * 1000, mn - se, mn + se,
                        color=COL_NO, alpha=0.22, lw=0)
        ax.plot(TIME * 1000, mn, color=COL_NO, lw=2.4 * lw_scale,
                label=f"NREM no OFF (n = {n:,} trials)")

    for (lo, hi), color in zip(ONSET_BINS, bin_colors):
        sub = n_sub[n_sub["has_truncating_off"]
                    & (n_sub["first_off_onset_ms"] >= lo)
                    & (n_sub["first_off_onset_ms"] <  hi)]
        mn, se, n = probe_mean_trace(sub, cos_cols)
        if mn is None:
            continue
        ax.fill_between(TIME * 1000, mn - se, mn + se,
                        color=color, alpha=0.18, lw=0)
        ax.plot(TIME * 1000, mn, color=color, lw=2.2 * lw_scale,
                label=f"OFF {lo}\u2013{hi} ms (n = {n:,} trials)")

    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.set_xlim(-50, 400)
    if show_xlabel:
        ax.set_xlabel("Time from template peak (ms)",
                      **({} if label_fontsize is None else {"fontsize": label_fontsize}))
    ax.set_title(title, fontweight="bold", fontsize=title_fontsize, pad=8)
    ax.legend(loc=legend_loc, fontsize=legend_fontsize, framealpha=0.9,
              edgecolor="0.75", handlelength=1.5, borderpad=0.6,
              labelspacing=0.4)
    if show_ylabel:
        ax.set_ylabel("Within-state cosine similarity",
                      **({} if label_fontsize is None else {"fontsize": label_fontsize}))

    if panel_letter is not None:
        ax.text(-0.11, 1.04, panel_letter, transform=ax.transAxes,
                fontsize=letter_fontsize, fontweight="bold", ha="left", va="bottom")


# ── Figure builder ────────────────────────────────────────────────────────
def make_fig18(nrem_ca, wake_ca, cos_cols, TIME):
    stims = sorted(nrem_ca["stimulus"].unique())

    # Equal-size panels: A = pooled, then one per stimulus.
    panels = [("All stimuli pooled", wake_ca, nrem_ca)]
    for stim in stims:
        panels.append((stim,
                       wake_ca[wake_ca["stimulus"] == stim],
                       nrem_ca[nrem_ca["stimulus"] == stim]))

    n = len(panels)
    ncols = 2
    nrows = ceil(n / ncols)
    letters = list("ABCDEFGH")

    fig = plt.figure(figsize=(6.4 * ncols, 5.2 * nrows))
    gs = fig.add_gridspec(nrows, ncols, hspace=0.34, wspace=0.22,
                          left=0.07, right=0.97, top=0.92, bottom=0.08)

    first_ax = None
    for idx, (title, w_sub, n_sub) in enumerate(panels):
        ri, ci = divmod(idx, ncols)
        ax = fig.add_subplot(gs[ri, ci], sharey=first_ax)
        if first_ax is None:
            first_ax = ax
        plot_cosine_panel(
            ax, w_sub, n_sub, cos_cols, TIME, title=title,
            show_ylabel=(ci == 0),
            show_xlabel=(idx >= n - ncols),
            legend_fontsize=11,
            panel_letter=letters[idx],
        )

    fig.suptitle("Cosine trajectory by OFF onset \u2014 NREM cortex",
                 fontsize=18, fontweight="bold", y=0.975)
    return fig


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Figure S18b: cosine by OFF onset")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    do_save = not args.no_save
    do_show = not args.no_show

    print(f"REPO_ROOT: {REPO_ROOT}")
    print(f"FIG_DIR:   {FIG_DIR}\n")

    nrem_ca, wake_ca, cos_cols, TIME = load_cosine_off()
    print(f"NREM trials: {len(nrem_ca):,}  "
          f"(has-OFF: {nrem_ca['has_truncating_off'].sum():,}, "
          f"no-OFF: {(~nrem_ca['has_truncating_off']).sum():,})")
    print(f"Wake trials: {len(wake_ca):,}")
    print("\nper-stim NREM trial counts:")
    print(nrem_ca.groupby(["stimulus", "has_truncating_off"])
                 .size().unstack(fill_value=0))
    print()

    fig = make_fig18(nrem_ca, wake_ca, cos_cols, TIME)

    if do_save:
        p_png = FIG_DIR / "figS20b_cosine_by_off_onset.png"
        p_pdf = FIG_DIR / "figS20b_cosine_by_off_onset.pdf"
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