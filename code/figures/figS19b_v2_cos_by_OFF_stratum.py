"""
figS19b **V2** — cosine trajectory by OFF stratum (NREM cortex).

Side-by-side alternative to figS19b_cos_by_OFF_onset.py, which is left untouched.

WHY: the original splits trials on `has_truncating_off` (an OFF onsetting 50-200 ms) and
bins `first_off_onset_ms`. That pair cannot express two distinctions the per-OFF table now
makes available, and both matter:

  1. Its "NREM no OFF" reference is not a no-OFF group. Only 4.4% of those trials
     (19.6% under oo_threshold) have no OFF anywhere; the rest average 2-3 OFFs each,
     merely outside the 50-200 ms window -- many of them inside the 400 ms the panel
     plots. The reference is contaminated by the very thing it is a reference for.
  2. An OFF that spans the stimulus but RELEASES before the response behaves opposite to
     one still covering it: +2.23 Hz vs +0.54 Hz evoked in NREM, against +1.41 for no OFF.
     The original pools them, and pools both with trials whose OFF starts later.

V2 therefore groups on `stratum`, staged by code/controls/restage_off_window.py from
per_off.csv:

    clean              no OFF anywhere in the trial
    pre_only           OFFs only before the stimulus
    at_onset_released  OFF spans t=0, ends before the 50 ms response window
    at_onset_spanning  OFF spans t=0, still on at 50 ms
    onset_0_50         first OFF onsets 0-50 ms
    onset_50_200       first OFF onsets 50-200 ms   (the original's has_truncating_off)
    onset_post200      first OFF onsets after 200 ms

Reference = clean + pre_only: no OFF anywhere from the stimulus onward.

Inputs   data/r_stats/off_v2/off_lmm/inputs/off_truncation_aligned/per_trial.csv
         data/r_stats/off_lmm/inputs/cosine_hybrid_per_trial/{per_trial_cosine,time_grid}.csv
Outputs  figures/figS19b_v2_cosine_by_off_stratum.{png,pdf}

Run: python code/figures/figS19b_v2_cos_by_OFF_stratum.py --no-show
"""
import argparse, sys, warnings
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg
FIG_DIR = _cfg.FIG_DIR; FIG_DIR.mkdir(parents=True, exist_ok=True)

OFF_PATH  = _cfg.R_STATS / "off_v2" / "off_lmm" / "inputs" / "off_truncation_aligned" / "per_trial.csv"
COS_DIR   = _cfg.R_STATS / "off_lmm" / "inputs" / "cosine_hybrid_per_trial"
KEY_COLS  = ["subject_expt_probe", "region", "stimulus", "state", "trial_idx"]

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


# "OFF at onset" merges at_onset_released + at_onset_spanning (JS, 2026-10-28).
# Splitting them on whether the OFF had lifted by 50 ms read as a time-range statement
# and collided with the onset_* strata below, which really are time ranges. The split
# survives in the staged data and in figS19_v2, so the released-vs-spanning contrast
# (+2.23 vs +0.54 Hz evoked, against +1.41 for no OFF) stays recoverable.
STRATA = [(AT_ONSET,      "OFF at onset",     "#8E6BA8"),
          ("onset_0_50",   "onset 0–50 ms",    "#7F0000"),
          ("onset_50_200", "onset 50–200 ms",  "#C0392B"),
          ("onset_post200", "onset >200 ms",   "#E8A598")]
COL_REF, COL_WAKE = "#3B7BB0", "#101010"

mpl.rcParams.update({
    "font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0,
    "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42})


def load():
    cos = pd.read_csv(COS_DIR / "per_trial_cosine.csv")
    # Cohort: READ-TIME filter (config.select_cohort / DISCO_COHORT).
    _n0 = len(cos); cos = _cfg.select_cohort(cos)
    print(f"[cohort] per_trial_cosine {_n0:,} -> {len(cos):,} rows")
    TIME = pd.read_csv(COS_DIR / "time_grid.csv")["time_s"].to_numpy()
    cc = sorted([c for c in cos.columns if c.startswith("cos_")],
                key=lambda c: int(c.split("_")[1]))
    assert len(cc) == len(TIME)
    off = pd.read_csv(OFF_PATH, on_bad_lines="skip")
    # Cohort: READ-TIME filter (config.select_cohort / DISCO_COHORT).
    _n0 = len(off); off = _cfg.select_cohort_by(off, "subject", "experiment")
    print(f"[cohort] off_per_trial {_n0:,} -> {len(off):,} rows")
    m = off.merge(cos[KEY_COLS + cc], on=KEY_COLS, how="inner")
    return m[m.state == "N"].copy(), cos[cos.state == "W"].copy(), cc, TIME


def trace(sub, cc):
    if not len(sub): return None, None, 0
    pm = sub.groupby("subject_expt_probe")[cc].mean().to_numpy()
    mn = np.nanmean(pm, axis=0)
    npr = np.sum(np.isfinite(pm), axis=0).clip(min=1)
    return mn, np.nanstd(pm, axis=0, ddof=1) / np.sqrt(npr), len(sub)


def panel(ax, wake, nrem, cc, TIME, title, letter=None, show_y=True, show_x=True,
          title_fontsize=None, letter_fontsize=18, lw_scale=1.0,
          label_fontsize=None, legend_fontsize=9, legend_loc="upper right"):
    """Sizes are parameterised (2026-10-28) so figS19_cortex_cosine_composite.py can
    pack this panel into a narrow column; the defaults reproduce the standalone
    figure exactly, and letter=None omits the panel letter."""
    _fs = {} if label_fontsize is None else {"fontsize": label_fontsize}
    for sub, col, lab, lw in ((wake, COL_WAKE, "wake", 3.0),
                              (nrem[nrem.stratum.isin(REFERENCE)], COL_REF,
                               "no OFF from stimulus on", 2.4)):
        lw = lw * lw_scale
        mn, se, n = trace(sub, cc)
        if mn is None: continue
        ax.fill_between(TIME*1000, mn-se, mn+se, color=col, alpha=.18, lw=0)
        ax.plot(TIME*1000, mn, color=col, lw=lw, label=f"{lab} (n = {n:,})",
                zorder=10 if col == COL_WAKE else 5)
    for key, lab, col in STRATA:
        mn, se, n = trace(_sel(nrem, key), cc)
        if mn is None or n < 50: continue
        ax.fill_between(TIME*1000, mn-se, mn+se, color=col, alpha=.15, lw=0)
        ax.plot(TIME*1000, mn, color=col, lw=2.2 * lw_scale, label=f"{lab} (n = {n:,})")
    ax.axvline(0, color="k", lw=.8, ls="--"); ax.set_xlim(-50, 400)
    if show_x: ax.set_xlabel("Time from template peak (ms)", **_fs)
    if show_y: ax.set_ylabel("Within-state cosine similarity", **_fs)
    ax.set_title(title, fontweight="bold", pad=8,
                 **({} if title_fontsize is None else {"fontsize": title_fontsize}))
    ax.legend(loc=legend_loc, fontsize=legend_fontsize, framealpha=.9,
              edgecolor="0.75", handlelength=1.4, labelspacing=.35)
    if letter is not None:
        ax.text(-0.10, 1.04, letter, transform=ax.transAxes,
                fontsize=letter_fontsize, fontweight="bold", ha="left", va="bottom")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--no-save", action="store_true"); a = ap.parse_args()
    nrem, wake, cc, TIME = load()
    print(f"NREM trials {len(nrem):,}  |  strata:")
    print(nrem.drop_duplicates(KEY_COLS).stratum.value_counts().to_string())

    stims = [s for s in sorted(nrem.stimulus.unique())
             if (nrem.stimulus == s).sum() >= 500]
    panels = [("All stimuli pooled", wake, nrem)] + \
             [(s, wake[wake.stimulus == s], nrem[nrem.stimulus == s]) for s in stims]
    ncols = 2; nrows = int(np.ceil(len(panels)/ncols))
    fig = plt.figure(figsize=(7.0*ncols, 5.6*nrows))
    gs = fig.add_gridspec(nrows, ncols, hspace=.34, wspace=.20,
                          left=.07, right=.97, top=.955, bottom=.06)
    ax0 = None
    for i, (t, w, n) in enumerate(panels):
        r, c = divmod(i, ncols)
        ax = fig.add_subplot(gs[r, c], sharey=ax0); ax0 = ax0 or ax
        panel(ax, w, n, cc, TIME, t, "ABCDEFGH"[i], show_y=(c == 0),
              show_x=(i >= len(panels)-ncols))
    # No suptitle (2026-10-28): it sat at y=.975 while the panel letters sit at axes
    # y=1.04 of the top row, so the two collided -- and the figure carries a caption in
    # the manuscript anyway. Same call as figS20. `top` is raised to reclaim the space.
    if not a.no_save:
        for ext in ("png", "pdf"):
            p = FIG_DIR / f"figS19b_v2_cosine_by_off_stratum.{ext}"
            fig.savefig(p, bbox_inches="tight"); print(f"✓ {p}")
    if a.no_show: plt.close(fig)
    else: plt.show()


if __name__ == "__main__":
    main()
