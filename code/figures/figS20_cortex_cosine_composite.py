"""
Figure S19 — cortex cosine composite (A: region x stimulus grid, B: by OFF onset).

Assembles the two halves that were previously rendered as separate files and
stitched by hand:

    A  figS20a_cosine_split_by_cortices.py  — 9 region x 3 stimulus wake-template grid
    B  figS20b_v2_cos_by_OFF_stratum.py    — within-state cosine by OFF STRATUM,
                                              pooled + one panel per stimulus

Neither producer is duplicated here. This module imports their loaders and panel
builders, so a change to either half propagates to the composite and the two
standalone figures stay byte-for-byte what they were.

Layout follows the hand-assembled version: A fills a tall left column with the
Wake/NREM/REM key above it, B is a single stacked column on the right.

Cohort / artifact: inherited from config via the two producers. Run with
    DISCO_ARTIFACT=masked DISCO_COHORT=standard

Inputs (both via config, so they follow DISCO_ARTIFACT):
  <processed>/cosine_curves/cosine_wake_template_crossstate/{cosine_curves,time_grid}.csv
  <r_stats>/off_qf/off_lmm/inputs/off_truncation_aligned/per_trial.csv
  <r_stats>/off_lmm/inputs/cosine_hybrid_per_trial/{per_trial_cosine,time_grid}.csv

Outputs:
  figures/<artifact>/figS20_cortex_cosine_composite.{png,pdf}
"""
import sys as _sys
from pathlib import Path as _P

_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
_sys.path.insert(0, str(_P(__file__).resolve().parent))

import matplotlib as mpl
import matplotlib.pyplot as plt

import config as _cfg
import figS20a_cosine_split_by_cortices as A
import figS20b_v2_cos_by_OFF_stratum as B

FIG_DIR = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Panel B stacking order. The hand-assembled figure ran pooled, flash, click, puff —
# NOT the alphabetical order the standalone script uses, so it is pinned here rather
# than left to sorted() on the data.
STIM_ORDER_B = ["flash", "click", "puff"]

# Panel B is the V2/stratum version (chosen 2026-10-28): its reference is
# clean + pre_only ("no OFF from stimulus on"), not the onset-bin version's
# "NREM no OFF", which carried ~19,000 trials that do have OFFs outside the
# 50-200 ms window -- many of them inside the 400 ms being plotted.

# Both producers set rcParams at import for their own standalone sizes (B uses 14 pt,
# sized for a two-column figure). The composite packs B into a narrow column, so it
# sets its own baseline after the imports and passes explicit sizes below.
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
})


def build():
    # ── data ────────────────────────────────────────────────────────────────
    df, t_ms, cos_cols, region_col, state_col = A.load_curves()
    nrem_ca, wake_ca, b_cos_cols, TIME = B.load()

    stims = [s for s in STIM_ORDER_B if s in set(nrem_ca["stimulus"].unique())]
    missing = sorted(set(nrem_ca["stimulus"].unique()) - set(STIM_ORDER_B))
    if missing:
        # Under DISCO_COHORT=extended the FAST_ISI relabel adds fast_isi_click /
        # omission. They carry too few trials per OFF bin to read, and the pasted
        # layout has no row for them, so they are reported and dropped rather than
        # silently changing the panel count.
        print(f"[layout] stimuli not in STIM_ORDER_B, dropped from panel B: {missing}")

    panels = [("All stimuli pooled", wake_ca, nrem_ca)]
    for stim in stims:
        panels.append((stim,
                       wake_ca[wake_ca["stimulus"] == stim],
                       nrem_ca[nrem_ca["stimulus"] == stim]))

    # ── canvas ──────────────────────────────────────────────────────────────
    # A is 9 rows tall, B is len(panels) rows; the height is driven by A.
    fig = plt.figure(figsize=(180 / 25.4, 215 / 25.4))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.24,
                             left=0.065, right=0.985, top=0.945, bottom=0.045)

    # ── A ───────────────────────────────────────────────────────────────────
    A.draw_grid(df, t_ms, cos_cols, region_col, state_col,
                fig=fig, subplot_spec=outer[0, 0], legend=False,
                label_fontsize=7.5, title_fontsize=9.5, tick_fontsize=5.5,
                xlabel_fontsize=6.5, lw=1.0)

    # The Wake/NREM/REM key sits above A, as in the pasted layout.
    axA = fig.add_subplot(outer[0, 0], frame_on=False)
    axA.set_xticks([]); axA.set_yticks([])
    axA.patch.set_alpha(0)
    axA.legend(handles=A.legend_handles(), loc="lower center",
               bbox_to_anchor=(0.5, 1.012), ncol=3, fontsize=8,
               frameon=False, handlelength=1.8, columnspacing=1.8)
    axA.text(-0.085, 1.028, "A", transform=axA.transAxes,
             fontsize=13, fontweight="bold", ha="left", va="bottom")

    # ── B ───────────────────────────────────────────────────────────────────
    gsB = outer[0, 1].subgridspec(len(panels), 1, hspace=0.42)
    first = None
    for i, (title, w_sub, n_sub) in enumerate(panels):
        ax = fig.add_subplot(gsB[i, 0], sharey=first)
        if first is None:
            first = ax
        B.panel(
            ax, w_sub, n_sub, b_cos_cols, TIME, title=title, letter=None,
            show_y=True, show_x=(i == len(panels) - 1),
            legend_fontsize=4.2, title_fontsize=8.5,
            lw_scale=0.42, label_fontsize=6.5,
        )
        ax.tick_params(labelsize=5.5)
        if i == 0:
            ax.text(-0.135, 1.055, "B", transform=ax.transAxes,
                    fontsize=13, fontweight="bold", ha="left", va="bottom")

    return fig


def main():
    print(_cfg.describe().splitlines()[0])
    fig = build()
    png = FIG_DIR / "figS20_cortex_cosine_composite.png"
    pdf = FIG_DIR / "figS20_cortex_cosine_composite.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"Saved: {png}")
    print(f"Saved: {pdf}")


if __name__ == "__main__":
    main()
