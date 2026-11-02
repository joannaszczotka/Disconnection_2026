"""
Figure S19a — cortex wake-template cosine, faceted region × stimulus.

Same data as Fig 4 RIGHT panel (cosine_wake_template_crossstate), split into a
9 (region) × 3 (stimulus) grid. Curves are mean ± SEM of the wake-template
cosine, one colour per vigilance state.

Inputs:
  data/processed/cosine_curves/cosine_wake_template_crossstate/{cosine_curves,time_grid}.csv

Outputs:
  figures/figS19a_cosine_grid_wake_template.{png,pdf}
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
WT_DIR = _cfg.PROCESSED / "cosine_curves" / "cosine_wake_template_crossstate"
FIG_DIR = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ─── Style ──────────────────────────────────────────────────────────────────
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial"],
    "font.size": 8,
    "axes.linewidth": 0.5,
    "figure.dpi": 250,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ─── Constants ──────────────────────────────────────────────────────────────
REGION_ORDER = ["VISp", "VISpm", "VISa", "VISam", "SSp", "MOp", "MOs", "ACA", "RSP"]
STIM_ORDER = ["click", "flash", "puff"]          # data values (lowercase)
STIM_LABEL = {"click": "Click", "flash": "Flash", "puff": "Puff"}
STATES = ["W", "N", "R"]
COL = {"W": "#2d2d2d", "N": "#3a7ebf", "R": "#c44e52"}
LAB = {"W": "Wake", "N": "NREM", "R": "REM"}
XLIM = (-50, 400)

# ─── Load ───────────────────────────────────────────────────────────────────
# Wrapped in a function (2026-10-28) so the composite figS19_cortex_cosine_composite.py
# can reuse the grid without this module rendering and saving on import. Standalone
# behaviour is unchanged: __main__ below calls these in the same order.
def load_curves():
    df = pd.read_csv(WT_DIR / "cosine_curves.csv")
    # Cohort: READ-TIME filter (config.select_cohort / DISCO_COHORT).
    _n0 = len(df); df = _cfg.select_cohort(df)
    print(f"[cohort] cosine_curves {_n0:,} -> {len(df):,} rows")
    t_ms = pd.read_csv(WT_DIR / "time_grid.csv")["time_s"].values * 1000.0
    cos_cols = [c for c in df.columns if c.startswith("cos_")]

    region_col = "region" if "region" in df.columns else "region_group"
    state_col = "measure_state" if "measure_state" in df.columns else "state"
    stim_col = next((c for c in ("stimulus", "stim", "modality") if c in df.columns), None)
    if stim_col is None:
        raise KeyError("No stimulus column found (looked for stimulus/stim/modality).")

    df["_stim"] = df[stim_col].astype(str).str.lower()
    df = df[df[region_col].isin(REGION_ORDER) & df["_stim"].isin(STIM_ORDER)].copy()
    print(f"Loaded {len(df)} curves | regions={df[region_col].nunique()} stim={df['_stim'].nunique()}")
    return df, t_ms, cos_cols, region_col, state_col


def mean_sem(sub, cos_cols):
    vals = sub[cos_cols].values
    m = np.nanmean(vals, axis=0)
    n_finite = np.sum(np.isfinite(vals), axis=0).clip(1)
    sem = np.nanstd(vals, axis=0, ddof=1) / np.sqrt(n_finite)
    return m, sem


# ═══ FIGURE ═════════════════════════════════════════════════════════════════
def draw_grid(df, t_ms, cos_cols, region_col, state_col,
              fig=None, subplot_spec=None, legend=True, label_fontsize=9,
              title_fontsize=11, tick_fontsize=6, xlabel_fontsize=7, lw=1.3):
    """Draw the region x stimulus grid.

    With `fig` and `subplot_spec` the grid is drawn into a caller's figure (the
    composite); with neither it creates its own figure, as the standalone script does.
    Returns (fig, axes)."""
    nr, nc = len(REGION_ORDER), len(STIM_ORDER)
    if subplot_spec is None:
        fig, axes = plt.subplots(nr, nc, figsize=(5.5, 1.05 * nr),
                                 sharex=True, sharey="row")
    else:
        gs = subplot_spec.subgridspec(nr, nc, hspace=0.25, wspace=0.28)
        axes = np.empty((nr, nc), dtype=object)
        for ri in range(nr):
            for ci in range(nc):
                shx = axes[0, ci] if ri else None
                shy = axes[ri, 0] if ci else None     # sharey="row"
                axes[ri, ci] = fig.add_subplot(gs[ri, ci], sharex=shx, sharey=shy)
                if ri < nr - 1:
                    axes[ri, ci].tick_params(labelbottom=False)
                if ci > 0:
                    axes[ri, ci].tick_params(labelleft=False)

    for ri, reg in enumerate(REGION_ORDER):
        for ci, stim in enumerate(STIM_ORDER):
            ax = axes[ri, ci]
            facet = df[(df[region_col] == reg) & (df["_stim"] == stim)]
            for st in STATES:
                sub = facet[facet[state_col] == st]
                if sub.empty:
                    continue
                m, sem = mean_sem(sub, cos_cols)
                ax.fill_between(t_ms, m - sem, m + sem, color=COL[st], alpha=0.12, lw=0)
                ax.plot(t_ms, m, color=COL[st], lw=lw, zorder=3)

            ax.axvline(0, color="k", ls="--", lw=0.5, alpha=0.3)
            ax.axhline(0, color="k", lw=0.3, alpha=0.15)
            ax.set_xlim(*XLIM)

            if ri == 0:
                ax.set_title(STIM_LABEL[stim], fontsize=title_fontsize,
                             fontweight="bold", pad=6)
            if ci == 0:
                ax.set_ylabel(reg, fontsize=label_fontsize, fontweight="bold",
                              rotation=90, labelpad=6)
            if ri == nr - 1:
                ax.set_xlabel("Time from peak (ms)", fontsize=xlabel_fontsize)
            ax.tick_params(labelsize=tick_fontsize)

    if legend:
        handles = [Line2D([0], [0], color=COL[s], lw=2, label=LAB[s]) for s in STATES]
        fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=9,
                   frameon=False, bbox_to_anchor=(0.5, 1.005))
    return fig, axes


def legend_handles():
    """The Wake/NREM/REM key, so a composite can place it itself."""
    return [Line2D([0], [0], color=COL[s], lw=2, label=LAB[s]) for s in STATES]


if __name__ == "__main__":
    df, t_ms, cos_cols, region_col, state_col = load_curves()
    fig, _ = draw_grid(df, t_ms, cos_cols, region_col, state_col)
    fig.suptitle("Cortex — wake-template cosine by region and stimulus",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.99])

    png = FIG_DIR / "figS19a_cosine_grid_wake_template.png"
    pdf = FIG_DIR / "figS19a_cosine_grid_wake_template.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print("Saved:", png)
    print("Saved:", pdf)
