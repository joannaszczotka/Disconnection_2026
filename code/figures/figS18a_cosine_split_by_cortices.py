"""
Figure S18a — cortex wake-template cosine, faceted region × stimulus.

Same data as Fig 4 RIGHT panel (cosine_wake_template_crossstate), split into a
9 (region) × 3 (stimulus) grid. Curves are mean ± SEM of the wake-template
cosine, one colour per vigilance state.

Inputs:
  data/processed/cosine_curves/cosine_wake_template_crossstate/{cosine_curves,time_grid}.csv

Outputs:
  figures/figS18a_cosine_grid_wake_template.{png,pdf}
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
df = pd.read_csv(WT_DIR / "cosine_curves.csv")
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


def mean_sem(sub):
    vals = sub[cos_cols].values
    m = np.nanmean(vals, axis=0)
    n_finite = np.sum(np.isfinite(vals), axis=0).clip(1)
    sem = np.nanstd(vals, axis=0, ddof=1) / np.sqrt(n_finite)
    return m, sem


# ═══ FIGURE ═════════════════════════════════════════════════════════════════
nr, nc = len(REGION_ORDER), len(STIM_ORDER)
fig, axes = plt.subplots(nr, nc, figsize=(5.5, 1.05 * nr),
                         sharex=True, sharey="row")

for ri, reg in enumerate(REGION_ORDER):
    for ci, stim in enumerate(STIM_ORDER):
        ax = axes[ri, ci]
        facet = df[(df[region_col] == reg) & (df["_stim"] == stim)]
        for st in STATES:
            sub = facet[facet[state_col] == st]
            if sub.empty:
                continue
            m, sem = mean_sem(sub)
            ax.fill_between(t_ms, m - sem, m + sem, color=COL[st], alpha=0.12, lw=0)
            ax.plot(t_ms, m, color=COL[st], lw=1.3, zorder=3)

        ax.axvline(0, color="k", ls="--", lw=0.5, alpha=0.3)
        ax.axhline(0, color="k", lw=0.3, alpha=0.15)
        ax.set_xlim(*XLIM)

        if ri == 0:
            ax.set_title(STIM_LABEL[stim], fontsize=11, fontweight="bold", pad=6)
        if ci == 0:
            ax.set_ylabel(reg, fontsize=9, fontweight="bold", rotation=90, labelpad=6)
        if ri == nr - 1:
            ax.set_xlabel("Time from peak (ms)", fontsize=7)
        ax.tick_params(labelsize=6)

handles = [Line2D([0], [0], color=COL[s], lw=2, label=LAB[s]) for s in STATES]
fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=9,
           frameon=False, bbox_to_anchor=(0.5, 1.005))
fig.suptitle("Cortex — wake-template cosine by region and stimulus",
             fontsize=12, fontweight="bold", y=1.02)
fig.tight_layout(rect=[0, 0, 1, 0.99])

png = FIG_DIR / "figS18a_cosine_grid_wake_template.png"
pdf = FIG_DIR / "figS18a_cosine_grid_wake_template.pdf"
fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
print("Saved:", png)
print("Saved:", pdf)
plt.show()