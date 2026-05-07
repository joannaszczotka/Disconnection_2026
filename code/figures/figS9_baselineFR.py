"""
Figure S9: Baseline firing rate of sensory-responsive vs non-responsive clusters.

Top 3x3: violin plots, one panel per (state, stimulus) combination, showing
        baseline FR distributions for responders vs non-responders within
        each anatomical family. Significance brackets/stars from LMM stats
        (BH-FDR corrected within each panel).

Bottom row: W -> N -> R trajectory of mean baseline FR per family
            (pooled across stimuli, "all" condition), responders vs
            non-responders. Shows how the responder/non-responder gap
            evolves across vigilance states.

Inputs:  data/r_stats/baseline/baseline_fr_{state}_{stim}.csv
         data/r_stats/baseline/pvalues_baseline_{state}_{stim}.csv

Outputs: figures/figS9_baseline_fr.png
         figures/figS9_baseline_fr.pdf
"""

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
R_DIR = REPO_ROOT / "data" / "r_stats" / "baseline"
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ─── Config ─────────────────────────────────────────────────────────────────
STATES = ["W", "N", "R"]
STIMS = ["flash", "click", "puff"]
STATE_LABELS = {"W": "Wake", "N": "NREM", "R": "REM"}
STIM_LABELS = {"flash": "Flash", "click": "Click", "puff": "Puff"}

FAMILY_ORDER = [
    "Cortex", "Thalamus", "Hippocampus",
    "Basal_Ganglia", "Brainstem", "Cerebellum",
]
FAMILY_LABELS = {
    "Cortex": "Cortex",
    "Thalamus": "Thalamus",
    "Hippocampus": "Hippocampus",
    "Basal_Ganglia": "Basal ganglia",
    "Brainstem": "Brainstem",
    "Cerebellum": "Cerebellum",
}

C_NON = "#B0B0B0"
C_RESP = {
    "Cortex": "#4A90E2",
    "Thalamus": "#F5A623",
    "Hippocampus": "#BD10E0",
    "Basal_Ganglia": "#50E3C2",
    "Brainstem": "#E94B3C",
    "Cerebellum": "#8B572A",
}

CLIP_PERCENTILE = 99.0
MIN_EACH = 5
DX = 0.20

RNG = np.random.default_rng(42)


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 16,
        "axes.labelsize": 18,
        "axes.titlesize": 20,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 16,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.linewidth": 0.6,
    })


# ─── Data loading ───────────────────────────────────────────────────────────
def load_panel_data(state, stim):
    path = R_DIR / f"baseline_fr_{state}_{stim}.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path)
    d["baseline_hz"] = pd.to_numeric(d["baseline_hz"], errors="coerce")
    d = d[np.isfinite(d["baseline_hz"])].copy()
    d["is_responder"] = d["is_responder"].astype(bool)
    return d


def load_stars(state, stim):
    path = R_DIR / f"pvalues_baseline_{state}_{stim}.csv"
    if not path.exists():
        return {}
    pv = pd.read_csv(path)
    out = {}
    for _, row in pv.iterrows():
        s = row.get("stars", "")
        if pd.isna(s) or str(s).strip().lower() == "nan":
            s = ""
        out[row["family"]] = str(s).strip()
    return out


# ─── Drawing primitives ─────────────────────────────────────────────────────
def draw_violin(ax, data, position, color,
                alpha_v=0.30, alpha_dots=0.35, dot_size=6, width=0.32):
    if len(data) < 3:
        return
    vp = ax.violinplot(
        [data], positions=[position],
        showmeans=False, showmedians=False, showextrema=False,
        widths=width,
    )
    for body in vp["bodies"]:
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(alpha_v)
        body.set_linewidth(0.5)

    jitter = RNG.normal(0, 0.025, len(data))
    ax.scatter(
        np.full(len(data), position) + jitter, data,
        s=dot_size, color=color, alpha=alpha_dots,
        edgecolors="none", zorder=3, rasterized=True,
    )

    mean_val = float(np.mean(data))
    hw = width * 0.35
    ax.plot(
        [position - hw, position + hw], [mean_val, mean_val],
        color="black", linewidth=2.5, solid_capstyle="round", zorder=6,
    )


def draw_violin_panel(ax, d, stars, row_idx, col_idx):
    if d is None:
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes,
                ha="center", va="center", color="gray", fontsize=14)
        return

    all_vals = d["baseline_hz"].values
    y_cap = max(np.nanpercentile(all_vals, CLIP_PERCENTILE), 1e-6)

    for i, family in enumerate(FAMILY_ORDER):
        fam = d[d["family"] == family]
        resp_vals = np.clip(
            fam.loc[fam["is_responder"], "baseline_hz"].values.astype(float),
            0, y_cap,
        )
        non_vals = np.clip(
            fam.loc[~fam["is_responder"], "baseline_hz"].values.astype(float),
            0, y_cap,
        )
        resp_color = C_RESP.get(family, "#4A90E2")

        if len(non_vals) >= MIN_EACH:
            draw_violin(ax, non_vals, i - DX, C_NON)
        if len(resp_vals) >= MIN_EACH:
            draw_violin(ax, resp_vals, i + DX, resp_color)

        s = stars.get(family, "")
        if s and len(resp_vals) >= MIN_EACH and len(non_vals) >= MIN_EACH:
            y_bar = y_cap * 1.00
            tick_h = y_cap * 0.02
            ax.plot(
                [i - DX, i - DX, i + DX, i + DX],
                [y_bar - tick_h, y_bar, y_bar, y_bar - tick_h],
                color="black", linewidth=1.0, clip_on=False,
            )
            ax.text(i, y_bar + y_cap * 0.01, s,
                    ha="center", va="bottom",
                    fontsize=13, fontweight="bold", color="black",
                    clip_on=False)

    ax.set_ylim(-y_cap * 0.02, y_cap * 1.15)
    ax.set_xticks(range(len(FAMILY_ORDER)))
    ax.set_xticklabels(
        [FAMILY_LABELS[f] for f in FAMILY_ORDER],
        fontsize=14, rotation=35, ha="right",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.12, linewidth=0.4)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.6, len(FAMILY_ORDER) - 0.4)


def draw_trajectory_panel(ax, family, traj_data, is_first):
    resp_color = C_RESP.get(family, "#4A90E2")
    fam_label = FAMILY_LABELS.get(family, family)

    means_resp, means_non, sems_resp, sems_non = [], [], [], []
    for state in STATES:
        d = traj_data.get(state)
        if d is None:
            means_resp.append(np.nan); means_non.append(np.nan)
            sems_resp.append(np.nan); sems_non.append(np.nan)
            continue
        fam = d[d["family"] == family]
        rv = fam.loc[fam["is_responder"], "baseline_hz"].values.astype(float)
        nv = fam.loc[~fam["is_responder"], "baseline_hz"].values.astype(float)
        means_resp.append(float(np.mean(rv)) if len(rv) >= MIN_EACH else np.nan)
        means_non.append(float(np.mean(nv)) if len(nv) >= MIN_EACH else np.nan)
        sems_resp.append(
            float(np.std(rv, ddof=1) / np.sqrt(len(rv))) if len(rv) >= MIN_EACH else np.nan
        )
        sems_non.append(
            float(np.std(nv, ddof=1) / np.sqrt(len(nv))) if len(nv) >= MIN_EACH else np.nan
        )

    x = np.arange(len(STATES))

    ax.errorbar(
        x, means_non, yerr=sems_non,
        color=C_NON, linewidth=2.0, linestyle="--",
        marker="o", markersize=7,
        markeredgecolor="white", markeredgewidth=1.0,
        capsize=3, capthick=1.2, zorder=4, label="Non-resp",
    )
    ax.errorbar(
        x, means_resp, yerr=sems_resp,
        color=resp_color, linewidth=2.5, linestyle="-",
        marker="o", markersize=8,
        markeredgecolor="white", markeredgewidth=1.2,
        capsize=3, capthick=1.2, zorder=5, label="Resp",
    )

    ax.set_title(fam_label, fontsize=16, fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels([STATE_LABELS[s] for s in STATES], fontsize=15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.12, linewidth=0.4)
    ax.set_axisbelow(True)

    if is_first:
        ax.set_ylabel("Mean FR (Hz)", fontsize=16, fontweight="bold")
        ax.legend(fontsize=13, loc="best", frameon=True, edgecolor="#DDDDDD")


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    setup_style()

    fig = plt.figure(figsize=(22, 22))
    gs = gridspec.GridSpec(
        4, 6, figure=fig,
        height_ratios=[1, 1, 1, 0.85],
        hspace=0.35, wspace=0.35,
    )

    # 3x3 violin grid (each panel spans 2 of 6 columns)
    violin_axes = [
        [fig.add_subplot(gs[r, c * 2:(c + 1) * 2]) for c in range(3)]
        for r in range(3)
    ]

    # 6 trajectory panels along the bottom
    traj_axes = [fig.add_subplot(gs[3, i]) for i in range(6)]

    # Top 3x3: violins
    for row_idx, state in enumerate(STATES):
        for col_idx, stim in enumerate(STIMS):
            ax = violin_axes[row_idx][col_idx]
            d = load_panel_data(state, stim)
            stars = load_stars(state, stim)
            draw_violin_panel(ax, d, stars, row_idx, col_idx)

            if col_idx == 0:
                ax.set_ylabel(
                    f"{STATE_LABELS[state]}\nBaseline FR (Hz)",
                    fontsize=17, fontweight="bold",
                )
            if row_idx == 0:
                ax.set_title(
                    STIM_LABELS[stim],
                    fontsize=20, fontweight="bold", pad=14,
                )

    # Bottom row: trajectories (pooled across stimuli, "all" condition)
    traj_data = {state: load_panel_data(state, "all") for state in STATES}
    for idx, family in enumerate(FAMILY_ORDER):
        draw_trajectory_panel(traj_axes[idx], family, traj_data, is_first=(idx == 0))

    # Global legend
    legend_handles = [
        mpatches.Patch(facecolor=C_NON, alpha=0.5, edgecolor="gray",
                       linewidth=1.0, label="Non-responder"),
        mpatches.Patch(facecolor="#4A90E2", alpha=0.5, edgecolor="#4A90E2",
                       linewidth=1.0, label="Responder"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center",
        bbox_to_anchor=(0.5, 1.005), ncol=2,
        frameon=True, edgecolor="#CCCCCC",
        fontsize=18, fancybox=False,
        handlelength=2.5, handleheight=1.5,
        borderpad=0.8, columnspacing=3.0,
    )

    fig.suptitle(
        "Baseline firing rate: responders vs non-responders",
        fontsize=22, fontweight="bold", y=1.04,
    )

    out_png = FIG_DIR / "figS9_baseline_fr.png"
    out_pdf = FIG_DIR / "figS9_baseline_fr.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved {out_png}")
    print(f"Saved {out_pdf}")
    plt.show()


if __name__ == "__main__":
    main()