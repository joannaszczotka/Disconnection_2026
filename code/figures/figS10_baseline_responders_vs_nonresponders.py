"""
Figure S10: Baseline firing rate of sensory-responsive vs non-responsive clusters.

Top 3x3: violin plots, one panel per (state, stimulus) combination, showing
        baseline FR distributions for responders vs non-responders within
        each anatomical family. Significance brackets/stars from the LMM
        (BH-FDR corrected within each panel).

Bottom row: W -> N -> R trajectory of mean baseline FR per family
            (pooled across stimuli, "all" condition), responders vs
            non-responders. Shows how the responder/non-responder gap
            evolves across vigilance states.

This version is matched to the updated 5_baselineslog_lmm.R:
    - All panels use a log y-axis so the visual scale matches the
      log2-transformed LMM (otherwise readers see linear-scale violins
      under significance from a log-scale test, which is incoherent).
    - A 0.01 Hz floor is applied before plotting, consistent with the
      LMM's pmax(FR, 0.01) before log2.
    - Family labels are marked with a small dagger (†) when the floor
      flag is set in any panel that family appears in (group mean
      <= 0.05 Hz), signalling that the log2 transform is amplifying
      sampling noise for that family.

Inputs:  data/r_stats/<artifact>/baseline/baseline_fr_{state}_{stim}.csv
         data/r_stats/baseline/pvalues_baseline_{state}_{stim}.csv
            (must include the floor_flag column from the updated R script)

Outputs: figures/figS10_baseline_fr.png
         figures/figS10_baseline_fr.pdf
"""

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
R_DIR = _cfg.R_STATS / "baseline"
FIG_DIR = _cfg.FIG_DIR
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
FR_FLOOR = 0.01      # Hz; matches the floor applied by the LMM before log2
FLAG_FLOOR = "\u2020"  # †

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
    # Cohort: READ-TIME filter (config.select_cohort / DISCO_COHORT). These files key the
    # probe as `session` ("ANPIX27-Julius_discoflow-day1_imec0"); the `subject` column
    # carries a "_discoflow" suffix and will NOT match the cohort lists, so pass session.
    #
    # baseline_hz itself is artifact-INVARIANT (verified 2026-10-28: 0 of 26,974 click
    # values differ raw vs masked, likewise puff and flash -- the baseline window is
    # pre-stimulus and the mask is post-stimulus behind a causal kernel). `is_responder`
    # in the same file is NOT: 1,074 click and 1,064 puff neurons flip, 0 for flash.
    # This figure splits ON is_responder, so it must still run masked.
    _n0 = len(d); d = _cfg.select_cohort(d, "session")
    print(f"[cohort] baseline_fr_{state}_{stim} {_n0:,} -> {len(d):,} rows")
    d["baseline_hz"] = pd.to_numeric(d["baseline_hz"], errors="coerce")
    d = d[np.isfinite(d["baseline_hz"])].copy()
    d["is_responder"] = d["is_responder"].astype(bool)
    # Apply the same floor the LMM uses
    d["baseline_hz"] = d["baseline_hz"].clip(lower=FR_FLOOR)
    return d


def load_stats(state, stim):
    """Returns {family: {stars, floor_flag}}."""
    path = R_DIR / f"pvalues_baseline_{state}_{stim}.csv"
    if not path.exists():
        return {}
    pv = pd.read_csv(path)
    out = {}
    for _, row in pv.iterrows():
        stars = row.get("stars", "")
        if pd.isna(stars) or str(stars).strip().lower() == "nan":
            stars = ""
        out[row["family"]] = {
            "stars": str(stars).strip(),
            "floor_flag": bool(row.get("floor_flag", False)),
        }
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

    # Geometric mean is the natural centre on a log axis (= mean of log2 values)
    log_mean = float(np.mean(np.log2(np.clip(data, FR_FLOOR, None))))
    centre = 2 ** log_mean
    hw = width * 0.35
    ax.plot(
        [position - hw, position + hw], [centre, centre],
        color="black", linewidth=2.5, solid_capstyle="round", zorder=6,
    )


def draw_violin_panel(ax, d, stats, row_idx, col_idx):
    if d is None:
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes,
                ha="center", va="center", color="gray", fontsize=14)
        return

    all_vals = d["baseline_hz"].values
    y_cap = max(np.nanpercentile(all_vals, CLIP_PERCENTILE), FR_FLOOR * 10)

    for i, family in enumerate(FAMILY_ORDER):
        fam = d[d["family"] == family]
        resp_vals = np.clip(
            fam.loc[fam["is_responder"], "baseline_hz"].values.astype(float),
            FR_FLOOR, y_cap,
        )
        non_vals = np.clip(
            fam.loc[~fam["is_responder"], "baseline_hz"].values.astype(float),
            FR_FLOOR, y_cap,
        )
        resp_color = C_RESP.get(family, "#4A90E2")

        if len(non_vals) >= MIN_EACH:
            draw_violin(ax, non_vals, i - DX, C_NON)
        if len(resp_vals) >= MIN_EACH:
            draw_violin(ax, resp_vals, i + DX, resp_color)

        info = stats.get(family, {})
        s = info.get("stars", "")
        if s and len(resp_vals) >= MIN_EACH and len(non_vals) >= MIN_EACH:
            # Multiplicative offsets on a log axis
            y_bar = y_cap
            tick_low = y_bar / 1.04
            text_y = y_bar * 1.08
            ax.plot(
                [i - DX, i - DX, i + DX, i + DX],
                [tick_low, y_bar, y_bar, tick_low],
                color="black", linewidth=1.0, clip_on=False,
            )
            ax.text(i, text_y, s,
                    ha="center", va="bottom",
                    fontsize=13, fontweight="bold", color="black",
                    clip_on=False)

    # Log y-axis to match log2(FR) LMM
    ax.set_yscale("log")
    ax.set_ylim(FR_FLOOR * 0.9, y_cap * 1.5)

    # X-tick labels: add † if floor-flagged in this panel
    xtick_labels = []
    for f in FAMILY_ORDER:
        lbl = FAMILY_LABELS[f]
        if stats.get(f, {}).get("floor_flag", False):
            lbl = lbl + FLAG_FLOOR
        xtick_labels.append(lbl)
    ax.set_xticks(range(len(FAMILY_ORDER)))
    ax.set_xticklabels(xtick_labels, fontsize=14, rotation=35, ha="right")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", which="both", alpha=0.12, linewidth=0.4)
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
        # Geometric mean ± log-space SEM (then back-transformed):
        if len(rv) >= MIN_EACH:
            lrv = np.log2(np.clip(rv, FR_FLOOR, None))
            means_resp.append(2 ** float(np.mean(lrv)))
            sems_resp.append(
                float(np.std(lrv, ddof=1) / np.sqrt(len(lrv)))
            )
        else:
            means_resp.append(np.nan); sems_resp.append(np.nan)
        if len(nv) >= MIN_EACH:
            lnv = np.log2(np.clip(nv, FR_FLOOR, None))
            means_non.append(2 ** float(np.mean(lnv)))
            sems_non.append(
                float(np.std(lnv, ddof=1) / np.sqrt(len(lnv)))
            )
        else:
            means_non.append(np.nan); sems_non.append(np.nan)

    x = np.arange(len(STATES))

    # Error bars are in log2-space SE; convert to asymmetric Hz bars for log axis
    def asym_err(mean, log_se):
        if np.isnan(mean) or np.isnan(log_se):
            return np.nan, np.nan
        lower = mean - mean * (2 ** -log_se)   # how far below the mean
        upper = mean * (2 ** log_se) - mean    # how far above
        return lower, upper

    err_non = np.array([asym_err(m, s) for m, s in zip(means_non, sems_non)]).T
    err_resp = np.array([asym_err(m, s) for m, s in zip(means_resp, sems_resp)]).T

    ax.errorbar(
        x, means_non, yerr=err_non,
        color=C_NON, linewidth=2.0, linestyle="--",
        marker="o", markersize=7,
        markeredgecolor="white", markeredgewidth=1.0,
        capsize=3, capthick=1.2, zorder=4, label="Non-resp",
    )
    ax.errorbar(
        x, means_resp, yerr=err_resp,
        color=resp_color, linewidth=2.5, linestyle="-",
        marker="o", markersize=8,
        markeredgecolor="white", markeredgewidth=1.2,
        capsize=3, capthick=1.2, zorder=5, label="Resp",
    )

    ax.set_title(fam_label, fontsize=16, fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels([STATE_LABELS[s] for s in STATES], fontsize=15)
    ax.set_yscale("log")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", which="both", alpha=0.12, linewidth=0.4)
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

    # 3x3 violin grid
    violin_axes = [
        [fig.add_subplot(gs[r, c * 2:(c + 1) * 2]) for c in range(3)]
        for r in range(3)
    ]

    # 6 trajectory panels
    traj_axes = [fig.add_subplot(gs[3, i]) for i in range(6)]

    # Top 3x3: violins on log y-axis
    for row_idx, state in enumerate(STATES):
        for col_idx, stim in enumerate(STIMS):
            ax = violin_axes[row_idx][col_idx]
            d = load_panel_data(state, stim)
            stats = load_stats(state, stim)
            draw_violin_panel(ax, d, stats, row_idx, col_idx)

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

    # Bottom row: trajectories (all-modalities, log y-axis, geometric means)
    traj_data = {state: load_panel_data(state, "all") for state in STATES}
    for idx, family in enumerate(FAMILY_ORDER):
        draw_trajectory_panel(
            traj_axes[idx], family, traj_data, is_first=(idx == 0)
        )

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
        "Baseline firing rate: responders vs non-responders "
        "(log scale; LMM on log\u2082 FR)",
        fontsize=22, fontweight="bold", y=1.04,
    )

    out_png = FIG_DIR / "figS10_baseline_fr.png"
    out_pdf = FIG_DIR / "figS10_baseline_fr.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved {out_png}")
    print(f"Saved {out_pdf}")
    plt.show()


if __name__ == "__main__":
    main()