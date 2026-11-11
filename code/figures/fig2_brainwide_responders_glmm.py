"""
Figure 2 (NEURON-LEVEL GLMM version): sensory responder analysis across brain
regions and sleep states.

The significance stars come from the
neuron-level binomial GLMM (pvalues_{stim}_neuron.csv)

For each stimulus modality (flash, click, puff, all), produces two figures:
    1. Panel plot (2×3): responder % by region family, purely descriptive.
    2. Change-from-wake plot: per-region change in responder % from wake to NREM
       and from wake to REM, with stars from the neuron-level GLMM (BH-FDR).

Inputs:
    data/processed/df_responders.parquet     (from build_responder_dataframe.py)
    data/r_stats/session_counts_{stim}.csv   (from export_session_counts.py)
    data/r_stats/pvalues_{stim}_neuron.csv   (from 2_responders_glmm.R)

Outputs:
    figures/fig2_{stim}_panels_neuron.{png,pdf}
    figures/fig2_{stim}_change_from_wake_neuron.{png,pdf}
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ─── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code"))
import config as _cfg                                            # variant-aware paths
from config import PROCESSED, R_STATS as R_STATS_DIR, FIG_DIR
DATA_PATH = PROCESSED / "df_responders.parquet"

# ─── Constants ────────────────────────────────────────────────────────────
KEEP_STATES = ["W", "N", "R"]
STIM_MAP = [("flash", "Flash"), ("click", "Click"), ("puff", "Puff")]

STATE_COLORS = {"W": "k", "N": "#3B82F6", "R": "#E04B59"}
STATE_LABELS = {"W": "Wake", "N": "NREM", "R": "REM"}

DOT_SIZE = 16
DOT_ALPHA = 0.33
MEAN_SIZE = 75
MEAN_EDGE_W = 1.0
REG_MIN_CLUSTERS = 10
REG_MIN_SUBJECTS = 3

# Region groupings shown in the 2×3 panel layout. The mapping from raw
# histology labels to these groups happens in build_responder_dataframe.py;
# here we just consume the region_group column.
PANEL_DEFS = [
    ("Cortex", ["VISp", "VISpm", "VISam", "VISa", "VISl",
                "RSP", "MOp", "MOs", "ACA", "SSp", "SSs", "AUD"]),
    ("Thalamus", ["LG", "MG", "PO", "PVT", "MD", "LP", "LD",
                  "VPM", "VPL", "CM", "CL", "PF", "PCN", "RT", "VM", "VAL"]),
    ("Basal ganglia", ["CP", "LS", "SNr", "SNc", "SF", "STR"]),
    ("Hippocampus", ["CA1", "CA2", "CA3", "DG", "HPF", "SUB", "POST"]),
    ("Brainstem", ["MB", "SC", "MRN", "IC", "APN", "PPT", "RN", "RPF",
                   "PAG", "NPC", "CS", "PRNc", "VTA", "P", "CUN"]),
    ("Cerebellum", ["CUL", "CENT", "CB"]),
]
PANEL_REGIONS = {r for _, regs in PANEL_DEFS for r in regs}


# ─── Style ────────────────────────────────────────────────────────────────
def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "xtick.labelsize": 11,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "legend.title_fontsize": 11,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "axes.labelpad": 4,
        "axes.titlepad": 8,
    })


# ─── R output loader ──────────────────────────────────────────────────────
def load_glmm_stars(stim):
    """Read neuron-level R GLMM output → {state: {region: stars}}."""
    pv_path = R_STATS_DIR / f"pvalues_{stim}_neuron.csv"
    if not pv_path.exists():
        print(f"  ⚠ {pv_path} not found — no significance stars will appear")
        return {"N": {}, "R": {}}
    pv = pd.read_csv(pv_path)
    stars = {"N": {}, "R": {}}
    for _, row in pv.iterrows():
        st = row["contrast"][0]   # "N vs W" → "N", "R vs W" → "R"
        s = row.get("stars", "")
        if pd.isna(s) or str(s).strip().lower() == "nan":
            s = ""
        stars[st][row["region"]] = str(s).strip()
    return stars


# ─── Panel plot (2×3 region families) ─────────────────────────────────────
def make_panel_plot(df_data, fig_title, fig=None, subplot_spec=None,
                    legend=True, title=True):
    """Six region-family panels of responder %.

    Standalone by default. Pass fig + subplot_spec to draw into an existing figure
    (used by figS6_S7_S9_modality_supplements.py to stack this as panel A); the
    caller then owns the legend and title and should pass legend=False, title=False.
    """
    neuron_resp = (
        df_data.groupby(
            ["subject", "subject_expt_probe", "cluster_ids",
             "region_group", "state"],
            observed=True,
        )
        .agg(is_resp=("is_responder", "any"))
        .reset_index()
    )

    subj_summary = (
        neuron_resp.groupby(
            ["subject", "region_group", "state"], observed=True
        )
        .agg(n_total=("is_resp", "size"), n_resp=("is_resp", "sum"))
        .reset_index()
    )
    subj_summary["pct_resp"] = np.where(
        subj_summary["n_total"] > 0,
        100.0 * subj_summary["n_resp"] / subj_summary["n_total"],
        np.nan,
    )

    # Filter regions with too few neurons total
    total_neurons = neuron_resp.groupby("region_group")[
        ["subject_expt_probe", "cluster_ids"]
    ].apply(lambda g: g.drop_duplicates().shape[0])
    big_rgs = set(total_neurons[total_neurons >= REG_MIN_CLUSTERS].index)
    subj_summary = subj_summary[subj_summary["region_group"].isin(big_rgs)].copy()

    mean_df = (
        subj_summary.groupby(["region_group", "state"], observed=True)["pct_resp"]
        .mean().reset_index(name="mean_pct")
    )

    present = set(subj_summary["region_group"].unique())
    wake_means = mean_df[mean_df["state"] == "W"].set_index(
        "region_group"
    )["mean_pct"].to_dict()

    state_offsets = {"W": -0.15, "N": 0.0, "R": 0.15}
    state_seeds = {"W": 0, "N": 1, "R": 2}

    _standalone = fig is None
    if _standalone:
        fig = plt.figure(figsize=(14, 6.5))
        gs = gridspec.GridSpec(2, 12, figure=fig, hspace=0.35, wspace=0.3)
    else:
        gs = gridspec.GridSpecFromSubplotSpec(2, 12, subplot_spec=subplot_spec,
                                              hspace=0.35, wspace=0.3)
    subplot_specs = [
        gs[0, 0:4],   gs[0, 4:9],   gs[0, 9:12],
        gs[1, 0:4],   gs[1, 4:10],  gs[1, 10:12],
    ]
    axes = [fig.add_subplot(spec) for spec in subplot_specs]

    for ax, (panel_name, base_order) in zip(axes, PANEL_DEFS):
        ax.set_facecolor("white")
        regs = [r for r in base_order if r in present]
        if not regs:
            ax.set_visible(False)
            continue

        regs = sorted(regs, key=lambda r: wake_means.get(r, -1e18), reverse=True)
        xpos = {r: i for i, r in enumerate(regs)}

        ax.grid(True, axis="y", alpha=0.15, lw=0.5, color="gray", zorder=0)
        ax.grid(False, axis="x")
        ax.set_axisbelow(True)

        # Subject dots
        for st in KEEP_STATES:
            sub = subj_summary[
                (subj_summary["state"] == st)
                & (subj_summary["region_group"].isin(regs))
            ]
            if sub.empty:
                continue
            xs = sub["region_group"].map(xpos).values.astype(float)
            np.random.seed(state_seeds[st])
            jit = (np.random.rand(len(xs)) - 0.5) * 0.15 + state_offsets[st]
            ax.scatter(xs + jit, sub["pct_resp"].values,
                       s=DOT_SIZE, color=STATE_COLORS[st], alpha=DOT_ALPHA,
                       edgecolors="none", zorder=2)

        # Mean dots
        for st in KEEP_STATES:
            m = mean_df[
                (mean_df["state"] == st) & (mean_df["region_group"].isin(regs))
            ]
            if m.empty:
                continue
            mx = m["region_group"].map(xpos).values.astype(float) + state_offsets[st]
            ax.scatter(mx, m["mean_pct"].values,
                       s=MEAN_SIZE, color=STATE_COLORS[st],
                       edgecolors="white", linewidths=MEAN_EDGE_W, zorder=6)

        ax.set_title(panel_name, pad=8, fontweight="normal")
        ax.set_xlim(-0.6, len(regs) - 0.4)
        ax.set_xticks(range(len(regs)))
        ax.set_xticklabels(regs, rotation=45, ha="right", fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Responder clusters (%)")
    axes[3].set_ylabel("Responder clusters (%)")
    for i, ax in enumerate(axes):
        if ax.get_visible():
            ax.set_ylim(0, 105)
            ax.set_yticks([0, 25, 50, 75, 100])
            if i not in [0, 3]:
                ax.set_yticklabels([])

    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="None",
                   markerfacecolor=STATE_COLORS[s], markeredgecolor="white",
                   markersize=8, markeredgewidth=0.8)
        for s in KEEP_STATES
    ]
    if legend:
        fig.legend(
            handles, [STATE_LABELS[s] for s in KEEP_STATES],
            loc="center left", bbox_to_anchor=(1.01, 0.5),
            frameon=False, fontsize=10,
        )

    if title:
        fig.text(0.5, 1.02, fig_title, ha="center", va="bottom",
                 fontsize=15, fontweight="bold", transform=fig.transFigure)
    if _standalone:
        plt.subplots_adjust(right=0.95, top=0.92, bottom=0.08)
    return fig


# ─── Change-from-wake plot ────────────────────────────────────────────────
def make_change_from_wake_plot(stim, stim_label, ax=None, title=True):
    """Per-region change from wake, with GLMM stars.

    Standalone by default; pass ax to draw into an existing axes."""
    counts_path = R_STATS_DIR / f"session_counts_{stim}.csv"
    if not counts_path.exists():
        print(f"  {stim}: session_counts not found, skipping")
        return None

    sess = pd.read_csv(counts_path)
    sess = sess[sess["region"].isin(PANEL_REGIONS)].copy()
    sess["pct"] = 100.0 * sess["n_resp"] / sess["n_total"]

    # Subject-level means
    subj = (
        sess.groupby(["subject", "region", "state"], observed=True)
        .agg(n_total=("n_total", "sum"), n_resp=("n_resp", "sum"))
        .reset_index()
    )
    subj["pct"] = 100.0 * subj["n_resp"] / subj["n_total"]

    wide = subj.pivot_table(
        index=["subject", "region"], columns="state",
        values="pct", aggfunc="mean",
    ).reset_index()
    for col in ["W", "N", "R"]:
        if col not in wide.columns:
            wide[col] = np.nan
    wide["dN"] = wide["N"] - wide["W"]
    wide["dR"] = wide["R"] - wide["W"]

    # Filter regions with enough subjects
    region_counts = wide.dropna(subset=["W"]).groupby("region").size()
    ok_regions = set(region_counts[region_counts >= REG_MIN_SUBJECTS].index)
    wide = wide[wide["region"].isin(ok_regions)].copy()

    # Mean change, sort by REM (most decline at left)
    mean_change = wide.groupby("region")[["dN", "dR"]].mean().reset_index()
    mean_change = mean_change.sort_values("dR", ascending=True).reset_index(drop=True)
    ordered_regions = mean_change["region"].tolist()
    if len(ordered_regions) == 0:
        print(f"  {stim_label}: no regions passed filters")
        return None

    stars = load_glmm_stars(stim)

    # Flag regions plotted but missing from GLMM (dropped for non-convergence)
    dropped_N = [r for r in ordered_regions if r not in stars["N"]]
    dropped_R = [r for r in ordered_regions if r not in stars["R"]]
    if dropped_N or dropped_R:
        print(f"  ⚠ {stim_label}: regions plotted but dropped from GLMM:")
        if dropped_N:
            print(f"      NREM: {', '.join(dropped_N)}")
        if dropped_R:
            print(f"      REM:  {', '.join(dropped_R)}")

    n_sig_N = sum(1 for r in ordered_regions if stars["N"].get(r, ""))
    n_sig_R = sum(1 for r in ordered_regions if stars["R"].get(r, ""))
    print(f"\n── {stim_label} (neuron-level GLMM, BH-FDR) ──")
    print(f"  {len(ordered_regions)} regions plotted")
    print(f"  NREM vs Wake: {n_sig_N} significant")
    print(f"  REM  vs Wake: {n_sig_R} significant")

    n_reg = len(ordered_regions)
    xpos = {r: i for i, r in enumerate(ordered_regions)}

    _standalone = ax is None
    if _standalone:
        fig, ax = plt.subplots(figsize=(14, 4.5), dpi=300)
    else:
        fig = ax.figure
    ax.set_facecolor("white")
    ax.axhline(0, color="gray", lw=0.8, ls="--", zorder=1)
    ax.grid(True, axis="y", alpha=0.15, lw=0.5, color="gray", zorder=0)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)

    # Connecting lines between NREM and REM means
    for reg in ordered_regions:
        x = xpos[reg]
        mn = mean_change[mean_change["region"] == reg]
        if not mn.empty:
            yn, yr = mn["dN"].values[0], mn["dR"].values[0]
            if np.isfinite(yn) and np.isfinite(yr):
                ax.plot([x, x], [yn, yr], color="#CCCCCC", lw=0.8, zorder=1)

    # Subject dots
    offsets = {"N": -0.10, "R": 0.10}
    seeds = {"N": 42, "R": 99}
    for st, dcol in [("N", "dN"), ("R", "dR")]:
        sub = wide.dropna(subset=[dcol])
        sub = sub[sub["region"].isin(set(ordered_regions))]
        xs = sub["region"].map(xpos).values.astype(float)
        np.random.seed(seeds[st])
        jit = (np.random.rand(len(xs)) - 0.5) * 0.10 + offsets[st]
        ax.scatter(xs + jit, sub[dcol].values,
                   s=12, color=STATE_COLORS[st], alpha=0.28,
                   edgecolors="none", zorder=2)

    # Mean dots
    for st, dcol in [("N", "dN"), ("R", "dR")]:
        mx = mean_change["region"].map(xpos).values.astype(float) + offsets[st]
        ax.scatter(mx, mean_change[dcol].values,
                   s=60, color=STATE_COLORS[st],
                   edgecolors="white", linewidths=0.8, zorder=6)

    # Significance stars
    for reg in ordered_regions:
        x = xpos[reg]
        mn = mean_change[mean_change["region"] == reg]
        if mn.empty:
            continue
        for st, dcol, off in [("N", "dN", -0.10), ("R", "dR", 0.10)]:
            s = stars[st].get(reg, "")
            if s:
                yval = mn[dcol].values[0]
                nudge = -3.0 if yval < 0 else 3.0
                ax.text(x + off, yval + nudge, s,
                        ha="center",
                        va="top" if yval < 0 else "bottom",
                        fontsize=9, fontweight="bold",
                        color="black", zorder=10)

    ax.set_xlim(-0.6, n_reg - 0.4)
    ax.set_xticks(range(n_reg))
    ax.set_xticklabels(ordered_regions, rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("Change from Wake (%)", fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="None",
                   markerfacecolor=STATE_COLORS[s], markeredgecolor="white",
                   markersize=8, markeredgewidth=0.8)
        for s in ["N", "R"]
    ]
    ax.legend(handles, ["NREM", "REM"], loc="lower right",
              frameon=True, fontsize=10, edgecolor="#DDDDDD")

    if title:
        ax.set_title(stim_label, fontsize=13, fontweight="bold", pad=8)
    if _standalone:
        plt.tight_layout()
    return fig


# ─── Main ─────────────────────────────────────────────────────────────────
def save_fig(fig, name):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    print(f"✓ Saved: {FIG_DIR / name}.png (+ .pdf)")


def main(save=True, show=True):
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PATH)
    # Cohort is a READ-TIME filter (config.select_cohort / DISCO_COHORT). Without it the
    # figure's n was whatever df_responders last happened to hold. Every panel here is
    # stimulus-evoked, so run with DISCO_COHORT=standard (28 animals).
    #
    # NB this filters the DOTS AND MEANS ONLY. The significance stars come from
    # pvalues_{stim}_neuron.csv, fitted by code/analysis/2_responders_glmm.R, which
    # carries its own cohort. If the two disagree the stars will not match the points
    # they sit above -- re-run the R script under the same DISCO_COHORT.
    n0 = len(df)
    df = _cfg.select_cohort(df)
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    print(f"[cohort] df_responders {n0:,} -> {len(df):,} rows "
          f"({'%d probes, %d subjects' % _cfg.cohort_counts(df)})")
    print(f"Loaded {len(df):,} rows from {DATA_PATH.name}")
    print(f"  {df['subject'].nunique()} subjects, "
          f"{df['cluster_ids'].nunique()} clusters")

    # Per-stimulus
    for stim, label in STIM_MAP:
        sub = df[df["stimulus"] == stim]
        if len(sub) == 0:
            continue

        fig_panel = make_panel_plot(sub, f"{label} — Responders")
        if save:
            save_fig(fig_panel, f"fig2_{stim}_panels_neuron")
        if not show:
            plt.close(fig_panel)

        fig_change = make_change_from_wake_plot(stim, label)
        if fig_change is not None:
            if save:
                save_fig(fig_change, f"fig2_{stim}_change_from_wake_neuron")
            if not show:
                plt.close(fig_change)

    # All Modalities (deduplicated)
    fig_panel = make_panel_plot(df, "All Modalities — Responders")
    if save:
        save_fig(fig_panel, "fig2_all_panels_neuron")
    if not show:
        plt.close(fig_panel)

    fig_change = make_change_from_wake_plot("all", "All Modalities")
    if fig_change is not None:
        if save:
            save_fig(fig_change, "fig2_all_change_from_wake_neuron")
        if not show:
            plt.close(fig_change)

    if show:
        plt.show()


if __name__ == "__main__":
    main()