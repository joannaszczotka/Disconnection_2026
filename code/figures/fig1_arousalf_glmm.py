"""
Figure 1: Arousal rates by sleep state across stimulus modalities (GLMM).

Renders the arousal-rate bar figure (NREM vs REM × flash/click/puff/all) with
BH-FDR significance brackets drawn below the bars. Per-animal dots overlay
the group means; the stats come from a binomial GLMM fit in R
(code/analysis/1_arousal_glmm.R).

This script reads the GLMM results CSV for the bracket p-values and produces
 the figure. 

OR convention (for context): OR > 1 indicates higher arousal odds in the
FIRST category relative to the second.

Layout notes:
    - Per-bar percentage labels are placed BELOW the x-axis, rotated 90°.
    - Pairwise significance brackets are drawn BELOW the bars, between
      the axis and the rotated labels.
    - Stimulus icons are added separately at the top — x-tick labels at
      the bottom are suppressed.

Inputs (relative to repo root):
    data/processed/df_trials.parquet
        Built by code/preprocessing/build_trial_dataframe.py
        Columns: animal, session, state {N,IS,R}, arousal {Y,N}, stimulus
        Used here only for descriptive per-animal bars/dots.
    tables/table_s2_arousal_glmm.csv
        Written by code/analysis/1_arousal_glmm.R (source of truth for stats).
        Columns: panel, comparison, within, OR, ci_low, ci_high, z, pval, pval_bh
        Used here only for the bracket p-values (panel A, "N vs R" rows).

Outputs:
    figures/fig1_arousal_rates_glmm.{png,pdf}
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ─── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
DATA_PATH = _cfg.PROCESSED / "df_trials.parquet"
STATS_PATH = _cfg.TAB_DIR / "table_s2_arousal_glmm.csv"
FIG_DIR = _cfg.FIG_DIR

# ─── Constants ────────────────────────────────────────────────────────────
# Restrict analyses to these three stimulus modalities; movie and USV
# trials in the source data are excluded throughout (matches paper Methods).
STIMULI = ["flash", "click", "puff"]

CONDS = ["flash", "click", "puff", "all"]
STATE_ORDER = ["N", "R"]
STATE_LABELS = {"N": "NREM", "R": "REM"}

PALETTE = {"N": "#3B82F6", "R": "#E04B59"}


# ─── Summaries ────────────────────────────────────────────────────────────
def summarize_by_animal(sub_df, animals, states):
    """Per-animal arousal rate by state, plus pooled mean."""
    grp = (
        sub_df.groupby(["animal", "state"])
        .agg(
            total_trials=("state", "size"),
            arousal_trials=("arousal", lambda x: (x == "Y").sum()),
        )
        .reset_index()
    )
    idx = pd.MultiIndex.from_product([animals, states], names=["animal", "state"])
    grp = grp.set_index(["animal", "state"]).reindex(idx, fill_value=0).reset_index()
    grp["percent_arousal"] = np.where(
        grp["total_trials"] > 0,
        100.0 * grp["arousal_trials"] / grp["total_trials"],
        np.nan,
    )
    # PER-ANIMAL MEAN, NOT THE TRIAL-LEVEL POOLED RATE (JS, 2026-11-30). The bar is drawn
    # through the per-animal dots, so it has to BE their mean. Summing counts across
    # animals and dividing weights each animal by how many trials it happened to
    # contribute: in REM that set the bar at 5.7% while 19 of its own 26 dots lay below
    # it, because nine animals never aroused from REM and the few that did hold most of
    # the REM trials. It also put this descriptive at odds with the binomial GLMM in
    # 1_arousal_glmm.R, which carries animal as a random effect for precisely that reason.
    # Summed counts are kept -- the n labels below the bars still report trials.
    avg = grp.groupby("state")[["total_trials", "arousal_trials"]].sum().reset_index()
    avg["percent_arousal"] = (
        grp.groupby("state")["percent_arousal"].mean()      # NaN (no trials) skipped
           .reindex(avg["state"]).values
    )
    return avg, grp


# ─── Plot helpers ─────────────────────────────────────────────────────────
def pval_to_stars(p):
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def add_bracket_below(
    ax, x1, x2, y_line, p, tic_h=2.0, fontsize=20, show_ns=False
):
    """Bracket drawn BELOW the bars (at negative y).

    Tics point UP toward the bars; stars sit BELOW the horizontal line.
    """
    s = pval_to_stars(p)
    if not s or (s == "ns" and not show_ns):
        return
    ax.plot(
        [x1, x1, x2, x2],
        [y_line + tic_h, y_line, y_line, y_line + tic_h],
        color="black",
        lw=1.3,
        clip_on=False,
    )
    ax.text(
        (x1 + x2) / 2,
        y_line - 0.8,
        s,
        ha="center",
        va="top",
        fontsize=fontsize,
        fontweight="bold",
        clip_on=False,
    )


# ─── Plot ─────────────────────────────────────────────────────────────────
def make_figure(
    avg_all,
    dots_all,
    state_bh_by_key,
    title="",
    show_ns=False,
):
    BG = "white"
    DOT_ALPHA, DOT_SIZE, PCT_FSIZE = 0.85, 50, 22

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.sans-serif": ["DejaVu Sans"],
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "font.size": 22,
        "axes.titlesize": 28,
        "axes.labelsize": 28,
        "xtick.labelsize": 28,
        "ytick.labelsize": 24,
    })
    np.random.seed(0)

    # Taller figure to accommodate rotated labels below the axis
    fig, ax = plt.subplots(figsize=(14, 14))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    x = np.arange(len(CONDS))
    w = 0.24
    # Two states → two positions per condition
    state_offsets = {"N": -w / 2.0, "R": +w / 2.0}

    ax.set_xlim(-0.7, len(CONDS) - 0.3)
    # ylim extended below 0 just enough for brackets + rotated labels.
    ax.set_ylim(-18, 110)
    ax.grid(False)

    # ─── Bars + dots ──────────────────────────────────────────────────
    trial_map = {}
    for i, cond in enumerate(CONDS):
        for st in STATE_ORDER:
            x0 = x[i] + state_offsets[st]
            row = avg_all[(avg_all["cond"] == cond) & (avg_all["state"] == st)]
            if len(row) == 0:
                pct, a, t = 0.0, 0, 0
            else:
                pct = float(row["percent_arousal"].iloc[0])
                a = int(row["arousal_trials"].iloc[0])
                t = int(row["total_trials"].iloc[0])
            trial_map[(cond, st)] = (a, t, pct)

            ax.bar(
                x0,
                pct,
                width=w * 0.92,
                facecolor="none",
                edgecolor=PALETTE[st],
                linewidth=3.2,
                zorder=6,
            )

            dsub = dots_all[
                (dots_all["cond"] == cond) & (dots_all["state"] == st)
            ].copy()
            dsub = dsub[np.isfinite(dsub["percent_arousal"])]
            if len(dsub) > 0:
                jitter = (np.random.rand(len(dsub)) - 0.5) * (w * 0.42)
                ax.scatter(
                    np.full(len(dsub), x0) + jitter,
                    dsub["percent_arousal"].values,
                    s=DOT_SIZE,
                    color=PALETTE[st],
                    alpha=DOT_ALPHA,
                    edgecolors="white",
                    linewidths=0.6,
                    zorder=4,
                )

    # ─── Significance brackets (below bars) ───────────────────────────
    # Only one pair (N vs R) per condition, so a single level near the axis.
    BRACKET_LEVEL = -3.0
    for i, cond in enumerate(CONDS):
        x1 = x[i] + state_offsets["N"]
        x2 = x[i] + state_offsets["R"]
        d = state_bh_by_key.get(("N", "R", cond), {})
        p_bh = d.get("pval_bh", np.nan)
        add_bracket_below(ax, x1, x2, BRACKET_LEVEL, p_bh, show_ns=show_ns)

    # ─── Rotated percentage labels (below brackets) ───────────────────
    # In data coords so they sit at a fixed distance from the brackets.
    LABEL_Y = -7.0
    for i, cond in enumerate(CONDS):
        for st in STATE_ORDER:
            x0 = x[i] + state_offsets[st]
            _, _, pct = trial_map[(cond, st)]
            ax.text(
                x0,
                LABEL_Y,
                f"{pct:.1f}%",
                ha="center",
                va="top",
                rotation=90,
                fontsize=PCT_FSIZE,
                fontweight=700,
                color="black",
                clip_on=False,
            )

    # ─── Axes styling ─────────────────────────────────────────────────
    ax.set_xticks(x)
    # Suppress bottom tick labels — stimulus icons are added at the top
    # separately. tick_params kills both ticks and labels.
    ax.tick_params(axis="x", length=0, labelbottom=False)
    ax.set_ylabel("Arousal rate (%)", labelpad=14)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    # Only show left spine within the data region (0-100), not the
    # extended ylim that exists for brackets/labels.
    ax.spines["left"].set_bounds(0, 100)
    ax.spines["left"].set_linewidth(1.2)
    ax.tick_params(axis="y", length=6, width=1.2)
    if title:
        ax.set_title(title, pad=14, fontweight=700)

    # ─── Legend (upper-right, empty corner) ───────────────────────────
    state_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=16,
            markerfacecolor=PALETTE[s],
            markeredgecolor="white",
            markeredgewidth=0.9,
        )
        for s in STATE_ORDER
    ]
    ax.legend(
        state_handles,
        [STATE_LABELS[s] for s in STATE_ORDER],
        title="Arousal from state",
        loc="upper right",
        frameon=False,
        fontsize=22,
        title_fontsize=24,
        labelspacing=0.6,
    )

    fig.tight_layout()
    return fig


# ─── Main ─────────────────────────────────────────────────────────────────
def main(save=True, show=True):
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Load trials (same parquet 1_arousal_glmm.R reads) — descriptive bars/dots only
    df_trials = pd.read_parquet(DATA_PATH)
    # Cohort is a READ-TIME filter (config.select_cohort / DISCO_COHORT); without it
    # the figure's n is whatever the staged input last held.
    _n0 = len(df_trials)
    df_trials = _cfg.select_cohort_by(df_trials, "animal", "session")
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    print(f"[cohort] df_trials {_n0:,} -> {len(df_trials):,} rows")
    df_trials = df_trials[df_trials["stimulus"].isin(STIMULI)].copy()
    df_nr = df_trials[df_trials["state"].isin(STATE_ORDER)].copy()
    animals = sorted(df_trials["animal"].unique())

    # Per-animal summaries for the bars/dots
    avg_rows, dot_rows = [], []
    for cond in CONDS:
        sub = df_nr if cond == "all" else df_nr[df_nr["stimulus"] == cond]
        a, d = summarize_by_animal(sub, animals, STATE_ORDER)
        a["cond"] = cond
        d["cond"] = cond
        avg_rows.append(a)
        dot_rows.append(d)
    avg_all = pd.concat(avg_rows, ignore_index=True)
    dots_all = pd.concat(dot_rows, ignore_index=True)

    # Stats: read the GLMM output for bracket p-values only
    # (source of truth = code/analysis/1_arousal_glmm.R)
    if not STATS_PATH.exists():
        raise FileNotFoundError(
            f"{STATS_PATH} not found — run code/analysis/1_arousal_glmm.R first."
        )
    table = pd.read_csv(STATS_PATH)

    # Lookup for plotting: (state1, state2, cond) -> row dict
    state_bh_by_key = {}
    for cond in CONDS:
        m = (table["panel"] == "A") & (table["within"] == cond.capitalize())
        if m.any():
            state_bh_by_key[("N", "R", cond)] = table.loc[m].iloc[0].to_dict()

    # Sanity-check print of the p-values driving the bracket stars
    print("Bracket p-values (BH-FDR) used for figure:")
    for cond in CONDS:
        d = state_bh_by_key.get(("N", "R", cond), {})
        p_bh = d.get("pval_bh", np.nan)
        stars = pval_to_stars(p_bh) or "—"
        p_str = "—" if pd.isna(p_bh) else ("<0.001" if p_bh < 0.001 else f"{p_bh:.3f}")
        print(f"  {cond:<6s} N vs R: p_bh = {p_str:<8s} {stars}")

    # Figure
    fig = make_figure(
        avg_all,
        dots_all,
        state_bh_by_key,
        title="Arousal rates: NREM vs. REM (GLMM, BH-FDR)",
    )
    if save:
        fig.savefig(
            FIG_DIR / "fig1_arousal_rates_glmm.png", dpi=300, bbox_inches="tight"
        )
        fig.savefig(FIG_DIR / "fig1_arousal_rates_glmm.pdf", bbox_inches="tight")
        print(
            f"✓ Figure saved: {FIG_DIR / 'fig1_arousal_rates_glmm.png'} (+ .pdf)"
        )
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


if __name__ == "__main__":
    main()