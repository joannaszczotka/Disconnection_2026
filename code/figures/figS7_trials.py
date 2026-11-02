"""
Fig S7: Trial count does not explain REM responder suppression.

Two-panel control figure:

    A) Responder fraction as a function of post-stimulus trial count, binned
       on a log axis, separately for each state (W/N/R). Pooled across stimuli
       and units. Bins with <30 records are dropped for stability. Error bars
       are binomial SEM from the responder fraction.
    B) Paired within-probe comparison of responder fraction across W/N/R,
       restricted to (probe × stimulus) combinations where ALL three states
       have ≥20 trials. Each light grey line connects the same
       probe × stimulus across states; coloured horizontal bars show
       state means with SEM whiskers. Significance is from a neuron-level
       binomial GLMM in the same framework as main Fig 2
       (3_trialcountB_glmm.R -> pvalues_figS6_matched.csv): REM vs Wake and
       REM vs NREM, Benjamini-Hochberg corrected.

A "responder" here is is_excitatory OR is_inhibitory, matching the
responder-fraction definition used in main figure 2.

Inputs:
    data/processed/df_responders.parquet     (built by build_responder_dataframe.py)
    data/r_stats/pvalues_figS6_matched.csv    (built by 3_trialcountB_glmm.R)

Outputs:
    figures/figS7_trial_count.{png,pdf}
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl


# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
RESP_PATH = _cfg.PROCESSED / "df_responders.parquet"
R_STATS_DIR = _cfg.R_STATS
FIG_DIR = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ─── Constants ──────────────────────────────────────────────────────────────
STATES = ["W", "N", "R"]
STIMS = ["click", "flash", "puff"]
STATE_COLORS = {"W": "#1a1a1a", "N": "#3B6EA5", "R": "#C7382D"}
STATE_LABELS = {"W": "Wake", "N": "NREM", "R": "REM"}

# Panel A: trial-count bins
BINS = [0, 5, 10, 15, 20, 30, 50, 100, 500]
BIN_LABELS = ["1–5", "6–10", "11–15", "16–20",
              "21–30", "31–50", "51–100", "100+"]
BIN_CENTERS = np.array([3, 7.5, 12.5, 17.5, 25, 40, 75, 200])
MIN_N_PER_BIN = 30

# Panel B: minimum trials in every state for a (probe, stim) to be included
TRIAL_FLOOR = 20


# ─── Loading ────────────────────────────────────────────────────────────────
def load_responders():
    df = pd.read_parquet(RESP_PATH)
    # Cohort is a READ-TIME filter (config.select_cohort / DISCO_COHORT); without it
    # the figure's n is whatever the staged input last held.
    _n0 = len(df)
    df = _cfg.select_cohort(df)
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    print(f"[cohort] df_responders {_n0:,} -> {len(df):,} rows")
    df = df[df["state"].isin(STATES)].copy()
    df["stimulus"] = df["stimulus"].astype(str).str.lower()
    df = df[df["stimulus"].isin(STIMS)]
    for c in ("is_excitatory", "is_inhibitory"):
        df[c] = df[c].fillna(False).astype(bool)
    df["is_resp"] = df["is_excitatory"] | df["is_inhibitory"]
    return df


def load_matched_glmm():
    """Read 3_trialcountB_glmm.R output → {contrast: row dict}."""
    path = R_STATS_DIR / "pvalues_figS6_matched.csv"
    if not path.exists():
        print(f"  ⚠ {path.name} not found — run 3_trialcountB_glmm.R; stars omitted")
        return {}
    return {r["contrast"]: r.to_dict() for _, r in pd.read_csv(path).iterrows()}


# ─── Panel A ────────────────────────────────────────────────────────────────
def draw_panel_a(ax, df):
    df = df.copy()
    df["trial_bin"] = pd.cut(
        df["n_trials"], bins=BINS, labels=BIN_LABELS, right=True,
    )

    print("\nPanel A — n per (state, trial bin):")
    for state in STATES:
        sub = df[df["state"] == state]
        means, sems, xs = [], [], []
        for bi, label in enumerate(BIN_LABELS):
            grp = sub[sub["trial_bin"] == label]
            if len(grp) < MIN_N_PER_BIN:
                continue
            frac = grp["is_resp"].mean()
            sem = float(np.sqrt(frac * (1 - frac) / len(grp)))
            means.append(frac)
            sems.append(sem)
            xs.append(BIN_CENTERS[bi])

        ax.errorbar(
            xs, means, yerr=sems,
            color=STATE_COLORS[state], marker="o", markersize=3.5,
            capsize=2, linewidth=1.2, label=STATE_LABELS[state],
            markeredgecolor="white", markeredgewidth=0.4, zorder=5,
        )

        counts = sub.groupby("trial_bin", observed=True).size().to_dict()
        print(f"  {state}: {counts}")

    ax.set_xscale("log")
    ax.set_xlim(2, 300)
    ax.set_xticks([5, 10, 20, 50, 100, 200])
    ax.set_xticklabels(["5", "10", "20", "50", "100", "200"])
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("Number of trials")
    ax.set_ylabel("Responder fraction")
    ax.set_title("Responder fraction vs trial count", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, lw=0.3, color="#E8E8E8")
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.5, loc="upper left",
              frameon=False, handlelength=1.5)


# ─── Panel B ────────────────────────────────────────────────────────────────
def draw_panel_b(ax, df):
    probe_summary = (
        df.groupby(["subject_expt_probe", "stimulus", "state"])
          .agg(
              n_units=("cluster_ids", "nunique"),
              n_resp=("is_resp", "sum"),
              mean_trials=("n_trials", "mean"),
          )
          .reset_index()
    )
    probe_summary["frac_resp"] = (
        probe_summary["n_resp"] / probe_summary["n_units"]
    )

    piv = probe_summary.pivot_table(
        index=["subject_expt_probe", "stimulus"],
        columns="state",
        values=["frac_resp", "mean_trials"],
        aggfunc="first",
    ).dropna()
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()

    matched = piv[
        (piv["mean_trials_W"] >= TRIAL_FLOOR)
        & (piv["mean_trials_N"] >= TRIAL_FLOOR)
        & (piv["mean_trials_R"] >= TRIAL_FLOOR)
    ].copy()
    n_matched = len(matched)
    print(f"\nPanel B — probe×stim combos with all states ≥{TRIAL_FLOOR} "
          f"trials: {n_matched}")

    positions = {"W": 0, "N": 1, "R": 2}
    rng = np.random.default_rng(42)

    # Paired connecting lines
    for _, row in matched.iterrows():
        ys = [row["frac_resp_W"], row["frac_resp_N"], row["frac_resp_R"]]
        ax.plot([0, 1, 2], ys, color="gray",
                alpha=0.12, linewidth=0.4, zorder=1)

    # Per-state scatter + mean ± SEM bar
    for state in STATES:
        col = f"frac_resp_{state}"
        vals = matched[col].values
        pos = positions[state]
        jitter = rng.uniform(-0.12, 0.12, len(vals))
        ax.scatter(
            pos + jitter, vals,
            color=STATE_COLORS[state], alpha=0.35, s=12,
            edgecolor="white", linewidth=0.3, zorder=3,
        )
        m = float(vals.mean())
        se = float(vals.std(ddof=1) / np.sqrt(len(vals)))
        ax.plot([pos - 0.2, pos + 0.2], [m, m],
                color=STATE_COLORS[state], linewidth=2, zorder=4)
        ax.plot([pos, pos], [m - se, m + se],
                color=STATE_COLORS[state], linewidth=1.5, zorder=4)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Wake", "NREM", "REM"])
    ax.set_ylabel("Responder fraction")
    ax.set_title(f"Matched power (n = {n_matched})", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, lw=0.3, color="#E8E8E8")
    ax.set_axisbelow(True)

    # ── Significance from the neuron-level GLMM (replaces Wilcoxon) ──
    glmm = load_matched_glmm()
    pairs = [("W", "R", 0, 2, "REM vs Wake"),
             ("N", "R", 1, 2, "REM vs NREM")]
    y_max = matched[["frac_resp_W", "frac_resp_N",
                     "frac_resp_R"]].max().max()
    bracket_y = y_max + 0.03

    print("\nPanel B — neuron-level GLMM (matched subset):")
    for i, (a, b, xa, xb, key) in enumerate(pairs):
        g = glmm.get(key, {})
        stars = g.get("stars", "n.s.")
        if pd.isna(stars) or str(stars).strip() == "":
            stars = "n.s."
        by = bracket_y + i * 0.055
        ax.plot([xa, xa, xb, xb],
                [by - 0.01, by, by, by - 0.01],
                color="0.3", linewidth=0.6)
        ax.text((xa + xb) / 2, by + 0.005, str(stars),
                ha="center", va="bottom", fontsize=7, color="0.3")
        print(f"  {key}: β={g.get('beta', float('nan')):.3f}, "
              f"z={g.get('z', float('nan')):.2f}, "
              f"p_raw={g.get('p_raw', float('nan')):.2e}, "
              f"q_BH={g.get('q_fdr', float('nan')):.2e}  "
              f"[{g.get('re_used', '?')}]")


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    mpl.rcParams.update({
        "figure.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "Arial",
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    print(f"Loading {RESP_PATH.name}...")
    df = load_responders()
    print(f"  {len(df):,} rows, {df['cluster_ids'].nunique():,} clusters")

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.8))
    draw_panel_a(axes[0], df)
    draw_panel_b(axes[1], df)

    for i, label in enumerate("AB"):
        axes[i].text(
            -0.18, 1.08, label,
            transform=axes[i].transAxes,
            fontsize=11, fontweight="bold", va="top",
        )

    plt.tight_layout(w_pad=1.5)

    out_png = FIG_DIR / "figS7_trial_count.png"
    out_pdf = FIG_DIR / "figS7_trial_count.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out_png.name}")
    print("Done.")


if __name__ == "__main__":
    main()