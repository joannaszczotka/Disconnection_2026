"""
Cross-modal identity overlap and within-unit transitions in cortex.

Restricted to positive (incr FR) responders only (consistent with main fig 3 and the
manuscript's primary results; inhibited responders make up <20% across
regions and are not separately analyzed here).

Composed two-panel figure:

    Panel A: Modality composition per cortical region. 7-way Venn
             intersection percentages with Wilson 95% CI whiskers on
             raw proportions. Three columns (Wake / NREM sleep / REM sleep).
             n labels show the union responder count per region x state.

    Panel B: Within-unit identity transitions. For each Wake k-cohort
             (k=3 trimodal, k=2 bimodal, k=1 unimodal), the distribution
             of target-state k values during NREM and REM. 3 rows x 2 cols.

Inputs:
    data/processed/df_responders.parquet  (built by build_responder_dataframe.py)

Outputs:
    figures/figS18_crossmodal.{png,pdf}
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import Bbox
from statsmodels.stats.proportion import proportion_confint


# --- Paths --------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code"))
import config as _cfg                   # variant-aware paths
from config import PROCESSED, FIG_DIR
RESP_PATH = PROCESSED / "df_responders.parquet"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# --- Constants ----------------------------------------------------------
STIMS = ["flash", "click", "puff"]
STATES = ["W", "N", "R"]
STATE_LABELS = {"W": "Wake", "N": "NREM sleep", "R": "REM sleep"}

REGION_ORDER = ["VISp", "VISpm", "VISam", "VISa", "RSP",
                "SSp", "MOp", "ACA", "MOs"]

REGION_COLORS = {
    "VISp": "#2B6CB0", "VISpm": "#2C7FB8", "VISam": "#2A9D8F",
    "VISa": "#3A86FF", "RSP": "#7B61FF", "SSp": "#2F9E44",
    "MOp": "#E67700", "ACA": "#D9480F", "MOs": "#C2255C",
}

# Panel A -- 7-way intersection palette
COL_F, COL_C, COL_P = "#2F80ED", "#EB5757", "#F2C94C"
COL_FC, COL_FP, COL_CP = "#9B51E0", "#2AB7A9", "#F2994A"
COL_ALL3 = "#000000"
PARTS = ["F_only", "C_only", "P_only", "F_C", "F_P", "C_P", "all3"]
PART_COLORS = {
    "F_only": COL_F, "C_only": COL_C, "P_only": COL_P,
    "F_C": COL_FC, "F_P": COL_FP, "C_P": COL_CP,
    "all3": COL_ALL3,
}

# Panel B -- k-cohort palette
K_COLORS = {3: "#1A1A1A", 2: "#9B51E0", 1: "#F2C94C", 0: "#C0C0C0"}

CI_LEVEL = 95   # Wilson interval


# --- Loading ------------------------------------------------------------
def load_cortex_responders():
    df = pd.read_parquet(RESP_PATH)
    # Cohort is a READ-TIME filter (config.select_cohort / DISCO_COHORT); without it the
    # figure's n is whatever df_responders last held. Cross-modal identity is
    # stimulus-evoked, so run with DISCO_COHORT=standard (28 animals).
    n0 = len(df)
    df = _cfg.select_cohort(df)
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    print(f"[cohort] df_responders {n0:,} -> {len(df):,} rows "
          f"({'%d probes, %d subjects' % _cfg.cohort_counts(df)})")
    df["is_excitatory"] = df["is_excitatory"].fillna(False).astype(bool)
    df = df[
        df["is_excitatory"]
        & df["state"].isin(STATES)
        & df["stimulus"].isin(STIMS)
        & df["region_group"].isin(REGION_ORDER)
    ].copy()
    df["unit"] = (df["subject_expt_probe"].astype(str)
                  + "|" + df["cluster_ids"].astype(str))
    df = df.rename(columns={"region_group": "cortex"})
    return df


# --- 7-way Venn helpers -------------------------------------------------
def _venn7_counts(sets):
    F, C, P = sets["flash"], sets["click"], sets["puff"]
    all3 = F & C & P
    F_C = (F & C) - all3
    F_P = (F & P) - all3
    C_P = (C & P) - all3
    F_only = F - C - P
    C_only = C - F - P
    P_only = P - F - C
    return dict(
        F_only=len(F_only), C_only=len(C_only), P_only=len(P_only),
        F_C=len(F_C), F_P=len(F_P), C_P=len(C_P),
        all3=len(all3), union=len(F | C | P),
    )


# --- Proportions + Wilson CI (replaces bootstrap subsampling) -----------
def compute_proportions_with_ci(resp, ci_level=CI_LEVEL):
    """For each (cortex, state), compute 7-way Venn intersection
    proportions and Wilson confidence intervals on each proportion.

    Returns:
        df_props: long-ish DataFrame with columns matching the previous
                  bootstrap output (cortex, state, n_orig, n_subsample,
                  and <part>_mean / <part>_lo / <part>_hi for each part).
                  n_subsample equals n_orig (no subsampling); both kept
                  so the downstream plotting code does not need changes.
        union_sizes: dict {(cortex, state): n_union}
    """
    alpha = (100 - ci_level) / 100.0
    rows = []
    union_sizes = {}

    for cx in REGION_ORDER:
        for st in STATES:
            sub = resp[(resp["cortex"] == cx) & (resp["state"] == st)]
            sets = {s: set(sub.loc[sub["stimulus"] == s, "unit"].unique())
                    for s in STIMS}
            v = _venn7_counts(sets)
            n = v["union"]
            union_sizes[(cx, st)] = n

            row = {"cortex": cx, "state": st,
                   "n_subsample": n, "n_orig": n}

            if n == 0:
                for p in PARTS:
                    row[f"{p}_mean"] = np.nan
                    row[f"{p}_lo"]   = np.nan
                    row[f"{p}_hi"]   = np.nan
                rows.append(row)
                continue

            for p in PARTS:
                k = v[p]
                # Wilson CI is well-defined including k=0 and k=n cases
                lo, hi = proportion_confint(k, n,
                                            alpha=alpha, method="wilson")
                row[f"{p}_mean"] = 100.0 * k / n
                row[f"{p}_lo"]   = 100.0 * lo
                row[f"{p}_hi"]   = 100.0 * hi
            rows.append(row)

    return pd.DataFrame(rows), union_sizes


# --- Per-unit modality count per state (unchanged) ----------------------
def make_k_table(resp):
    stimset = (resp[["unit", "state", "stimulus"]]
               .drop_duplicates()
               .groupby(["unit", "state"])["stimulus"]
               .apply(lambda x: len(set(x)))
               .reset_index(name="k"))
    k_piv = (stimset.pivot_table(
                index="unit", columns="state",
                values="k", aggfunc="max")
             .reindex(columns=STATES).fillna(0).astype(int))
    k_piv.columns = [f"k_{c}" for c in k_piv.columns]
    k_df = k_piv.reset_index()

    unit2cx = (resp[["unit", "cortex"]].drop_duplicates()
               .set_index("unit")["cortex"])
    k_df["cortex"] = k_df["unit"].map(unit2cx)
    return k_df[k_df["cortex"].isin(REGION_ORDER)].copy()


def transition_table(k_df, source_state, source_k, target_state):
    rows = []
    for cx in REGION_ORDER:
        sub = k_df[(k_df["cortex"] == cx)
                   & (k_df[f"k_{source_state}"] == source_k)]
        nsrc = len(sub)
        if nsrc == 0:
            rows.append({"cortex": cx, "n_source": 0,
                         **{f"frac_k{k}": 0.0 for k in (3, 2, 1, 0)}})
            continue
        counts = sub[f"k_{target_state}"].value_counts().to_dict()
        rows.append({
            "cortex": cx, "n_source": nsrc,
            **{f"frac_k{k}": counts.get(k, 0) / nsrc for k in (3, 2, 1, 0)},
        })
    return pd.DataFrame(rows).set_index("cortex").loc[REGION_ORDER]


# --- Drawing -- Panel A -------------------------------------------------
def draw_panel_a(axes, df_props, union_sizes):
    ROW_PAD = 1.45
    BAR_H = 1.05
    y = np.arange(len(REGION_ORDER)) * ROW_PAD

    for ax, st in zip(axes, STATES):
        sub = (df_props[df_props["state"] == st]
               .set_index("cortex").reindex(REGION_ORDER))
        left_mean = np.zeros(len(REGION_ORDER), float)

        for col in PARTS:
            means = sub[f"{col}_mean"].fillna(0).to_numpy(float)
            lo = sub[f"{col}_lo"].to_numpy(float)
            hi = sub[f"{col}_hi"].to_numpy(float)

            ax.barh(y, means, left=left_mean, height=BAR_H,
                    color=PART_COLORS[col], edgecolor="white",
                    linewidth=0.9, alpha=0.98)

            ci_lo = left_mean + np.where(np.isfinite(lo), lo, means)
            ci_hi = left_mean + np.where(np.isfinite(hi), hi, means)
            for i in range(len(REGION_ORDER)):
                if means[i] > 0.5:
                    ax.plot([ci_lo[i], ci_hi[i]], [y[i], y[i]],
                            color="black", lw=1.0, alpha=0.45,
                            solid_capstyle="round")
            left_mean += means

        ax.set_xlim(0, 110)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(True, axis="x", alpha=0.12)
        ax.set_axisbelow(True)
        ax.set_title(STATE_LABELS[st], fontweight="bold", pad=10,
                     fontsize=14)
        ax.set_yticks(y)
        ax.set_yticklabels(REGION_ORDER, fontweight="bold", fontsize=12)
        for tick, cx in zip(ax.get_yticklabels(), REGION_ORDER):
            tick.set_color(REGION_COLORS.get(cx, "#111"))

        for i, cx in enumerate(REGION_ORDER):
            n_union = int(union_sizes.get((cx, st), 0))
            ax.text(101.5, y[i], f"n={n_union}", va="center", ha="left",
                    fontsize=9.5, fontweight="bold", clip_on=False)

        ax.tick_params(length=0)
        ax.set_xlabel("% of UNION responders", labelpad=6, fontsize=11)
        for sp in ax.spines.values():
            sp.set_visible(False)


# --- Drawing -- Panel B (unchanged) -------------------------------------
def draw_panel_b(axes_grid, k_df):
    source_ks = [3, 2, 1]
    target_states = ["N", "R"]

    for row_i, src_k in enumerate(source_ks):
        for col_j, tgt in enumerate(target_states):
            ax = axes_grid[row_i, col_j]
            tdf = transition_table(k_df, "W", src_k, tgt)
            yy = np.arange(len(REGION_ORDER))
            left = np.zeros(len(REGION_ORDER), float)

            for kk in (3, 2, 1, 0):
                vals = tdf[f"frac_k{kk}"].to_numpy(float)
                ax.barh(yy, vals, left=left, height=0.68,
                        color=K_COLORS[kk], edgecolor="white",
                        linewidth=0.6)
                left += vals

            ax.set_xlim(0, 1.0)
            ax.set_xticks([0, 0.5, 1.0])
            ax.grid(True, axis="x", alpha=0.15)
            ax.set_axisbelow(True)
            ax.set_title(f"W k={src_k} \u2192 {tgt}",
                         fontweight="bold", pad=6, fontsize=13)
            ax.set_yticks(yy)
            ax.set_yticklabels(REGION_ORDER, fontweight="bold", fontsize=11)
            for tick, cx in zip(ax.get_yticklabels(), REGION_ORDER):
                tick.set_color(REGION_COLORS.get(cx, "#111"))
            ax.invert_yaxis()

            for i, cx in enumerate(REGION_ORDER):
                nsrc = int(tdf.loc[cx, "n_source"])
                ax.text(1.02, i, f"n={nsrc}", va="center", ha="left",
                        fontsize=9.5, alpha=0.85, clip_on=False)

            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.tick_params(length=0)

        axes_grid[row_i, 0].annotate(
            f"W k={source_ks[row_i]} cohort",
            xy=(-0.32, 0.5), xycoords="axes fraction",
            fontsize=12, fontweight="bold",
            ha="center", va="center", rotation=90,
        )


# --- Main ---------------------------------------------------------------
def main():
    print(f"Loading {RESP_PATH.name}...")
    resp = load_cortex_responders()
    print(f"  {len(resp):,} cortical responder records, "
          f"{resp['unit'].nunique():,} unique units")

    print("Computing k_df (per-unit modality count per state)...")
    k_df = make_k_table(resp)

    print("Computing proportions with Wilson 95% CIs...")
    df_props, union_sizes = compute_proportions_with_ci(resp)

    # -- Compose figure --
    print("Rendering figure...")
    plt.rcParams.update({
        "font.size": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig = plt.figure(figsize=(18, 22), dpi=150)
    outer_gs = GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.0, 2.4],
        hspace=0.30, top=0.90, bottom=0.04,
        left=0.08, right=0.96,
    )

    # Panel A
    panel_a_gs = outer_gs[0].subgridspec(1, 3, wspace=0.32)
    axes_a = [fig.add_subplot(panel_a_gs[0, j]) for j in range(3)]
    draw_panel_a(axes_a, df_props, union_sizes)

    _ya = axes_a[0].get_position().y1
    fig.text(0.05, _ya + 0.012, "A", fontsize=24, fontweight="bold")

    # Panel A legend — three labelled blocks (unimodal / bimodal / trimodal) rather than
    # one undifferentiated row, so the grouping the figure is about is visible in the key
    # itself. Anchored at the top of the figure so it sits ABOVE the Wake / NREM / REM
    # column titles rather than crowding them; bbox_inches="tight" trims the slack.
    leg_blocks = [
        ("Unimodal", 0.26, [
            Patch(facecolor=COL_F, label="F only"),
            Patch(facecolor=COL_C, label="C only"),
            Patch(facecolor=COL_P, label="P only")]),
        ("Bimodal", 0.52, [
            Patch(facecolor=COL_FC, label="F\u2229C only"),
            Patch(facecolor=COL_FP, label="F\u2229P only"),
            Patch(facecolor=COL_CP, label="C\u2229P only")]),
        ("Trimodal", 0.79, [
            Patch(facecolor=COL_ALL3, label="all 3 (F\u2229C\u2229P)")]),
    ]
    _legs = []
    for _title, _x, _handles in leg_blocks:
        _lg = fig.legend(
            handles=_handles, loc="upper center", bbox_to_anchor=(_x, 0.995),
            ncol=1, frameon=False, fontsize=13.5, title=_title,
            handlelength=2.0, handleheight=1.2, labelspacing=0.55,
        )
        _lg.get_title().set_fontsize(15.5)
        _lg.get_title().set_fontweight("bold")
        _legs.append(_lg)

    # One box around all three blocks, sized from what was actually drawn.
    fig.canvas.draw()
    _bb = Bbox.union([l.get_window_extent() for l in _legs]).transformed(
        fig.transFigure.inverted())
    fig.add_artist(Rectangle(
        (_bb.x0 - 0.015, _bb.y0 - 0.010), _bb.width + 0.030, _bb.height + 0.020,
        transform=fig.transFigure, fill=False, edgecolor="#999999", lw=1.0, zorder=5))

    # Panel B
    panel_b_gs = outer_gs[1].subgridspec(3, 2, wspace=0.32, hspace=0.40)
    axes_b = np.empty((3, 2), dtype=object)
    for i in range(3):
        for j in range(2):
            axes_b[i, j] = fig.add_subplot(panel_b_gs[i, j])
    draw_panel_b(axes_b, k_df)

    # Anchored to the real axes top: panel A's height now changes with the legend band,
    # and a hardcoded y here would drift off the panel.
    _yb = axes_b[0, 0].get_position().y1
    fig.text(0.05, _yb + 0.030, "B", fontsize=24, fontweight="bold")

    # Panel B legend
    leg_b = [
        Patch(facecolor=K_COLORS[3], label="Trimodal (k=3)"),
        Patch(facecolor=K_COLORS[2], label="Bimodal (k=2)"),
        Patch(facecolor=K_COLORS[1], label="Unimodal (k=1)"),
        Patch(facecolor=K_COLORS[0], label="Nonresponder (k=0)"),
    ]
    fig.legend(
        handles=leg_b, loc="upper center",
        bbox_to_anchor=(0.5, _yb + 0.026), ncol=4, frameon=False,
        fontsize=11, columnspacing=2.0, handlelength=1.5,
    )

    out_png = FIG_DIR / "figS18_crossmodal.png"
    out_pdf = FIG_DIR / "figS18_crossmodal.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_png.name}")
    print("Done.")


if __name__ == "__main__":
    main()