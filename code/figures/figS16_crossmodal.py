"""
Cross-modal identity overlap and within-unit transitions in cortex.

Restricted to positive (incr FR) responders only (consistent with main fig 3 and the
manuscript's primary results; inhibited responders make up <20% across
regions and are not separately analyzed here).

Composed two-panel figure:

    Panel A: Modality composition per cortical region, subsampled to the REM
             union count to control for sample-size differences. 7-way Venn
             intersection percentages with bootstrap 95% CI whiskers. Three
             columns (Wake / NREM sleep / REM sleep). n labels show
             subsampled / original union counts.

    Panel B: Within-unit identity transitions. For each Wake k-cohort
             (k=3 trimodal, k=2 bimodal, k=1 unimodal), the distribution
             of target-state k values during NREM and REM. 3 rows × 2 cols.

Inputs:
    data/processed/df_responders.parquet  (built by build_responder_dataframe.py)

Outputs:
    figures/figS15_crossmodal.{png,pdf}
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch


# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
RESP_PATH = REPO_ROOT / "data" / "processed" / "df_responders.parquet"
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ─── Constants ──────────────────────────────────────────────────────────────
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

# Panel A — 7-way intersection palette
COL_F, COL_C, COL_P = "#2F80ED", "#EB5757", "#F2C94C"
COL_FC, COL_FP, COL_CP = "#9B51E0", "#2AB7A9", "#F2994A"
COL_ALL3 = "#000000"
PARTS = ["F_only", "C_only", "P_only", "F_C", "F_P", "C_P", "all3"]
PART_COLORS = {
    "F_only": COL_F, "C_only": COL_C, "P_only": COL_P,
    "F_C": COL_FC, "F_P": COL_FP, "C_P": COL_CP,
    "all3": COL_ALL3,
}

# Panel B — k-cohort palette (matches manuscript figure)
K_COLORS = {3: "#1A1A1A", 2: "#9B51E0", 1: "#F2C94C", 0: "#C0C0C0"}

# Bootstrap config
N_BOOT = 500
SEED = 42
CI_LEVEL = 95


# ─── Loading ────────────────────────────────────────────────────────────────
def load_cortex_responders():
    """Read df_responders.parquet, filter to cortex + W/N/R + 3 stims +
    excitatory/inhibitory responders. Returns DataFrame with `unit` column."""
    df = pd.read_parquet(RESP_PATH)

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


# ─── 7-way Venn helpers ─────────────────────────────────────────────────────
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


def venn7_pcts(units, resp_sub):
    sub = resp_sub[resp_sub["unit"].isin(units)]
    sets = {s: set(sub.loc[sub["stimulus"] == s, "unit"].unique())
            for s in STIMS}
    v = _venn7_counts(sets)
    n = v["union"]
    if n == 0:
        return {p: 0.0 for p in PARTS}
    return {p: 100.0 * v[p] / n for p in PARTS}


# ─── Per-unit modality count per state ──────────────────────────────────────
def make_k_table(resp):
    """unit × state → k (number of stimuli responded to). Returns DataFrame
    with columns: unit, k_W, k_N, k_R, cortex."""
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


# ─── Bootstrap subsampling ──────────────────────────────────────────────────
def bootstrap_subsample(resp, match_to="R", n_boot=N_BOOT, seed=SEED,
                         ci_level=CI_LEVEL):
    """For each cortex, subsample union units in W/N/R down to the union count
    of `match_to`. Recompute intersection percentages. Returns df_sub with
    mean and CI bounds per (cortex, state, intersection)."""
    indexed = {(cx, st): resp[(resp["cortex"] == cx) & (resp["state"] == st)]
               for cx in REGION_ORDER for st in STATES}
    union_units = {k: sorted(v["unit"].unique()) for k, v in indexed.items()}
    union_sizes = {k: len(v) for k, v in union_units.items()}

    rng = np.random.default_rng(seed)
    boot_results = {(cx, st): [] for cx in REGION_ORDER for st in STATES}
    n_targets = {}

    for cx in REGION_ORDER:
        n_target = union_sizes[(cx, match_to)]
        n_targets[cx] = n_target
        if n_target == 0:
            continue
        for _ in range(n_boot):
            for st in STATES:
                uu = union_units[(cx, st)]
                if not uu:
                    boot_results[(cx, st)].append(
                        {p: np.nan for p in PARTS})
                    continue
                if len(uu) <= n_target:
                    sampled = set(uu)
                else:
                    idx = rng.choice(len(uu), size=n_target, replace=False)
                    sampled = set(np.array(uu)[idx])
                pcts = venn7_pcts(sampled, indexed[(cx, st)])
                boot_results[(cx, st)].append(pcts)

    alpha = (100 - ci_level) / 2.0
    rows = []
    for cx in REGION_ORDER:
        for st in STATES:
            boots = boot_results[(cx, st)]
            row = {
                "cortex": cx, "state": st,
                "n_subsample": n_targets.get(cx, 0),
                "n_orig": union_sizes[(cx, st)],
            }
            if not boots or n_targets.get(cx, 0) == 0:
                for p in PARTS:
                    row[f"{p}_mean"] = np.nan
                    row[f"{p}_lo"] = np.nan
                    row[f"{p}_hi"] = np.nan
                rows.append(row)
                continue
            for p in PARTS:
                vals = np.array([b[p] for b in boots])
                vals = vals[np.isfinite(vals)]
                if len(vals) == 0:
                    row[f"{p}_mean"] = np.nan
                    row[f"{p}_lo"] = np.nan
                    row[f"{p}_hi"] = np.nan
                else:
                    row[f"{p}_mean"] = float(np.mean(vals))
                    row[f"{p}_lo"] = float(np.percentile(vals, alpha))
                    row[f"{p}_hi"] = float(np.percentile(vals, 100 - alpha))
            rows.append(row)
    return pd.DataFrame(rows), union_sizes


# ─── Identity transition table ──────────────────────────────────────────────
def transition_table(k_df, source_state, source_k, target_state):
    """For (source_state, source_k) cohort in each cortex region, the
    distribution of k values in target_state."""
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


# ─── Drawing — Panel A ──────────────────────────────────────────────────────
def draw_panel_a(axes, df_sub, union_sizes_orig):
    ROW_PAD = 1.45
    BAR_H = 1.05
    y = np.arange(len(REGION_ORDER)) * ROW_PAD

    for ax, st in zip(axes, STATES):
        sub = (df_sub[df_sub["state"] == st]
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
        ax.set_title(STATE_LABELS[st], fontweight="bold", pad=10, fontsize=14)
        ax.set_yticks(y)
        ax.set_yticklabels(REGION_ORDER, fontweight="bold", fontsize=12)
        for tick, cx in zip(ax.get_yticklabels(), REGION_ORDER):
            tick.set_color(REGION_COLORS.get(cx, "#111"))

        for i, cx in enumerate(REGION_ORDER):
            n_sub = int(sub.loc[cx, "n_subsample"]) \
                if pd.notna(sub.loc[cx, "n_subsample"]) else 0
            n_orig = int(union_sizes_orig.get((cx, st), 0))
            lbl = (f"n={n_sub}" if n_sub == n_orig
                   else f"n={n_sub}/{n_orig}")
            ax.text(101.5, y[i], lbl, va="center", ha="left",
                    fontsize=9.5, fontweight="bold", clip_on=False)

        ax.tick_params(length=0)
        ax.set_xlabel("% of UNION responders", labelpad=6, fontsize=11)
        for sp in ax.spines.values():
            sp.set_visible(False)


# ─── Drawing — Panel B ──────────────────────────────────────────────────────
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
            ax.set_title(f"W k={src_k} → {tgt}",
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

        # Row label on the left
        axes_grid[row_i, 0].annotate(
            f"W k={source_ks[row_i]} cohort",
            xy=(-0.32, 0.5), xycoords="axes fraction",
            fontsize=12, fontweight="bold",
            ha="center", va="center", rotation=90,
        )


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    print(f"Loading {RESP_PATH.name}...")
    resp = load_cortex_responders()
    print(f"  {len(resp):,} cortical responder records, "
          f"{resp['unit'].nunique():,} unique units")

    print("Computing k_df (per-unit modality count per state)...")
    k_df = make_k_table(resp)

    print(f"Bootstrap subsampling (n={N_BOOT}, match to REM)...")
    df_sub, union_sizes = bootstrap_subsample(resp, match_to="R")

    # ─ Compose figure ─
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
        hspace=0.30, top=0.94, bottom=0.04,
        left=0.08, right=0.96,
    )

    # Panel A
    panel_a_gs = outer_gs[0].subgridspec(1, 3, wspace=0.32)
    axes_a = [fig.add_subplot(panel_a_gs[0, j]) for j in range(3)]
    draw_panel_a(axes_a, df_sub, union_sizes)

    fig.text(0.05, 0.965, "A", fontsize=24, fontweight="bold")

    # Panel A legend
    leg_a = [
        Patch(facecolor=COL_F, label="F only"),
        Patch(facecolor=COL_C, label="C only"),
        Patch(facecolor=COL_P, label="P only"),
        Patch(facecolor=COL_FC, label="F∩C only"),
        Patch(facecolor=COL_FP, label="F∩P only"),
        Patch(facecolor=COL_CP, label="C∩P only"),
        Patch(facecolor=COL_ALL3, label="all 3 (F∩C∩P)"),
    ]
    fig.legend(
        handles=leg_a, loc="upper center",
        bbox_to_anchor=(0.5, 0.945), ncol=7, frameon=False,
        fontsize=10.5, columnspacing=1.4, handlelength=1.5,
    )

    # Panel B (3 rows × 2 cols)
    panel_b_gs = outer_gs[1].subgridspec(3, 2, wspace=0.32, hspace=0.40)
    axes_b = np.empty((3, 2), dtype=object)
    for i in range(3):
        for j in range(2):
            axes_b[i, j] = fig.add_subplot(panel_b_gs[i, j])
    draw_panel_b(axes_b, k_df)

    fig.text(0.05, 0.685, "B", fontsize=24, fontweight="bold")

    # Panel B legend
    leg_b = [
        Patch(facecolor=K_COLORS[3], label="Trimodal (k=3)"),
        Patch(facecolor=K_COLORS[2], label="Bimodal (k=2)"),
        Patch(facecolor=K_COLORS[1], label="Unimodal (k=1)"),
        Patch(facecolor=K_COLORS[0], label="Nonresponder (k=0)"),
    ]
    fig.legend(
        handles=leg_b, loc="upper center",
        bbox_to_anchor=(0.5, 0.675), ncol=4, frameon=False,
        fontsize=11, columnspacing=2.0, handlelength=1.5,
    )

    out_png = FIG_DIR / "figS16_crossmodal.png"
    out_pdf = FIG_DIR / "figS16_crossmodal.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_png.name}")
    print("Done.")


if __name__ == "__main__":
    main()