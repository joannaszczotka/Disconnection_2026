"""
Fig S10b: Baseline (pre-stimulus) firing rates across vigilance states.

Three-panel main figure (excluding cortical FSIs):

    A) Per-family scatter of baseline FR (W/N/R) with mean ± SEM bars,
       families = Cortex / Thalamus / Hippocampus / Basal Ganglia / Brainstem.
    B) Family-level log2(FR / Wake FR) ratios for NREM and REM
       (median + IQR).
    C) Region-by-region table: median [Q25–Q75] baseline FR per state,
       chip-style cells coloured by median FR.

Plus a separate compact figure for the cortical fast-spiking interneurons
(FSIs) that are excluded from the main figure.

FSI classification is waveform-based and most reliable for cortical neurons,
so exclusion is restricted to cortex; subcortical putative FSIs are kept in.

Inputs:
    data/processed/psth_cache/{cortex,subcort}/group_*.parquet
    data/processed/fsi_clusters.json    (subject_expt_probe -> [FSI cluster IDs])

Outputs:
    figures/figS10b_spont_fr.{png,pdf}      main 3-panel figure
    figures/figS10b_fsi.{png,pdf}           cortical FSI baseline-FR table

Cohort: set by DISCO_COHORT, applied via config.select_cohort in load_baseline_data.
    Run with DISCO_COHORT=standard -- see the note there on the FAST_ISI baselines.
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm, colors
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch


# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code"))
import config as _cfg                                                   # variant-aware paths
from config import PSTH_CACHE, SHARED_PROCESSED, FIG_DIR, TRIAL_FILTER
FSI_PATH = SHARED_PROCESSED / "fsi_clusters.json"   # waveform-based classification: trial-invariant -> shared
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ─── Constants ──────────────────────────────────────────────────────────────
STATE_ORDER = ["W", "N", "R"]
STATE_LABELS = {"W": "Wake", "N": "NREM", "R": "REM"}
STATE_COLORS = {"W": "#1a1a1a", "N": "#3B6EA5", "R": "#C7382D"}

GROUP_ORDER = ["CORTEX", "THALAMUS", "HIPPOCAMPUS", "BASAL_GANGLIA", "BRAINSTEM"]
GROUP_LABELS = {
    "CORTEX": "Cortex", "THALAMUS": "Thalamus", "HIPPOCAMPUS": "Hippocampus",
    "BASAL_GANGLIA": "Basal Ganglia", "BRAINSTEM": "Brainstem",
}
GROUP_COLORS = {
    "CORTEX": "#7E57C2", "THALAMUS": "#26A69A", "HIPPOCAMPUS": "#FFA726",
    "BASAL_GANGLIA": "#EC407A", "BRAINSTEM": "#78909C",
}

# Region → family. Includes PrOS (hippocampus) and PVT (thalamus) additions.
CORTEX_REGIONS = ["VISp", "VISpm", "VISa", "VISam", "VISl", "SSp", "SSs",
                  "MOp", "MOs", "AUD", "ACA", "RSP"]
THAL_REGIONS = ["LP", "PO", "LD", "MD", "PF", "VM", "RT", "CL", "CM",
                "LG", "MG", "TH", "VPM", "VPL", "VAL", "PCN", "PVT"]
HIPPO_REGIONS = ["CA1", "CA2", "CA3", "DG", "SUB", "POST", "HPF", "PrOS"]
# GP deliberately omitted (2026-10-27). It clears the inclusion thresholds only barely
# -- 214 clusters but exactly MIN_INSERTIONS probes, from 2 animals (Julius, Madoc) --
# and its baseline medians come out at 0.17-0.25 Hz across W/N/R, far below what
# pallidal neurons fire. Sitting exactly on the 3-probe cutoff is also why it appears
# in some renders and not others. Excluded pending a check of the GPe/GPi boundaries;
# re-add it here once those are confirmed.
BG_REGIONS = ["CP", "LS", "PAL", "SF", "SNr", "SNc", "STR"]
BS_REGIONS = ["SC", "MRN", "PAG", "MB", "APN", "NOT", "NPC", "IC", "ZI",
              "RN", "PPT", "VTA", "CS", "CUN", "RPF", "P", "PRNc"]

REGION_TO_GROUP = {}
for r in CORTEX_REGIONS:
    REGION_TO_GROUP[r] = "CORTEX"
for r in THAL_REGIONS:
    REGION_TO_GROUP[r] = "THALAMUS"
for r in HIPPO_REGIONS:
    REGION_TO_GROUP[r] = "HIPPOCAMPUS"
for r in BG_REGIONS:
    REGION_TO_GROUP[r] = "BASAL_GANGLIA"
for r in BS_REGIONS:
    REGION_TO_GROUP[r] = "BRAINSTEM"

GROUP_REGION_ORDER = [
    ("CORTEX", CORTEX_REGIONS),
    ("THALAMUS", THAL_REGIONS),
    ("HIPPOCAMPUS", HIPPO_REGIONS),
    ("BASAL_GANGLIA", BG_REGIONS),
    ("BRAINSTEM", BS_REGIONS),
]

# Filtering thresholds
MIN_INSERTIONS = 3
MIN_CLUSTERS = 20
FSI_MIN_CLUSTERS = 5

# Layout tunables (matched to cell 2 of the notebook)
CHIP_H_FRAC = 0.62
CHIP_Y_FRAC = 0.31
ROW_STEP_MUL = 1.42
GROUP_GAP = 4.5
TINT_STRENGTH = 0.50
GRID_COLOR = "#E8E8E8"


# ─── Loading ────────────────────────────────────────────────────────────────
def load_baseline_data():
    """Read all psth_cache parquets, compute mean fr_hz over the
    pre-stimulus baseline window [-1.0, 0.0). Returns one row per
    (subject_expt_probe, cluster_ids, state, region)."""
    dfs = []
    for tier in ("cortex", "subcort"):
        tier_dir = PSTH_CACHE / tier
        if not tier_dir.exists():
            print(f"  warning: missing {tier_dir}")
            continue
        for f in sorted(tier_dir.glob("group_*.parquet")):
            # Region is encoded in the filename: group_VISp.parquet -> VISp
            region = f.stem.replace("group_", "")
            df = pd.read_parquet(f, columns=[
                "subject_expt_probe", "cluster_ids", "state",
                "bin_time", "fr_hz",
            ])
            df = df[(df["bin_time"] >= -1.0) & (df["bin_time"] < 0.0)]
            df = df[df["state"].isin(STATE_ORDER)]
            if df.empty:
                continue
            df["region"] = region
            agg = df.groupby(
                ["subject_expt_probe", "cluster_ids", "state", "region"],
                as_index=False,
            )["fr_hz"].mean()
            dfs.append(agg)

    if not dfs:
        raise RuntimeError(f"No psth_cache parquets found under {PSTH_CACHE}")

    big = pd.concat(dfs, ignore_index=True)

    # Cohort is a READ-TIME filter (config.select_cohort / DISCO_COHORT). It matters more
    # here than in the responder figures: those filter on {click, flash, puff}, which
    # already drops the FAST_ISI animals because their stimuli are relabelled. This
    # loader has no stimulus filter at all, so without the line below the psth_cache
    # superset puts all 31 animals in a figure the rest of the paper draws on 28.
    #
    # It is also not only a bookkeeping point. The baseline window is [-1.0, 0.0), and in
    # Batman / Waxey / Dua the clicks arrive as a 2.087 s isochronous train, so that
    # window sits about half an inter-stimulus interval after the previous click and
    # carries its evoked tail. Their "pre-stimulus" rate is not comparable to the
    # 13-17 s interleaved design's. Run this figure on DISCO_COHORT=standard.
    n0 = len(big)
    big = _cfg.select_cohort(big)
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    print(f"[cohort] baseline rows {n0:,} -> {len(big):,} "
          f"({'%d probes, %d subjects' % _cfg.cohort_counts(big)})")

    big = big.rename(columns={"fr_hz": "firing_rate"})
    big = big[big["region"].astype(str) != ""].copy()
    big["firing_rate"] = big["firing_rate"].clip(lower=1e-4)
    big["unique_cluster"] = (big["subject_expt_probe"].astype(str) + "_"
                              + big["cluster_ids"].astype(str))
    big["insertion_id"] = big["subject_expt_probe"]
    big["group"] = big["region"].map(REGION_TO_GROUP.get)
    big = big.dropna(subset=["group"])
    return big


def load_fsi_lookup():
    if not FSI_PATH.exists():
        print(f"  warning: {FSI_PATH} not found, no FSI exclusion applied")
        return {}
    with open(FSI_PATH) as f:
        raw = json.load(f)
    return {sep: {int(c) for c in ids} for sep, ids in raw.items()}


def split_cortical_fsis(df, fsi_lookup):
    """Returns (df without cortical FSIs, df of cortical FSIs only)."""
    if not fsi_lookup:
        return df.reset_index(drop=True), df.iloc[0:0].copy()

    fsi_pairs = set()
    for sep, ids in fsi_lookup.items():
        for cid in ids:
            fsi_pairs.add((sep, int(cid)))

    keys = list(zip(df["subject_expt_probe"].astype(str),
                    df["cluster_ids"].astype(int)))
    is_fsi = pd.Series([k in fsi_pairs for k in keys], index=df.index)
    is_ctx = df["group"] == "CORTEX"

    main = df[~(is_ctx & is_fsi)].reset_index(drop=True)
    fsi = df[is_ctx & is_fsi].reset_index(drop=True)
    return main, fsi


def apply_min_filters(df):
    """Drop regions with fewer than MIN_INSERTIONS or MIN_CLUSTERS in Wake."""
    ins_count = df.groupby("region")["subject_expt_probe"].nunique()
    keep_ins = set(ins_count[ins_count >= MIN_INSERTIONS].index)
    df = df[df["region"].isin(keep_ins)].copy()

    clust_count = (df[df["state"] == "W"]
                   .groupby("region")["unique_cluster"].nunique())
    keep_clu = set(clust_count[clust_count >= MIN_CLUSTERS].index)
    df = df[df["region"].isin(keep_clu)].copy()
    return df, keep_clu


# ─── Region ordering (within family, by Wake mean FR) ───────────────────────
def build_region_order(df, keep_regions):
    regions_sorted = []
    groups_for_region = []
    for group_name, group_regions in GROUP_REGION_ORDER:
        present = [r for r in group_regions if r in keep_regions]
        for vr in sorted(keep_regions):
            if vr in present or vr in regions_sorted:
                continue
            if REGION_TO_GROUP.get(vr) == group_name:
                present.append(vr)
        wake_means = {}
        for r in present:
            sub = df[(df["region"] == r) & (df["state"] == "W")]
            wake_means[r] = (sub["firing_rate"].mean()
                             if len(sub) else 0)
        present = sorted(present, key=lambda r: wake_means.get(r, 0),
                          reverse=True)
        for r in present:
            if r not in regions_sorted:
                regions_sorted.append(r)
                groups_for_region.append(group_name)
    return regions_sorted, groups_for_region


def compute_region_stats(df, regions_sorted):
    median_v = {s: [] for s in STATE_ORDER}
    q25_v = {s: [] for s in STATE_ORDER}
    q75_v = {s: [] for s in STATE_ORDER}
    n_cl = {s: [] for s in STATE_ORDER}
    n_ins = {s: [] for s in STATE_ORDER}

    for region in regions_sorted:
        for state in STATE_ORDER:
            sub = df[(df["region"] == region) & (df["state"] == state)]
            vals = sub["firing_rate"].values
            if len(vals):
                median_v[state].append(float(np.median(vals)))
                q25_v[state].append(float(np.percentile(vals, 25)))
                q75_v[state].append(float(np.percentile(vals, 75)))
                n_cl[state].append(int(sub["unique_cluster"].nunique()))
                n_ins[state].append(int(sub["insertion_id"].nunique()))
            else:
                median_v[state].append(np.nan)
                q25_v[state].append(np.nan)
                q75_v[state].append(np.nan)
                n_cl[state].append(0)
                n_ins[state].append(0)
    return median_v, q25_v, q75_v, n_cl, n_ins


# ─── Colormap helpers ───────────────────────────────────────────────────────
CMAP_C = LinearSegmentedColormap.from_list("nat_neuro", [
    "#F7F7F7", "#FDD49E", "#FDBB84", "#FC8D59", "#E34A33", "#B30000",
])


def make_tint(chip_rgba):
    r, g, b, _ = chip_rgba
    t = TINT_STRENGTH
    tint = (r * t + (1 - t), g * t + (1 - t), b * t + (1 - t))
    edge = (r * 0.6 + 0.4, g * 0.6 + 0.4, b * 0.6 + 0.4)
    return tint, edge


def build_cmaps(median_v):
    all_med = np.concatenate([median_v[st] for st in STATE_ORDER])
    all_med = all_med[np.isfinite(all_med)]
    if len(all_med) < 2:
        vmin_c, vmax_c = 0.0, 50.0
    else:
        vmin_c, vmax_c = np.percentile(all_med, [2, 98])
    norm_c = Normalize(vmin=float(vmin_c), vmax=float(vmax_c))

    samples = []
    for i in range(256):
        rgba = CMAP_C(i / 255)
        tinted_rgb, _ = make_tint(rgba)
        samples.append((*tinted_rgb, 1.0))
    cmap_tinted = LinearSegmentedColormap.from_list(
        "nat_neuro_tinted", samples, N=256,
    )
    return norm_c, cmap_tinted


# ─── Compute layout row_height ──────────────────────────────────────────────
def compute_row_height(groups_for_region):
    header_y = 0.96
    total = 4.5
    first = True
    for ri in range(len(groups_for_region)):
        grp = groups_for_region[ri]
        if ri == 0 or grp != groups_for_region[ri - 1]:
            if not first:
                total += GROUP_GAP
            total += 0.5
            first = False
        total += ROW_STEP_MUL
    total += 5
    return header_y, header_y / total


# ─── Panel A ────────────────────────────────────────────────────────────────
def jitter(n, scale=0.06):
    return np.random.default_rng(42).normal(0, scale, n)


def draw_panel_a(ax, df):
    x = 0
    xtick_pos = []
    xtick_labels = []
    group_spans = {}
    for group in GROUP_ORDER:
        gdf = df[df["group"] == group]
        if gdf.empty:
            continue
        group_start = x
        for state in STATE_ORDER:
            sdf = gdf[gdf["state"] == state]
            vals = sdf["firing_rate"].values
            n = len(vals)
            rng = np.random.default_rng(42)
            vals_plot = (vals[rng.choice(n, min(300, n), replace=False)]
                         if n > 300 else vals)
            ax.scatter(x + jitter(len(vals_plot), 0.12), vals_plot,
                       s=1.5, alpha=0.25, color=STATE_COLORS[state],
                       lw=0, rasterized=True)
            mn = float(np.mean(vals))
            se = float(np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
            ax.plot([x - 0.15, x + 0.15], [mn, mn],
                    color=STATE_COLORS[state], lw=2.0,
                    solid_capstyle="round", zorder=5)
            ax.plot([x, x], [mn - se, mn + se],
                    color=STATE_COLORS[state], lw=1.2,
                    solid_capstyle="round", zorder=5)
            xtick_pos.append(x)
            xtick_labels.append(STATE_LABELS[state])
            x += 0.75
        group_spans[group] = (group_start, x - 0.75)
        x += 1.2

    ax.set_yscale("log")
    ax.set_ylabel("Firing rate (Hz)", fontsize=10)
    ax.set_xticks(xtick_pos)
    ax.set_xticklabels(xtick_labels, rotation=45, ha="right", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)

    for group, (start, end) in group_spans.items():
        mid = (start + end) / 2
        ax.annotate(GROUP_LABELS[group], xy=(mid, 0),
                    xycoords=("data", "axes fraction"),
                    xytext=(0, -30), textcoords="offset points",
                    ha="center", va="top",
                    fontsize=8, fontweight="bold")
        ax.annotate("", xy=(start - 0.2, -0.02),
                    xycoords=("data", "axes fraction"),
                    xytext=(end + 0.2, -0.02),
                    textcoords=("data", "axes fraction"),
                    arrowprops=dict(arrowstyle="-", color="#999", lw=0.7))

    ylim_top = ax.get_ylim()[1]
    for group, (start, end) in group_spans.items():
        n_neurons = (df[(df["group"] == group) & (df["state"] == "W")]
                     ["unique_cluster"].nunique())
        ax.text((start + end) / 2, ylim_top * 0.7, f"n = {n_neurons}",
                ha="center", va="top", fontsize=7,
                color="#444", style="italic")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, lw=0.3, color=GRID_COLOR)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.6, x - 0.3)
    ax.text(-0.08, 1.03, "A", transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="top")


# ─── Panel B ────────────────────────────────────────────────────────────────
def draw_panel_b(ax, df):
    pivot = df.pivot_table(
        index=["group", "unique_cluster"],
        columns="state", values="firing_rate",
    )
    pivot = pivot.dropna(subset=["W", "R"]).reset_index()
    pivot["log2_R_W"] = np.log2(pivot["R"] / pivot["W"])
    pivot["log2_N_W"] = np.log2(pivot["N"] / pivot["W"])

    y_positions = []
    y_labels = []
    y = 0
    for group in GROUP_ORDER:
        gp = pivot[pivot["group"] == group]
        if gp.empty:
            continue
        for vals, color, offset in [
            (gp["log2_R_W"].dropna().values, STATE_COLORS["R"], 0),
            (gp["log2_N_W"].dropna().values, STATE_COLORS["N"], -0.4),
        ]:
            if len(vals) == 0:
                continue
            med = float(np.median(vals))
            q25, q75 = np.percentile(vals, [25, 75])
            ypos = y + offset
            ax.barh(ypos, q75 - q25, left=q25, height=0.25,
                    color=color, alpha=0.2, edgecolor="none")
            ax.plot([med, med], [ypos - 0.12, ypos + 0.12],
                    color=color, lw=1.8, solid_capstyle="round")
        y_positions.append(y - 0.2)
        y_labels.append(GROUP_LABELS[group])
        y -= 1.2

    ax.axvline(0, color="#999", lw=0.6, ls="--", zorder=0)
    ax.text(0.02, -0.22, "= Wake", fontsize=6.5, color="#999",
            va="top", ha="left",
            transform=ax.get_xaxis_transform())
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=8)
    # mathtext, not a literal U+2082: the figure's sans font has no SUBSCRIPT TWO glyph
    # and matplotlib renders it as a tofu box in both the PNG and the PDF.
    ax.set_xlabel(r"$\log_2$(FR / Wake FR)", fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.grid(True, lw=0.3, color=GRID_COLOR)
    ax.set_axisbelow(True)
    legend_el = [
        Line2D([0], [0], color=STATE_COLORS["R"], lw=2, label="REM / Wake"),
        Line2D([0], [0], color=STATE_COLORS["N"], lw=2, label="NREM / Wake"),
    ]
    ax.legend(handles=legend_el, frameon=False, fontsize=7,
              loc="upper left", bbox_to_anchor=(0.0, 1.35))
    ax.text(-0.18, 1.03, "B", transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="top")


# ─── Panel C: region chip table ─────────────────────────────────────────────
def draw_chip_table(
    ax, regions_sorted, groups_for_region,
    median_v, q25_v, q75_v, n_cl, n_ins,
    norm_c, header_y, row_height,
    panel_label="C", group_label_override=None, group_color_override=None,
    row_step_mul=None, chip_h_frac=None,
):
    ax.axis("off")
    if panel_label is not None:
        ax.text(-0.02, 1.01, panel_label, transform=ax.transAxes,
                fontsize=14, fontweight="bold", va="top")

    region_col_right = 0.14
    fr_col_left = 0.16
    fr_col_width = 0.24
    n_col_x = fr_col_left + 3 * fr_col_width + 0.03
    FONT_REGION = 7
    FONT_FR = 6.5
    FONT_N = 6
    FONT_HEADER = 9
    FONT_GROUP_LABEL = 7

    # State headers
    for si, state in enumerate(STATE_ORDER):
        cx = fr_col_left + si * fr_col_width + fr_col_width / 2
        rect = FancyBboxPatch(
            (fr_col_left + si * fr_col_width + 0.005, header_y),
            fr_col_width - 0.01, row_height * 1.3,
            boxstyle="round,pad=0.006",
            facecolor=STATE_COLORS[state], alpha=0.12,
            edgecolor=STATE_COLORS[state], linewidth=0.8,
            transform=ax.transAxes, clip_on=False,
        )
        ax.add_patch(rect)
        ax.text(cx, header_y + row_height * 0.65, STATE_LABELS[state],
                ha="center", va="center", fontsize=FONT_HEADER,
                fontweight="bold", color=STATE_COLORS[state],
                transform=ax.transAxes)

    ax.text((0.0 + region_col_right) / 2,
            header_y + row_height * 0.65, "Region",
            ha="center", va="center", fontsize=FONT_HEADER,
            fontweight="bold", color="#333", transform=ax.transAxes)
    ax.text(n_col_x + 0.03, header_y + row_height * 0.65, "n",
            ha="center", va="center", fontsize=FONT_HEADER - 1,
            fontweight="bold", color="#555", transform=ax.transAxes)

    prev_group = None
    # Row geometry: global by default, overridable per table. The FSI table has few
    # rows, so the default step leaves a visible white gap between chips where the big
    # table reads as continuous; it passes a tighter step and taller chips.
    _step_mul = ROW_STEP_MUL if row_step_mul is None else row_step_mul
    _chip_h = CHIP_H_FRAC if chip_h_frac is None else chip_h_frac

    cumulative_y = header_y - row_height * 4.5
    row_y_list = []
    ROW_STEP = row_height * _step_mul

    for ri, region in enumerate(regions_sorted):
        group = groups_for_region[ri]
        if group != prev_group:
            if prev_group is not None:
                cumulative_y -= row_height * GROUP_GAP
            label_text = (group_label_override
                          if group_label_override is not None
                          else GROUP_LABELS.get(group, group).upper())
            label_color = (group_color_override
                           if group_color_override is not None
                           else GROUP_COLORS.get(group, "#999"))
            label_y = cumulative_y + row_height * 1.2
            ax.text(0.0, label_y, label_text,
                    ha="left", va="bottom",
                    fontsize=FONT_GROUP_LABEL, fontweight="bold",
                    color=label_color, alpha=0.85, style="italic",
                    transform=ax.transAxes)
            sep_y = label_y - row_height * 0.25
            ax.plot([0.0, n_col_x + 0.08], [sep_y, sep_y],
                    color=label_color, lw=0.6, alpha=0.5,
                    transform=ax.transAxes, clip_on=False)
            cumulative_y -= row_height * 0.5
        prev_group = group
        y_row = cumulative_y
        row_y_list.append(y_row)

        if ri % 2 == 0:
            row_bg = FancyBboxPatch(
                (-0.005, y_row - row_height * CHIP_Y_FRAC - 0.001),
                n_col_x + 0.09, row_height * _chip_h + 0.002,
                boxstyle="round,pad=0.003",
                facecolor="#F5F5F5", alpha=0.4, edgecolor="none",
                transform=ax.transAxes, clip_on=False, zorder=0,
            )
            ax.add_patch(row_bg)

        bar_color = (group_color_override
                     if group_color_override is not None
                     else GROUP_COLORS.get(group, "#999"))
        bar_rect = FancyBboxPatch(
            (-0.01, y_row - row_height * 0.35), 0.005, row_height * 0.7,
            boxstyle="round,pad=0.001", facecolor=bar_color,
            alpha=0.6, edgecolor="none",
            transform=ax.transAxes, clip_on=False,
        )
        ax.add_patch(bar_rect)

        ax.text(0.005, y_row, region, ha="left", va="center",
                fontsize=FONT_REGION, color="#1a1a1a",
                transform=ax.transAxes)

        for si, state in enumerate(STATE_ORDER):
            cx = fr_col_left + si * fr_col_width + fr_col_width / 2
            med = median_v[state][ri]
            q25 = q25_v[state][ri]
            q75 = q75_v[state][ri]
            if np.isfinite(med):
                vmin_c, vmax_c = norm_c.vmin, norm_c.vmax
                chip_rgba = CMAP_C(norm_c(np.clip(med, vmin_c, vmax_c)))
                tint, edge_c = make_tint(chip_rgba)
                cell_bg = FancyBboxPatch(
                    (fr_col_left + si * fr_col_width + 0.008,
                     y_row - row_height * CHIP_Y_FRAC),
                    fr_col_width - 0.016, row_height * _chip_h,
                    boxstyle="round,pad=0.005",
                    facecolor=tint, alpha=0.9, edgecolor=edge_c,
                    linewidth=0.4,
                    transform=ax.transAxes, clip_on=False,
                )
                ax.add_patch(cell_bg)
                ax.text(cx, y_row,
                        f"{med:.1f}  [{q25:.1f}\u2013{q75:.1f}]",
                        ha="center", va="center",
                        fontsize=FONT_FR, color="#1a1a1a",
                        transform=ax.transAxes)
            else:
                ax.text(cx, y_row, "\u2014",
                        ha="center", va="center", fontsize=FONT_FR,
                        color="#aaa", transform=ax.transAxes)

        nc = n_cl["W"][ri] if n_cl["W"][ri] > 0 else n_cl["N"][ri]
        ni = n_ins["W"][ri] if n_ins["W"][ri] > 0 else n_ins["N"][ri]
        ax.text(n_col_x + 0.03, y_row, f"{int(nc)} ({int(ni)})",
                ha="center", va="center", fontsize=FONT_N, color="#777",
                transform=ax.transAxes)
        cumulative_y -= ROW_STEP

    return row_y_list, n_col_x


# ─── Render: main 3-panel figure ────────────────────────────────────────────
def render_main(df_main):
    df, keep_regions = apply_min_filters(df_main)
    regions_sorted, groups_for_region = build_region_order(df, keep_regions)
    median_v, q25_v, q75_v, n_cl, n_ins = compute_region_stats(
        df, regions_sorted)
    norm_c, cmap_tinted = build_cmaps(median_v)
    header_y, row_height = compute_row_height(groups_for_region)

    n_rows = len(regions_sorted)
    fig_height = max(18, 6 + n_rows * 0.28)
    fig = plt.figure(figsize=(7.5, fig_height))

    outer_gs = gridspec.GridSpec(
        3, 1, height_ratios=[0.25, 1.2, 0.02],
        hspace=0.15, top=0.97, bottom=0.01, left=0.08, right=0.95,
    )
    top_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer_gs[0],
        width_ratios=[3, 1.2], wspace=0.4,
    )
    ax_a = fig.add_subplot(top_gs[0])
    ax_b = fig.add_subplot(top_gs[1])
    ax_c = fig.add_subplot(outer_gs[1])

    cbar_gs = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer_gs[2],
        width_ratios=[0.35, 0.25, 0.40],
    )
    cbar_ax = fig.add_subplot(cbar_gs[0, 1])

    draw_panel_a(ax_a, df)
    draw_panel_b(ax_b, df)
    row_y_list, n_col_x = draw_chip_table(
        ax_c, regions_sorted, groups_for_region,
        median_v, q25_v, q75_v, n_cl, n_ins,
        norm_c, header_y, row_height,
    )

    if row_y_list:
        ax_c.text(0.0, row_y_list[-1] - row_height * 3,
                  "Values: median [Q25\u2013Q75] (Hz).    "
                  "n: clusters (insertions).    "
                  "Color: median FR.    "
                  "Pre-stim FR: \u22121 s to 0 s.",
                  ha="left", va="top", fontsize=6, color="#999",
                  style="italic", transform=ax_c.transAxes)

    sm = cm.ScalarMappable(cmap=cmap_tinted, norm=norm_c)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.ax.tick_params(labelsize=6, width=0.3, length=2)
    cbar.set_label("Median firing rate (Hz)", fontsize=6.5, labelpad=2)
    cbar.outline.set_linewidth(0.3)

    out_png = FIG_DIR / "figS10b_spont_fr.png"
    out_pdf = FIG_DIR / "figS10b_spont_fr.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png.name}  ({n_rows} regions)")


# ─── Render: cortical FSI table ─────────────────────────────────────────────
def render_fsi(df_fsi):
    if df_fsi.empty:
        print("No cortical FSIs in data; skipping FSI table.")
        return

    fsi_clust_count = (df_fsi[df_fsi["state"] == "W"]
                       .groupby("region")["unique_cluster"].nunique())
    keep = set(fsi_clust_count[fsi_clust_count >= FSI_MIN_CLUSTERS].index)
    if not keep:
        print("No FSI regions meet min-cluster threshold; skipping.")
        return

    wake_means = {}
    for r in keep:
        sub = df_fsi[(df_fsi["region"] == r) & (df_fsi["state"] == "W")]
        wake_means[r] = (sub["firing_rate"].mean() if len(sub) else 0)
    fsi_regions = sorted(keep, key=lambda r: wake_means.get(r, 0),
                          reverse=True)
    fsi_groups = ["CORTEX"] * len(fsi_regions)

    median_v, q25_v, q75_v, n_cl, n_ins = compute_region_stats(
        df_fsi, fsi_regions)
    norm_c, cmap_tinted = build_cmaps(median_v)

    header_y = 0.96
    total = 4.5 + 0.5 + len(fsi_regions) * ROW_STEP_MUL + 5
    row_height = header_y / total

    n_rows = len(fsi_regions)
    # Headroom for the title: it is drawn above the axes, and at top=0.92 it landed on
    # the Region / Wake / NREM / REM header row.
    fig_height = max(3, 2.0 + n_rows * 0.28)
    fig = plt.figure(figsize=(7.5, fig_height))

    outer_gs = gridspec.GridSpec(
        2, 1, height_ratios=[1.0, 0.02],
        hspace=0.12, top=0.86, bottom=0.04, left=0.08, right=0.95,
    )
    ax = fig.add_subplot(outer_gs[0])
    cbar_gs = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer_gs[1],
        width_ratios=[0.35, 0.25, 0.40],
    )
    cbar_ax = fig.add_subplot(cbar_gs[0, 1])

    # Panel letter drawn here rather than via draw_chip_table's panel_label, which puts
    # it at (-0.02, 1.01) -- directly under this title.
    ax.text(-0.07, 1.09, "D", transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="top")
    ax.text(-0.02, 1.09, "Cortical fast-spiking interneurons",
            transform=ax.transAxes, fontsize=10, fontweight="bold",
            color=GROUP_COLORS["CORTEX"], ha="left", va="top")

    row_y_list, n_col_x = draw_chip_table(
        ax, fsi_regions, fsi_groups,
        median_v, q25_v, q75_v, n_cl, n_ins,
        norm_c, header_y, row_height,
        panel_label=None,
        group_label_override="CORTEX (FSI)",
        group_color_override=GROUP_COLORS["CORTEX"],
        row_step_mul=1.05, chip_h_frac=0.95,
    )

    if row_y_list:
        ax.text(0.0, row_y_list[-1] - row_height * 3,
                "Values: median [Q25\u2013Q75] (Hz).    "
                "n: clusters (insertions).    "
                "Color: median FR.    "
                "Pre-stim FR: \u22121 s to 0 s.    "
                "Cortical FSI only.",
                ha="left", va="top", fontsize=6, color="#999",
                style="italic", transform=ax.transAxes)

    sm = cm.ScalarMappable(cmap=cmap_tinted, norm=norm_c)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.ax.tick_params(labelsize=6, width=0.3, length=2)
    cbar.set_label("Median firing rate (Hz)", fontsize=6.5, labelpad=2)
    cbar.outline.set_linewidth(0.3)

    out_png = FIG_DIR / "figS10b_fsi.png"
    out_pdf = FIG_DIR / "figS10b_fsi.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png.name}  ({n_rows} regions)")


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    mpl.rcParams.update({
        "figure.dpi": 300, "figure.facecolor": "white",
        "axes.facecolor": "white", "font.family": "Arial",
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 10,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    print("Loading baseline FR from psth_cache parquets...")
    df_all = load_baseline_data()
    print(f"  {len(df_all):,} rows, "
          f"{df_all['unique_cluster'].nunique():,} clusters, "
          f"{df_all['region'].nunique()} regions")

    fsi_lookup = load_fsi_lookup()
    n_fsi = sum(len(v) for v in fsi_lookup.values())
    print(f"  FSI lookup: {n_fsi} cortical FSI clusters")

    df_main, df_fsi = split_cortical_fsis(df_all, fsi_lookup)
    print(f"  After FSI exclusion (cortex only): "
          f"{df_main['unique_cluster'].nunique():,} clusters")
    print(f"  Cortical FSIs: {df_fsi['unique_cluster'].nunique():,} clusters")

    print("\nRendering main figure...")
    render_main(df_main)

    print("\nRendering FSI table...")
    render_fsi(df_fsi)

    print("\nDone.")


if __name__ == "__main__":
    main()