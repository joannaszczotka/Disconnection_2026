"""
Fig S17b: Latency heatmaps for excitatory and inhibitory sensory responders.

Two figures, each with two side-by-side panels (onset + peak/trough latency).
Each panel shows region × (3 stimuli × 3 states) chip-style cells, colored by
median latency (log scale, shared between onset and peak panels). Cells are
annotated with the median (large) and IQR (small).

    figS17b_latency_exc.{png,pdf}  excitatory responders
    figS17b_latency_inh.{png,pdf}  inhibitory responders

Inputs:
    data/processed/df_responders.parquet  (built by build_responder_dataframe.py)

Outputs:
    figures/figS17b_latency_exc.{png,pdf}
    figures/figS17b_latency_inh.{png,pdf}
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap, LogNorm

# THE PUBLISHED FIGURE USES `sunset`, DEFINED BELOW -- not lipari. cmcrameri has never
# been installed on the machine this figure was rendered on, so the lipari branch has
# never executed. Verified 2026-11-29 against figures/artifact_masked/
# figS17b_latency_exc.png: its colourbar runs #1A1535 -> #FFD79A and sits within 0.003
# (RGB, median 0.0019) of the sunset ramp, which is rendering noise.
#
# CONSEQUENCE: installing cmcrameri CHANGES THIS FIGURE'S COLOURS relative to the
# submitted version. requirements.txt leaves it commented out for exactly that reason.
# lipari is kept here as an alternative palette, not as the published default.
try:
    from cmcrameri import cm as cmc
    CMAP = cmc.lipari
except ImportError:
    CMAP = LinearSegmentedColormap.from_list(
        "sunset",
        ["#FFF4E0", "#FFD79A", "#F5A05C", "#D9594C",
         "#8B3A6E", "#3B2C5E", "#1A1535"],
    )


# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code"))
import config as _cfg                   # variant-aware paths
from config import PROCESSED, FIG_DIR
RESP_PATH = PROCESSED / "df_responders.parquet"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ─── Constants ──────────────────────────────────────────────────────────────
KEEP_STATES = ["W", "N", "R"]
STIM_ORDER = ["flash", "click", "puff"]
STATE_LABEL = {"W": "Wake", "N": "NREM", "R": "REM"}
STATE_COL = {"W": "#1F1F1F", "N": "#1F4E79", "R": "#A0303A"}

# Family panels (regions with too few responders are excluded inline)
PANEL_DEFS = [
    ("Cortex", ["VISp", "VISpm", "VISa", "VISam", "RSP",
                "SSp", "MOp", "MOs", "ACA"]),
    ("Thalamus", ["LG", "MG", "PO", "PVT", "MD", "LP", "LD",
                  "VPM", "VPL", "CM", "CL", "PF", "PCN", "RT",
                  "VM", "VAL"]),
    ("Basal ganglia", ["CP", "LS", "SNr", "SNc", "SF", "STR"]),
    ("Hippocampus", ["CA1", "CA3", "DG", "SUB", "POST"]),
    ("Brainstem", ["MB", "SC", "MRN", "IC", "APN", "PPT", "RN",
                   "RPF", "PAG", "NPC", "CS", "PRNc", "VTA", "P"]),
]
FAMILY_ACCENT = {
    "Cortex": "#3F6CA0", "Thalamus": "#D88A3A",
    "Basal ganglia": "#7B5AA8", "Hippocampus": "#5BA055",
    "Brainstem": "#C9504F",
}


# ─── Layout ─────────────────────────────────────────────────────────────────
CHIP_W, CHIP_H = 2.55, 1.55
CHIP_GAP_X, CHIP_GAP_STIM = 0.13, 0.75
ROW_PITCH, FAM_GAP, CORNER_R = 1.78, 0.75, 0.28
X_REGION_LABEL, X_FAM_BAR, X_FAM_LABEL = -0.40, -2.75, -3.25


# ─── Loading ────────────────────────────────────────────────────────────────
def load_responders():
    df = pd.read_parquet(RESP_PATH)
    # Cohort is a READ-TIME filter (config.select_cohort / DISCO_COHORT); without it the
    # figure's n is whatever df_responders last held. Latencies are stimulus-evoked, so
    # run with DISCO_COHORT=standard (28 animals).
    n0 = len(df)
    df = _cfg.select_cohort(df)
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    print(f"[cohort] df_responders {n0:,} -> {len(df):,} rows "
          f"({'%d probes, %d subjects' % _cfg.cohort_counts(df)})")
    df = df[df["state"].isin(KEEP_STATES) &
            df["stimulus"].isin(STIM_ORDER)].copy()
    return df


def build_latency_table(df, direction):
    """Per-cluster latencies for excitatory or inhibitory responders."""
    if direction == "exc":
        sub = df[df["is_excitatory"].astype(bool)]
        onset_col, peak_col = "exc_onset_s", "exc_peak_s"
    else:
        sub = df[df["is_inhibitory"].astype(bool)]
        onset_col, peak_col = "inh_onset_s", "inh_trough_s"

    out = sub[["region_group", "stimulus", "state",
               onset_col, peak_col]].copy()
    out = out.rename(columns={onset_col: "onset_s", peak_col: "peak_s"})
    out = out.dropna(subset=["peak_s"]).copy()
    out["onset_ms"] = out["onset_s"] * 1000.0
    out["peak_ms"] = out["peak_s"] * 1000.0
    return out


# ─── Aggregation ────────────────────────────────────────────────────────────
def _agg(g):
    out = {}
    for col, prefix in [("onset_ms", "onset"), ("peak_ms", "peak")]:
        s = g[col].dropna()
        out[f"{prefix}_med"] = float(np.median(s)) if len(s) else np.nan
        out[f"{prefix}_q1"] = float(np.percentile(s, 25)) if len(s) else np.nan
        out[f"{prefix}_q3"] = float(np.percentile(s, 75)) if len(s) else np.nan
    return pd.Series(out)


def make_pivots(lat_df, region_order):
    ns = (lat_df.groupby(["region_group", "stimulus", "state"], observed=True)
          .apply(_agg).reset_index())

    full_idx = pd.MultiIndex.from_product([STIM_ORDER, KEEP_STATES])

    def piv(col):
        return (ns.pivot_table(index="region_group",
                               columns=["stimulus", "state"],
                               values=col, aggfunc="first")
                  .reindex(index=region_order)
                  .reindex(columns=full_idx))
    return (piv("onset_med"), piv("onset_q1"), piv("onset_q3"),
            piv("peak_med"), piv("peak_q1"), piv("peak_q3"))


# ─── Drawing helpers ────────────────────────────────────────────────────────
def _text_color_for(rgba):
    r, g, b = rgba[:3]
    def _lin(c): return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    L = 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)
    return "white" if L < 0.42 else "#161616"


def get_grouped(med):
    out = []
    for fam, regs in PANEL_DEFS:
        present = [r for r in regs if r in med.index]
        if present:
            out.append((fam, present))
    return out


def draw_panel(ax, med, q1, q3, title, norm):
    grouped = get_grouped(med)
    flat = [r for _, rs in grouped for r in rs]
    n_st, n_sm = len(KEEP_STATES), len(STIM_ORDER)

    # X coordinates
    col_x = []
    x = 0.0
    for si in range(n_sm):
        for ki in range(n_st):
            col_x.append(x)
            x += CHIP_W + CHIP_GAP_X
        x += CHIP_GAP_STIM
    col_x = np.array(col_x)

    # Y coordinates
    row_y = []
    fam_blocks = []
    y = 0.0
    for fam, rs in grouped:
        y_top = y
        for _ in rs:
            row_y.append(y)
            y += ROW_PITCH
        fam_blocks.append((y_top, len(rs), fam))
        y += FAM_GAP
    row_y = np.array(row_y)

    # Chips
    for ri, ry in enumerate(row_y):
        reg = flat[ri]
        for ci, cx in enumerate(col_x):
            si, ki = ci // n_st, ci % n_st
            stim, st = STIM_ORDER[si], KEEP_STATES[ki]
            v = med.loc[reg, (stim, st)]
            if np.isnan(v):
                chip = FancyBboxPatch(
                    (cx, ry), CHIP_W, CHIP_H,
                    boxstyle=f"round,pad=0,rounding_size={CORNER_R}",
                    facecolor="#F4F4F4", edgecolor="none", lw=0,
                )
                ax.add_patch(chip)
                ax.text(cx + CHIP_W / 2, ry + CHIP_H / 2, "—",
                        ha="center", va="center",
                        color="#C8C8C8", fontsize=18)
                continue
            c = CMAP(norm(v))
            chip = FancyBboxPatch(
                (cx, ry), CHIP_W, CHIP_H,
                boxstyle=f"round,pad=0,rounding_size={CORNER_R}",
                facecolor=c, edgecolor="none", lw=0,
            )
            ax.add_patch(chip)
            tc = _text_color_for(c)
            ax.text(cx + CHIP_W / 2, ry + CHIP_H * 0.36, f"{v:.0f}",
                    ha="center", va="center", color=tc,
                    fontsize=26, fontweight="bold")
            iqr = (f"{q1.loc[reg, (stim, st)]:.0f}"
                   f"–{q3.loc[reg, (stim, st)]:.0f}")
            ax.text(cx + CHIP_W / 2, ry + CHIP_H * 0.74, iqr,
                    ha="center", va="center", color=tc,
                    fontsize=16, alpha=0.88)

    # Region labels
    for reg, ry in zip(flat, row_y):
        ax.text(X_REGION_LABEL, ry + CHIP_H / 2, reg,
                ha="right", va="center",
                fontsize=17, color="#1A1A1A")

    # Family bars
    for y_top, n, fam in fam_blocks:
        accent = FAMILY_ACCENT.get(fam, "#555")
        bar_h = (n - 1) * ROW_PITCH + CHIP_H
        ax.add_patch(Rectangle(
            (X_FAM_BAR, y_top + 0.06), 0.20, bar_h - 0.12,
            facecolor=accent, edgecolor="none",
        ))
        ax.text(X_FAM_LABEL, y_top + bar_h / 2, fam,
                ha="center", va="center", rotation=90,
                fontsize=24, fontweight="bold",
                style="italic", color=accent)

    # State sub-labels
    for ci, cx in enumerate(col_x):
        st = KEEP_STATES[ci % n_st]
        ax.text(cx + CHIP_W / 2, -0.75, STATE_LABEL[st],
                ha="center", va="center", fontsize=16,
                color=STATE_COL[st], fontweight="bold")

    # Stimulus headers
    for si, stim in enumerate(STIM_ORDER):
        ci0, ci1 = si * n_st, si * n_st + n_st - 1
        xL, xR = col_x[ci0], col_x[ci1] + CHIP_W
        ax.plot([xL + 0.20, xR - 0.20], [-1.75, -1.75],
                color="#888", lw=1.3)
        ax.text((xL + xR) / 2, -2.45, stim.capitalize(),
                ha="center", va="center", fontsize=20,
                fontweight="bold", color="#161616")

    # Panel title
    ax.text((col_x[0] + col_x[-1] + CHIP_W) / 2, -3.85, title,
            ha="center", va="center", fontsize=22, fontweight="bold")

    ax.set_xlim(X_FAM_LABEL - 0.7, col_x[-1] + CHIP_W + 0.3)
    ax.set_ylim(row_y[-1] + CHIP_H + 0.7, -4.6)
    ax.set_aspect("equal")
    ax.axis("off")


def render_figure(lat_df, suptitle, peak_label, output_stem):
    region_order = [r for _, regs in PANEL_DEFS for r in regs]
    om, oq1, oq3, pm, pq1, pq3 = make_pivots(lat_df, region_order)

    if om.dropna(how="all").empty:
        print(f"  [skip] {suptitle}: no data")
        return

    allv = np.concatenate([om.values.ravel(), pm.values.ravel()])
    allv = allv[np.isfinite(allv)]
    if len(allv) == 0:
        print(f"  [skip] {suptitle}: no finite values")
        return
    norm = LogNorm(vmin=max(allv.min(), 1), vmax=allv.max())

    n_rows = len(om.dropna(how="all"))
    fig_h = max(13, n_rows * 0.85 + 5.0)

    with mpl.rc_context({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial",
                                              "DejaVu Sans"]}):
        fig, axes = plt.subplots(1, 2, figsize=(30, fig_h), dpi=240)

        draw_panel(axes[0], om, oq1, oq3, "Onset latency (ms)", norm)
        draw_panel(axes[1], pm, pq1, pq3,
                   f"{peak_label} latency (ms)", norm)

        fig.suptitle(suptitle, fontsize=28, fontweight="bold", y=0.995)

        cbar_ax = fig.add_axes([0.945, 0.22, 0.011, 0.55])
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=CMAP)
        cb = fig.colorbar(sm, cax=cbar_ax)
        cb.set_label("Latency (ms, log scale)", fontsize=16, color="#333")
        cb.ax.tick_params(labelsize=13, color="#999")
        cb.outline.set_visible(False)

        plt.subplots_adjust(left=0.04, right=0.93, wspace=0.05,
                            top=0.94, bottom=0.04)

        out_png = FIG_DIR / f"{output_stem}.png"
        out_pdf = FIG_DIR / f"{output_stem}.pdf"
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        fig.savefig(out_pdf, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {out_png.name}")


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    print(f"Loading {RESP_PATH.name}...")
    df = load_responders()
    print(f"  {len(df):,} responder records")

    lat_exc = build_latency_table(df, "exc")
    lat_inh = build_latency_table(df, "inh")
    print(f"  {len(lat_exc):,} excitatory responders w/ peak latency")
    print(f"  {len(lat_inh):,} inhibitory responders w/ trough latency")

    print("\nRendering excitatory panel...")
    render_figure(lat_exc, "Excitatory responders", "Peak",
                  "figS17b_latency_exc")

    print("Rendering inhibitory panel...")
    render_figure(lat_inh, "Inhibitory responders", "Trough",
                  "figS17b_latency_inh")

    print("\nDone.")


if __name__ == "__main__":
    main()