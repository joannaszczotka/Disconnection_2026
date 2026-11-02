"""
Fig 5_ — sensory disconnection summary

Design:
  - Wake reference: BLACK ridge + greyscale KDE intensity fill (white→grey→black),
    based on Wake responder peak latencies. Drawn on EVERY panel.
  - On NREM panel: NREM ridge in BLUE, with its OWN blue-gradient KDE intensity fill
    (white→blue→dark blue) based on NREM responder peak latencies. Overlaid on
    top of the grey wake reference (occluding it where overlapping).
  - On REM panel: same idea, RED gradient based on REM responder peak latencies.
  - Region labels and scale bars: BLACK on all panels.


Inputs:
  data/processed/psth_cache/{cortex,subcort}/group_<REGION>.parquet
  data/processed/df_responders.parquet

Outputs:
  figures/fig5_summary.png
  figures/fig5_summary.pdf
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon as MplPolygon
from scipy.ndimage import gaussian_filter1d

# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
PROCESSED_DIR = _cfg.PROCESSED
PSTH_CACHE_DIRS = [
    _cfg.PSTH_CACHE / "cortex",
    _cfg.PSTH_CACHE / "subcort",
]
RESPONDERS_PATH = PROCESSED_DIR / "df_responders.parquet"
FIG_DIR = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ─── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 13,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 250,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# ─── Constants ──────────────────────────────────────────────────────────────
PLOT_X = (-0.01, 0.155)      # display window (s)
LATENCY_MAX = 0.350          # cap for KDE peak latencies (s)
YVAR = "fr_norm"

STATE_MAP = {"W": "Wake", "N": "NREM", "R": "REM"}
STATES_TO_LOAD = list(STATE_MAP.keys())
SKIP_STIMS = {"movie", "usv"}

STATE_ORDER = ["Wake", "NREM", "REM"]
STATE_LABEL = {"Wake": "Wake", "NREM": "NREM sleep", "REM": "REM sleep"}

MACROS_ORDER = ["Brainstem", "Thalamus", "Cortex"]

# ─── Color schemes (per STATE, not per macro) ──────────────────────────────
# Each state has its own white→mid→dark gradient that drives BOTH the line
# color and the KDE intensity colormap. To revert any state to greyscale,
# just set its mid/dark to greys.

STATE_COLORS = {
    "Wake": {
        # Ghostly wake reference — darker than the previous attempt so it
        # reads more clearly as a reference behind colored overlays.
        "line":      "#777777",
        "fill_mid":  "#dcdcdc",
        "fill_dark": "#6a6a6a",
    },
    "NREM": {
        # Pastel blue, more saturated across all three stops
        "line":      "#6a98d3",
        "fill_mid":  "#a3c8e8",
        "fill_dark": "#4575b3",
    },
    "REM": {
        # Pastel dusty rose, more saturated across all three stops
        "line":      "#d08080",
        "fill_mid":  "#ecb0b0",
        "fill_dark": "#ad5555",
    },
}

# Panel-title accent colors (pulled from the line color of each state)
STATE_ACCENT = {s: STATE_COLORS[s]["line"] for s in STATE_ORDER}

N_FINE = 300
KDE_SIGMA = 8

REGION_TO_MACRO = {
    # Cortex
    "VISp": "Cortex", "VISpm": "Cortex", "VISa": "Cortex", "VISam": "Cortex",
    "VISl": "Cortex", "SSp":  "Cortex", "SSs":  "Cortex", "MOp":  "Cortex",
    "MOs":  "Cortex", "ACA":  "Cortex", "RSP":  "Cortex", "AUD":  "Cortex",
    # Thalamus
    "LG":   "Thalamus", "LP":  "Thalamus", "VPM": "Thalamus", "VPL": "Thalamus",
    "PO":   "Thalamus", "MD":  "Thalamus", "RT":  "Thalamus", "MG":  "Thalamus",
    "LD":   "Thalamus", "VAL": "Thalamus", "VM":  "Thalamus", "CL":  "Thalamus",
    "CM":   "Thalamus", "PF":  "Thalamus", "PCN": "Thalamus", "PVT": "Thalamus",
    # Brainstem
    "SC":   "Brainstem", "IC":  "Brainstem", "MRN": "Brainstem", "VTA": "Brainstem",
    "PAG":  "Brainstem", "SNr": "Brainstem", "SNc": "Brainstem", "NOT": "Brainstem",
    "MB":   "Brainstem", "APN": "Brainstem", "PPT": "Brainstem", "RN":  "Brainstem",
    "RPF":  "Brainstem", "NPC": "Brainstem", "CS":  "Brainstem", "PRNc": "Brainstem",
    "P":    "Brainstem",
}


# ─── Loaders ────────────────────────────────────────────────────────────────
def load_psth_cache():
    parts = []
    for cache_dir in PSTH_CACHE_DIRS:
        if not cache_dir.exists():
            print(f"[psth_cache] missing: {cache_dir}")
            continue
        for pq in sorted(cache_dir.glob("group_*.parquet")):
            region = pq.stem.replace("group_", "")
            macro = REGION_TO_MACRO.get(region)
            if macro is None:
                continue
            df = pd.read_parquet(pq)
            df["region_group"] = region
            df["macro"] = macro
            parts.append(df)
    if not parts:
        raise FileNotFoundError(
            f"No matching parquets in {PSTH_CACHE_DIRS}. "
            "Run code/preprocessing/build_psth_cache.py first."
        )
    big = pd.concat(parts, ignore_index=True)
    big = big[big["state"].isin(STATES_TO_LOAD)]
    big = big[~big["stimulus"].isin(SKIP_STIMS)]
    print(f"[psth_cache] {len(big):,} rows "
          f"({big['region_group'].nunique()} region groups, "
          f"{big['macro'].nunique()} macros)")
    return big


def load_responders():
    if not RESPONDERS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {RESPONDERS_PATH}. "
            "Run code/preprocessing/build_responder_dataframe.py first."
        )
    resp = pd.read_parquet(RESPONDERS_PATH)
    # Cohort is a READ-TIME filter (config.select_cohort / DISCO_COHORT); without it
    # the figure's n is whatever the staged input last held.
    _n0 = len(resp)
    resp = _cfg.select_cohort(resp)
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    print(f"[cohort] df_responders {_n0:,} -> {len(resp):,} rows")
    resp = resp[resp["state"].isin(STATES_TO_LOAD)]
    resp = resp[~resp["stimulus"].isin(SKIP_STIMS)]
    resp = resp[resp["is_excitatory"] == True]
    resp = resp.copy()
    resp["macro"] = resp["region_group"].map(REGION_TO_MACRO)
    resp = resp.dropna(subset=["macro"])
    if "exc_peak_s" not in resp.columns:
        raise KeyError(
            "df_responders.parquet is missing exc_peak_s. "
            "Re-run build_responder_dataframe.py."
        )
    print(f"[responders] {len(resp):,} excitatory rows after macro filter")
    return resp


def gate_to_responders(big, resp):
    keys = resp[["subject_expt_probe", "cluster_ids", "state", "stimulus"]].drop_duplicates()
    gated = big.merge(keys,
                      on=["subject_expt_probe", "cluster_ids", "state", "stimulus"],
                      how="inner")
    print(f"[gating] {len(gated):,} PSTH rows after responder gate")
    return gated


# ─── Trace + dot building ───────────────────────────────────────────────────
def build_traces(big):
    out = {}
    for state_short, state_label in STATE_MAP.items():
        out[state_label] = {}
        sdf = big[big["state"] == state_short]
        for macro in MACROS_ORDER:
            mdf = sdf[sdf["macro"] == macro]
            if mdf.empty:
                out[state_label][macro] = (np.linspace(-0.1, 0.35, 50),
                                           np.zeros(50), np.zeros(50))
                continue
            sess_avg = (mdf.groupby(["subject_expt_probe", "stimulus", "bin_time"])[YVAR]
                          .mean().reset_index())
            sess_avg2 = (sess_avg.groupby(["subject_expt_probe", "bin_time"])[YVAR]
                                 .mean().reset_index())
            piv = sess_avg2.pivot_table(index="bin_time", columns="subject_expt_probe",
                                        values=YVAR)
            mn = piv.mean(axis=1).values
            se = piv.sem(axis=1).values
            t = piv.index.values
            ymin, ymax = mn.min(), mn.max()
            amp = max(ymax - ymin, 1e-6)
            out[state_label][macro] = (t, (mn - ymin) / amp, se / amp)
            n_clu = len(mdf[["subject_expt_probe", "cluster_ids"]].drop_duplicates())
            print(f"  trace {state_label:5s}/{macro:10s}: "
                  f"{piv.shape[1]} sess, {n_clu} clu")
    return out


def build_dots(resp):
    out = {}
    for state_short, state_label in STATE_MAP.items():
        out[state_label] = {}
        rdf = resp[(resp["state"] == state_short) & resp["exc_peak_s"].notna()]
        for macro in MACROS_ORDER:
            lats = rdf.loc[rdf["macro"] == macro, "exc_peak_s"].values
            lats = lats[(lats >= 0) & (lats <= LATENCY_MAX)]
            out[state_label][macro] = lats
            print(f"  dots {state_label:5s}/{macro:10s}: {len(lats)}")
    return out


def get_baseline(t, y):
    pre = (t >= PLOT_X[0]) & (t < 0)
    return y[pre].mean() if np.any(pre) else 0


# ─── Generic ridge drawer (replaces the two specific helpers) ──────────────
def _draw_state_ridge(ax, state_for_data, macro, offset, traces, dots,
                      n_max_global, vscale, color_scheme, zorder_base=1):
    """Draw one ridge: state-specific line + SEM band + KDE intensity fill.

    Parameters
    ----------
    state_for_data : str
        Which state's traces and dots to use ("Wake", "NREM", "REM").
    color_scheme : dict
        Keys: "line", "fill_mid", "fill_dark". Drives both the line color
        and the white→mid→dark colormap for the KDE intensity fill.
    zorder_base : int
        Mesh sits at zorder_base; line at zorder_base + 4. Higher base values
        for the state overlay so it occludes the wake reference where they
        overlap.

    Returns
    -------
    h : float
        Per-region height factor (used by scale-bar sizing).
    """
    t, y, sem = traces[state_for_data][macro]
    lats = dots[state_for_data][macro]

    mask = (t >= PLOT_X[0]) & (t <= PLOT_X[1])
    bl = get_baseline(t, y)
    h = max(len(lats) / n_max_global, 0.05)

    t_p = t[mask]
    y_p = (y[mask] - bl) * h * vscale
    sem_p = sem[mask] * h * vscale
    y_off = y_p + offset

    # KDE density fill
    lats_p = lats[(lats >= PLOT_X[0]) & (lats <= PLOT_X[1])]
    y_max_local = y_off.max()

    if len(lats_p) > 5 and y_max_local > offset + 0.01:
        counts, _ = np.histogram(lats_p, bins=N_FINE, range=PLOT_X)
        density = gaussian_filter1d(counts.astype(float), sigma=KDE_SIGMA)
        density = density / max(density.max(), 1e-9)

        cmap = LinearSegmentedColormap.from_list(
            f"cm_{state_for_data}",
            ["#ffffff", color_scheme["fill_mid"], color_scheme["fill_dark"]],
            N=256,
        )

        t_verts = np.linspace(PLOT_X[0], PLOT_X[1], N_FINE)
        y_lo = np.full(N_FINE, offset)
        y_hi = np.full(N_FINE, y_max_local)
        T = np.vstack([t_verts, t_verts])
        Y = np.vstack([y_lo, y_hi])
        Z = np.vstack([density, density])

        mesh = ax.pcolormesh(T, Y, Z, cmap=cmap, vmin=0, vmax=1,
                             shading="gouraud", zorder=zorder_base, rasterized=True)

        y_fine_off = np.interp(t_verts, t_p, y_off)
        bottom = list(zip(t_verts, np.full(N_FINE, offset)))
        top = list(zip(t_verts[::-1], y_fine_off[::-1]))
        clip_poly = MplPolygon(bottom + top, closed=True, transform=ax.transData)
        ax.add_patch(clip_poly)
        clip_poly.set_visible(False)
        mesh.set_clip_path(clip_poly)
    else:
        # Fallback for too-few-latencies cases (common in NREM/REM brainstem etc.)
        ax.fill_between(t_p, offset, y_off, color=color_scheme["fill_mid"],
                        alpha=0.30, linewidth=0, zorder=zorder_base)

    # SEM band
    ax.fill_between(t_p, y_off - sem_p, y_off + sem_p,
                    color=color_scheme["line"], alpha=0.10, linewidth=0,
                    zorder=zorder_base + 3)

    # Trace line
    ax.plot(t_p, y_off, lw=2.5, color=color_scheme["line"],
            solid_capstyle="round", zorder=zorder_base + 4)

    return h


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    big = load_psth_cache()
    resp = load_responders()
    big = gate_to_responders(big, resp)

    traces = build_traces(big)
    dots = build_dots(resp)

    n_max_global = max(len(dots[s][m]) for s in STATE_ORDER for m in MACROS_ORDER)

    # Vertical scale set by Wake traces (form the envelope on every panel)
    all_peaks = []
    for macro in MACROS_ORDER:
        t, y, _ = traces["Wake"][macro]
        mask = (t >= PLOT_X[0]) & (t <= PLOT_X[1])
        bl = get_baseline(t, y)
        h = max(len(dots["Wake"][macro]) / n_max_global, 0.05)
        all_peaks.append((y[mask] - bl).max() * h)
    global_peak = max(all_peaks)

    SLOT = 1.0
    SPACING = SLOT * 1.55
    VSCALE = SLOT * 0.90 / global_peak

    fig, axes = plt.subplots(3, 1, figsize=(5, 18), facecolor="white",
                             gridspec_kw={"hspace": 0.30})

    for state, ax in zip(STATE_ORDER, axes):
        accent = STATE_ACCENT[state]

        for j, macro in enumerate(MACROS_ORDER):
            offset = (len(MACROS_ORDER) - 1 - j) * SPACING

            # 1) Wake reference (greyscale, every panel)
            wh = _draw_state_ridge(
                ax, "Wake", macro, offset, traces, dots,
                n_max_global, VSCALE,
                color_scheme=STATE_COLORS["Wake"],
                zorder_base=1,
            )

            # 2) State overlay (NREM blue / REM red, with own KDE fill)
            if state != "Wake":
                _draw_state_ridge(
                    ax, state, macro, offset, traces, dots,
                    n_max_global, VSCALE,
                    color_scheme=STATE_COLORS[state],
                    zorder_base=10,  # higher zorder → occludes wake reference
                )

            ax.axhline(offset, color="#ddd", lw=0.5, zorder=0)

            # Region label — black on all panels
            ax.text(PLOT_X[0] + 0.002, offset + SLOT * 1.10, macro,
                    fontsize=13, fontweight="bold", color="#000000",
                    ha="left", va="bottom",
                    path_effects=[patheffects.withStroke(linewidth=3,
                                                         foreground="white")])

            # Per-region scale bar — black on all panels
            one_unit = wh * VSCALE
            bar_x = PLOT_X[1] + 0.005
            bar_y0 = offset
            bar_y1 = offset + one_unit
            ax.plot([bar_x, bar_x], [bar_y0, bar_y1],
                    color="#000000", lw=2, solid_capstyle="butt", clip_on=False)
            for yy, lab in [(bar_y0, "0"), (bar_y1, "1")]:
                ax.plot([bar_x - 0.002, bar_x], [yy, yy],
                        color="#000000", lw=1.5, clip_on=False)
                ax.text(bar_x + 0.003, yy, lab,
                        fontsize=9, fontweight="bold", color="#000000",
                        ha="left", va="center", clip_on=False)

        # Axis cosmetics
        ax.axvline(0, color="#bbb", lw=0.8, ls="--", zorder=0)
        total_h = (len(MACROS_ORDER) - 1) * SPACING + SLOT * 1.25
        ax.set_ylim(-0.08, total_h)
        ax.set_xlim(PLOT_X)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.set_xticks([0, 0.05, 0.10, 0.15])
        ax.set_xticklabels(["0", "50", "100", "150"], fontsize=14, fontweight="bold")
        ax.set_xlabel("Time from stimulus (ms)", fontsize=14, fontweight="bold")
        ax.set_ylabel("Normalized ΔFR\n(per-region, responder-fraction scaled)",
                      fontsize=11, fontweight="bold", labelpad=10)
        ax.tick_params(length=6, width=2)

        # Panel title in state-accent color (black for Wake, blue for NREM, red for REM)
        ax.set_title(STATE_LABEL[state], fontsize=20, fontweight="bold",
                     color=accent, loc="left")

    png_path = FIG_DIR / "fig52.png"
    pdf_path = FIG_DIR / "fig52.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"\nSaved: {png_path}")
    print(f"Saved: {pdf_path}")

    plt.show()


if __name__ == "__main__":
    main()