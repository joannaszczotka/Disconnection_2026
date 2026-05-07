"""
Fig 5 — sensory disconnection summary.

Three vertical panels (Wake / NREM sleep / REM sleep). Each stacks
Brainstem / Thalamus / Cortex as ridges, with:
  - KDE-density fill colored by responder peak-latency distribution
  - Wake ghost overlay on NREM/REM panels with deficit shading
  - Per-region scale bars (responder-count-scaled height)

Pools across all stimuli (excluding movie, usv).

Inputs:
  data/processed/psth_cache/{cortex,subcort}/group_<REGION>.parquet
      built by code/preprocessing/build_psth_cache.py
  data/processed/df_responders.parquet
      built by code/preprocessing/build_responder_dataframe.py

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
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
PSTH_CACHE_DIRS = [
    PROCESSED_DIR / "psth_cache" / "cortex",
    PROCESSED_DIR / "psth_cache" / "subcort",
]
RESPONDERS_PATH = PROCESSED_DIR / "df_responders.parquet"
FIG_DIR = REPO_ROOT / "figures"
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
MACRO_COLORS = {
    "Brainstem": "#F4C28C",
    "Thalamus":  "#8DD4D4",
    "Cortex":    "#D9A1CC",
}
MACRO_LINE = {
    "Brainstem": "#C47A2A",
    "Thalamus":  "#1E7878",
    "Cortex":    "#9B3D87",
}

C_NREM = "#3b7dd8"
C_REM = "#e04545"
STATE_ACCENT = {"Wake": "#333333", "NREM": C_NREM, "REM": C_REM}

N_FINE = 300
KDE_SIGMA = 8

# Region group → macro lookup. region_group values come from the canonical
# REGION_GROUP_RULES used in build_responder_dataframe.py and parquet filenames.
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
    """Concat psth_cache parquets; tag each with region_group + macro."""
    parts = []
    for cache_dir in PSTH_CACHE_DIRS:
        if not cache_dir.exists():
            print(f"[psth_cache] missing: {cache_dir}")
            continue
        for pq in sorted(cache_dir.glob("group_*.parquet")):
            region = pq.stem.replace("group_", "")
            macro = REGION_TO_MACRO.get(region)
            if macro is None:
                continue  # skip families we don't show (HPC, BG, CB)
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
    """Load df_responders.parquet, filter to excitatory + relevant macros."""
    if not RESPONDERS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {RESPONDERS_PATH}. "
            "Run code/preprocessing/build_responder_dataframe.py first."
        )
    resp = pd.read_parquet(RESPONDERS_PATH)
    resp = resp[resp["state"].isin(STATES_TO_LOAD)]
    resp = resp[~resp["stimulus"].isin(SKIP_STIMS)]
    resp = resp[resp["is_excitatory"] == True]
    resp = resp.copy()
    resp["macro"] = resp["region_group"].map(REGION_TO_MACRO)
    resp = resp.dropna(subset=["macro"])
    if "exc_peak_s" not in resp.columns:
        raise KeyError(
            "df_responders.parquet is missing exc_peak_s. "
            "Re-run build_responder_dataframe.py — it should now keep all "
            "lookup columns including timing."
        )
    print(f"[responders] {len(resp):,} excitatory rows after macro filter")
    return resp


def gate_to_responders(big, resp):
    """Keep only PSTH rows for (cluster, state, stim) triples that are responders."""
    keys = resp[["subject_expt_probe", "cluster_ids", "state", "stimulus"]].drop_duplicates()
    gated = big.merge(keys,
                      on=["subject_expt_probe", "cluster_ids", "state", "stimulus"],
                      how="inner")
    print(f"[gating] {len(gated):,} PSTH rows after responder gate")
    return gated


# ─── Trace + dot building ───────────────────────────────────────────────────
def build_traces(big):
    """{state_label: {macro: (t, mean_norm, sem_norm)}} pooled across stimuli.

    Aggregation: cluster mean (across stim within session×bin) → session mean
    → cross-session mean ± SEM. Each ridge is rescaled to [0, 1] for display.
    """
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
    """{state_label: {macro: array of responder peak latencies (s)}}."""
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


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    big = load_psth_cache()
    resp = load_responders()
    big = gate_to_responders(big, resp)

    traces = build_traces(big)
    dots = build_dots(resp)

    n_max_global = max(len(dots[s][m]) for s in STATE_ORDER for m in MACROS_ORDER)

    # Global peak (baseline-subtracted, responder-scaled) sets vertical scale
    all_peaks = []
    for state in STATE_ORDER:
        for macro in MACROS_ORDER:
            t, y, _ = traces[state][macro]
            mask = (t >= PLOT_X[0]) & (t <= PLOT_X[1])
            bl = get_baseline(t, y)
            h = max(len(dots[state][macro]) / n_max_global, 0.05)
            all_peaks.append((y[mask] - bl).max() * h)
    global_peak = max(all_peaks)

    SLOT = 1.0
    SPACING = SLOT * 1.55
    VSCALE = SLOT * 0.90 / global_peak

    # Wake ghost (overlay on NREM/REM panels)
    wake_ghost = {}
    for macro in MACROS_ORDER:
        t, y, sem = traces["Wake"][macro]
        mask = (t >= PLOT_X[0]) & (t <= PLOT_X[1])
        bl = get_baseline(t, y)
        h = max(len(dots["Wake"][macro]) / n_max_global, 0.05)
        wake_ghost[macro] = (
            t[mask],
            (y[mask] - bl) * h * VSCALE,
            sem[mask] * h * VSCALE,
        )

    # ── Figure ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(5, 18), facecolor="white",
                             gridspec_kw={"hspace": 0.30})

    for state, ax in zip(STATE_ORDER, axes):
        accent = STATE_ACCENT[state]
        accent_fill = {"Wake": "#888", "NREM": C_NREM, "REM": C_REM}[state]

        for j, macro in enumerate(MACROS_ORDER):
            t, y, sem = traces[state][macro]
            lats = dots[state][macro]
            fill_color = MACRO_COLORS[macro]
            line_color = MACRO_LINE[macro]

            mask = (t >= PLOT_X[0]) & (t <= PLOT_X[1])
            bl = get_baseline(t, y)
            n_resp = len(lats)
            h = max(n_resp / n_max_global, 0.05)

            t_p = t[mask]
            y_p = (y[mask] - bl) * h * VSCALE
            sem_p = sem[mask] * h * VSCALE

            offset = (len(MACROS_ORDER) - 1 - j) * SPACING
            y_off = y_p + offset

            # Wake ghost + deficit shading (NREM, REM only)
            if state != "Wake":
                wt, wy, _ = wake_ghost[macro]
                w_off = wy + offset
                ax.plot(wt, w_off, lw=1.0, color="#aaa", ls="--",
                        alpha=0.5, zorder=2)
                y_interp = np.interp(wt, t_p, y_off)
                ax.fill_between(wt, y_interp, w_off,
                                color=accent_fill, alpha=0.13,
                                linewidth=0, zorder=1)

            # KDE density fill — pcolormesh + clipping polygon
            lats_p = lats[(lats >= PLOT_X[0]) & (lats <= PLOT_X[1])]
            y_max_local = y_off.max()

            if len(lats_p) > 5 and y_max_local > offset + 0.01:
                counts, _ = np.histogram(lats_p, bins=N_FINE, range=PLOT_X)
                density = gaussian_filter1d(counts.astype(float), sigma=KDE_SIGMA)
                density = density / max(density.max(), 1e-9)

                cmap_wf = LinearSegmentedColormap.from_list(
                    "wf", ["#ffffff", fill_color, line_color], N=256)

                t_verts = np.linspace(PLOT_X[0], PLOT_X[1], N_FINE)
                y_lo = np.full(N_FINE, offset)
                y_hi = np.full(N_FINE, y_max_local)
                T = np.vstack([t_verts, t_verts])
                Y = np.vstack([y_lo, y_hi])
                Z = np.vstack([density, density])

                mesh = ax.pcolormesh(T, Y, Z, cmap=cmap_wf, vmin=0, vmax=1,
                                     shading="gouraud", zorder=1, rasterized=True)

                y_fine_off = np.interp(t_verts, t_p, y_off)
                bottom = list(zip(t_verts, np.full(N_FINE, offset)))
                top = list(zip(t_verts[::-1], y_fine_off[::-1]))
                clip_poly = MplPolygon(bottom + top, closed=True,
                                       transform=ax.transData)
                ax.add_patch(clip_poly)
                clip_poly.set_visible(False)
                mesh.set_clip_path(clip_poly)
            else:
                ax.fill_between(t_p, offset, y_off, color=fill_color,
                                alpha=0.05, linewidth=0, zorder=1)

            # SEM band + trace line
            ax.fill_between(t_p, y_off - sem_p, y_off + sem_p,
                            color=line_color, alpha=0.10, linewidth=0)
            ax.plot(t_p, y_off, lw=2.5, color=line_color,
                    solid_capstyle="round", zorder=5)
            ax.axhline(offset, color="#ddd", lw=0.5, zorder=0)

            # Region label
            ax.text(PLOT_X[0] + 0.002, offset + SLOT * 1.10, macro,
                    fontsize=13, fontweight="bold", color=line_color,
                    ha="left", va="bottom",
                    path_effects=[patheffects.withStroke(linewidth=3,
                                                         foreground="white")])

            # Per-region scale bar
            one_unit = h * VSCALE
            bar_x = PLOT_X[1] + 0.005
            bar_y0 = offset
            bar_y1 = offset + one_unit
            ax.plot([bar_x, bar_x], [bar_y0, bar_y1],
                    color=line_color, lw=2, solid_capstyle="butt", clip_on=False)
            for yy, lab in [(bar_y0, "0"), (bar_y1, "1")]:
                ax.plot([bar_x - 0.002, bar_x], [yy, yy],
                        color=line_color, lw=1.5, clip_on=False)
                ax.text(bar_x + 0.003, yy, lab,
                        fontsize=9, fontweight="bold", color=line_color,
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
        ax.tick_params(length=6, width=2)

        ax.set_title(STATE_LABEL[state], fontsize=20, fontweight="bold",
                     color=accent, loc="left")

    # Save
    png_path = FIG_DIR / "fig5_summary.png"
    pdf_path = FIG_DIR / "fig5_summary.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"\nSaved: {png_path}")
    print(f"Saved: {pdf_path}")

    plt.show()


if __name__ == "__main__":
    main()