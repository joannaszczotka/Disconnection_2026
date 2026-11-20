"""
Fig 4 — cortex cosine retention (main figure only).

Two-panel layout:
  Left:  within-state cosine + tau (half-life) inset
  Right: wake-template cosine + peak cosine inset

Insets show the quantity the LMM tests, so they agree with table S9 and the text:
large point = LMM estimated marginal mean ± 95% CI (lmm_emmeans.csv), small points =
per-animal means of the rows the model was fitted on (cosine_summary.csv), stars =
LMM contrasts (lmm_contrasts.csv). They used to plot each animal's half-peak of its
AVERAGED curve, a different estimator: on right-skewed tau (wake skew 1.8, max 324 ms)
that sat ~18 ms below the model mean (wake ~49 vs 67 ms), so the text and the figure
disagreed. The half-peak markers on the curves were removed for the same reason.

Inputs:
  data/processed/cosine_curves/cosine_hybrid/{cosine_curves,time_grid}.csv
  data/processed/cosine_curves/cosine_wake_template_crossstate/{cosine_curves,time_grid}.csv
  data/r_stats/cosine/{lmm_contrasts,lmm_emmeans,cosine_summary}.csv

Outputs:
  figures/fig4_cosine.png
  figures/fig4_cosine.pdf
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
CURVES_DIR = _cfg.PROCESSED / "cosine_curves"
R_DIR = _cfg.R_STATS / "cosine"
FIG_DIR = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ─── Style ──────────────────────────────────────────────────────────────────
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial"],
    "font.size": 8,
    "axes.linewidth": 0.5,
    "figure.dpi": 250,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ─── Constants ──────────────────────────────────────────────────────────────
CORTEX = {"VISp", "VISpm", "VISa", "VISam", "SSp", "SSs",
          "MOp", "MOs", "AUD", "ACA", "RSP"}
STATES = ["W", "N", "R"]
COL = {"W": "#2d2d2d", "N": "#3a7ebf", "R": "#c44e52"}
LAB = {"W": "Wake", "N": "NREM", "R": "REM"}


# ─── Curve metric ───────────────────────────────────────────────────────────
def time_to_half_peak(t_ms, y):
    """Time from peak to first crossing below half-peak (ms). No fitting."""
    peak_idx = int(np.argmax(y))
    peak_val = y[peak_idx]
    if peak_val <= 0:
        return np.nan, peak_idx
    half_val = peak_val / 2.0
    post = y[peak_idx:]
    below = np.where(post <= half_val)[0]
    if len(below) == 0:
        return np.nan, peak_idx
    fb = below[0]
    if fb == 0:
        return 0.0, peak_idx
    t_post = t_ms[peak_idx:]
    y_above, y_below = post[fb - 1], post[fb]
    t_above, t_below = t_post[fb - 1], t_post[fb]
    if y_above == y_below:
        t_cross = t_above
    else:
        frac = (y_above - half_val) / (y_above - y_below)
        t_cross = t_above + frac * (t_below - t_above)
    return float(t_cross - t_ms[peak_idx]), peak_idx


# ─── Load ───────────────────────────────────────────────────────────────────
def load_curves(path, time_path):
    df = pd.read_csv(path)
    # Cohort: READ-TIME filter (config.select_cohort / DISCO_COHORT).
    _n0 = len(df); df = _cfg.select_cohort(df)
    print(f"[cohort] cosine_curves {_n0:,} -> {len(df):,} rows")
    tg = pd.read_csv(time_path)
    cos_cols = [c for c in df.columns if c.startswith("cos_")]
    t_ms = tg["time_s"].values * 1000.0
    df["subject"] = df["subject_expt_probe"].str.split("_discoflow").str[0]
    return df, cos_cols, t_ms


cos_w, ws_cols, t_ms = load_curves(
    CURVES_DIR / "cosine_hybrid" / "cosine_curves.csv",
    CURVES_DIR / "cosine_hybrid" / "time_grid.csv",
)
cos_wk, wk_cols, t_wk_ms = load_curves(
    CURVES_DIR / "cosine_wake_template_crossstate" / "cosine_curves.csv",
    CURVES_DIR / "cosine_wake_template_crossstate" / "time_grid.csv",
)
WK_STATE_COL = "measure_state" if "measure_state" in cos_wk.columns else "state"

lmm_con = pd.read_csv(R_DIR / "lmm_contrasts.csv")
lmm_emm = pd.read_csv(R_DIR / "lmm_emmeans.csv")
cos_sum = pd.read_csv(R_DIR / "cosine_summary.csv")       # the LMM's own input rows
print(f"Loaded LMM contrasts: {len(lmm_con)} rows, emmeans: {len(lmm_emm)} rows")


# ─── R-stat lookup ──────────────────────────────────────────────────────────
def get_lmm_star(model_name, s1, s2, stimulus=None):
    sub = lmm_con[lmm_con["model"] == model_name]
    if stimulus is not None and "stimulus" in sub.columns:
        sub = sub[sub["stimulus"] == stimulus]
    row = sub[sub["contrast"] == f"{s1} - {s2}"]
    if row.empty:
        row = sub[sub["contrast"] == f"{s2} - {s1}"]
    if row.empty:
        return "?"
    return row["star"].values[0]


# ─── Subject-level metrics (for inset dot plots) ────────────────────────────
def model_rows_by_subject(analysis_type, col):
    """per-animal mean of the rows the LMM was fitted on (W/N/R only)"""
    d = _cfg.select_cohort(cos_sum)           # same filters as 9_cosinesimilarity_lmm.R
    d = d[d.stimulus.isin(["flash", "click", "puff"])]
    d = d[(d.analysis_type == analysis_type) & d.state.isin(STATES)]
    d = d[np.isfinite(d[col])]
    return d.groupby(["subject", "state"])[col].mean().unstack()


# ─── Inset dot-plot with R LMM stars ────────────────────────────────────────
def draw_stat_inset(ax_parent, piv, ylabel, title, lmm_model):
    ax_in = inset_axes(ax_parent, width="35%", height="45%", loc="upper right",
                       bbox_to_anchor=(0.0, 0.0, 0.98, 0.98),
                       bbox_transform=ax_parent.transAxes)

    # Paired connecting lines
    for s1, s2 in [("W", "N"), ("W", "R")]:
        if s1 in piv and s2 in piv:
            pp = piv[[s1, s2]].dropna()
            for _, row in pp.iterrows():
                ax_in.plot([STATES.index(s1), STATES.index(s2)],
                           [row[s1], row[s2]],
                           color="#e0e0e0", lw=0.4, zorder=1)

    # Per-animal dots + LMM estimate ± 95% CI
    emm = lmm_emm[lmm_emm.model == lmm_model].set_index("state")
    for si, st in enumerate(STATES):
        if st not in piv:
            continue
        vals = piv[st].dropna().values
        if len(vals) < 2:
            continue
        jit = np.random.default_rng(si + 7).uniform(-0.08, 0.08, len(vals))
        ax_in.scatter(np.full(len(vals), si) + jit, vals,
                      c=COL[st], s=18, alpha=0.5,
                      edgecolors="white", linewidths=0.3, zorder=3)
        e = emm.loc[st]
        ax_in.errorbar(si, e.emmean,
                       yerr=[[e.emmean - e["lower.CL"]], [e["upper.CL"] - e.emmean]],
                       fmt="o", color=COL[st], markersize=7, capsize=2.5,
                       markeredgecolor="white", markeredgewidth=0.4,
                       lw=0.8, zorder=5)
        print(f"  {lmm_model} {st}: EMM {e.emmean:.3f} [{e['lower.CL']:.3f}, {e['upper.CL']:.3f}]"
              f"  animals n={len(vals)}")

    # Significance brackets — only for significant LMM contrasts
    y_top = piv.max().max() * 1.08 if piv.max().max() > 0 else 1
    bracket_i = 0
    for s1, s2 in [("W", "N"), ("W", "R"), ("N", "R")]:
        star = get_lmm_star(lmm_model, s1, s2)
        if star in ("n.s.", "?", "", None):
            continue
        y = y_top + bracket_i * (y_top * 0.12)
        ax_in.plot([STATES.index(s1), STATES.index(s2)], [y, y], "k-", lw=0.4)
        ax_in.text((STATES.index(s1) + STATES.index(s2)) / 2,
                   y + y_top * 0.02, star,
                   ha="center", fontsize=7, fontweight="bold")
        bracket_i += 1

    ax_in.set_xticks(range(3))
    ax_in.set_xticklabels([LAB[s][0] for s in STATES], fontsize=7)
    ax_in.set_ylabel(ylabel, fontsize=7, fontweight="bold")
    if title:
        ax_in.set_title(title, fontsize=8, fontweight="bold", pad=3)
    ax_in.tick_params(labelsize=6)
    for spine in ax_in.spines.values():
        spine.set_edgecolor("#777")
        spine.set_linewidth(0.4)


# ─── Curve plotter ──────────────────────────────────────────────────────────
def plot_state_curves(ax, df, cos_cols, t_ms_arr, state_col,
                      mark_half_peak=False):
    sub_all = df[df["region"].isin(CORTEX)]
    for st in STATES:
        sub = sub_all[sub_all[state_col] == st]
        if sub.empty:
            continue
        vals = sub[cos_cols].values
        m = np.nanmean(vals, axis=0)
        n_finite = np.sum(np.isfinite(vals), axis=0).clip(1)
        sem = np.nanstd(vals, axis=0, ddof=1) / np.sqrt(n_finite)
        ax.fill_between(t_ms_arr, m - sem, m + sem, color=COL[st], alpha=0.12)
        ax.plot(t_ms_arr, m, color=COL[st], lw=2.2, zorder=3)

        if mark_half_peak:
            hl, pi = time_to_half_peak(t_ms_arr, m)
            if not np.isnan(hl):
                t_half = t_ms_arr[pi] + hl
                t_idx = np.argmin(np.abs(t_ms_arr - t_half))
                ax.plot(t_half, m[t_idx], "v", color=COL[st], markersize=8,
                        markeredgecolor="white", markeredgewidth=0.6, zorder=5)

    ax.axvline(0, color="k", ls="--", lw=0.5, alpha=0.3)
    ax.axhline(0, color="k", lw=0.3, alpha=0.15)
    ax.set_xlim(-50, 400)
    ax.set_ylim(-0.15, None)


# ═══ MAIN FIGURE ════════════════════════════════════════════════════════════
fig, (ax_ws, ax_wt) = plt.subplots(1, 2, figsize=(14, 5.5))
fig.subplots_adjust(bottom=0.14)

# Left panel — within-state
plot_state_curves(ax_ws, cos_w, ws_cols, t_ms, "state")
ax_ws.set_xlabel("Time from peak (ms)", fontsize=10)
ax_ws.set_ylabel("Cosine similarity", fontsize=10)
ax_ws.set_title("Same-state template", fontsize=12, fontweight="bold", loc="left")

piv_tau = model_rows_by_subject("within_state", "tau_ms")
draw_stat_inset(ax_ws, piv_tau, "t½ (ms)", "Half-life",
                lmm_model="m2_tau_within_state")

# Right panel — wake template
plot_state_curves(ax_wt, cos_wk, wk_cols, t_wk_ms, WK_STATE_COL)
ax_wt.set_xlabel("Time from Wake peak (ms)", fontsize=10)
ax_wt.set_ylabel("Cosine to Wake template", fontsize=10)
ax_wt.set_title("Wake template re-expression", fontsize=12, fontweight="bold", loc="left")

piv_pk = model_rows_by_subject("wake_template", "peak_cos")
draw_stat_inset(ax_wt, piv_pk, "Peak cos", "Peak cosine",
                lmm_model="m1b_peak_cos_wake_template")

handles = [Line2D([0], [0], color=COL[s], lw=2.5, label=LAB[s]) for s in STATES]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10, frameon=False,
           bbox_to_anchor=(0.5, 0.01))
fig.suptitle("Cortex — Cosine retention", fontsize=14, fontweight="bold")
plt.tight_layout(rect=[0, 0.06, 1, 0.96])

# Save
png_path = FIG_DIR / "fig4_cosine.png"
pdf_path = FIG_DIR / "fig4_cosine.pdf"
fig.savefig(png_path, dpi=300, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
print(f"Saved: {png_path}")
print(f"Saved: {pdf_path}")

plt.show()