"""
Figure 4 (population classes panel): violin plots of cortical population-class
fractions across vigilance states.

2 rows × 4 columns:
    Rows:    bs1sd (primary threshold) and p95 (robustness check)
    Columns: early-only, persistor, ongoer, newcomer

Each panel shows:
    - Probe-level violins (filled by state color)
    - Probe-level dots (small, transparent)
    - Subject-level dots (larger, opaque) — independent observations
    - Subject mean ± SEM crosshair
    - Pairwise W/N/R significance brackets from the slope-corrected R GLMM
      (same statistics as Table S7)

Inputs:
    data/r_stats/popclass/popclass_data.csv                  (probe-level violins)
    data/r_stats/popclass/popclass_glmm_contrasts_slope.csv  (stars, from 8_unit_classes_glmm.R)

Outputs:
    figures/fig4_popclass.png
    figures/fig4_popclass.pdf
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
R_DIR = _cfg.R_STATS / "popclass"
DATA_PATH = R_DIR / "popclass_data.csv"
CONTRASTS_PATH = R_DIR / "popclass_glmm_contrasts_slope.csv"

FIG_DIR = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ─── Config ─────────────────────────────────────────────────────────────────
STATES = ["W", "N", "R"]
COL = {"W": "#2d2d2d", "N": "#3a7ebf", "R": "#c44e52"}
COL_FILL = {"W": "#c8c8c8", "N": "#a8cce0", "R": "#e8a8a8"}
LAB = {"W": "Wake", "N": "NREM", "R": "REM"}

THRESHOLDS = ["bs1sd", "p95"]
THR_LABEL = {"bs1sd": "Baseline + 1 SD", "p95": "95th percentile"}

METRICS = [
    ("early_only", "Responder early-only"),
    ("persister",  "Responder persisting"),
    ("ongoer",     "Ongoer"),
    ("newcomer",   "Newcomer"),
]


def setup_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "axes.linewidth": 0.5,
        "figure.dpi": 400,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })


# ─── Stat lookup ────────────────────────────────────────────────────────────
def make_star_lookup(contrasts_df):
    """Pre-build a lookup: (class, threshold, contrast) -> (star, p).

    Reads the slope-corrected GLMM contrasts (8_unit_classes_glmm.R), which
    carry `class`, `threshold`, `contrast`, `p.value`, and `sig` columns — one
    row per pairwise state contrast per (class, threshold). This matches the
    statistics reported in Table S7.
    """
    out = {}
    for _, row in contrasts_df.iterrows():
        metric_base = str(row["class"]).strip()
        thr = str(row["threshold"]).strip()
        contrast = str(row["contrast"]).strip()
        star = str(row["sig"]).strip()
        p = float(row["p.value"])
        out[(metric_base, thr, contrast)] = (star, p)
    return out


def get_star(lookup, metric_base, s1, s2, threshold):
    forward = lookup.get((metric_base, threshold, f"{s1} - {s2}"))
    if forward:
        return forward
    backward = lookup.get((metric_base, threshold, f"{s2} - {s1}"))
    if backward:
        return backward
    return ("?", np.nan)


# ─── Data accessors ─────────────────────────────────────────────────────────
def get_probe_values(pop, metric_base, thr):
    metric_name = f"{metric_base}_{thr}"
    return pop[pop["metric"] == metric_name].copy()


def get_subject_means(pop, metric_base, thr):
    metric_name = f"{metric_base}_{thr}"
    sub = pop[pop["metric"] == metric_name].copy()
    agg = sub.groupby(["subject", "state"])["value_mean"].mean().reset_index()
    return agg.pivot(index="subject", columns="state", values="value_mean")


# ─── Drawing ────────────────────────────────────────────────────────────────
def draw_panel(ax, pop, lookup, metric_base, metric_label, thr, show_ylabel):
    probe_df = get_probe_values(pop, metric_base, thr)
    subj_piv = get_subject_means(pop, metric_base, thr)

    # Violins per state
    violin_data = [
        probe_df[probe_df["state"] == st]["value_mean"].dropna().values
        for st in STATES
    ]

    parts = ax.violinplot(
        violin_data, positions=list(range(3)),
        showmeans=False, showmedians=False, showextrema=False, widths=0.7,
    )
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(COL_FILL[STATES[i]])
        pc.set_edgecolor(COL[STATES[i]])
        pc.set_linewidth(0.8)
        pc.set_alpha(0.4)

    # Probe-level dots (small, transparent)
    for si, st in enumerate(STATES):
        vals = probe_df[probe_df["state"] == st]["value_mean"].dropna().values
        if len(vals) < 2:
            continue
        seed = si + (hash(metric_base) % 100) + (hash(thr) % 50)
        jit = np.random.default_rng(seed).uniform(-0.15, 0.15, len(vals))
        ax.scatter(
            np.full(len(vals), si) + jit, vals,
            c=COL[st], s=8, alpha=0.25,
            edgecolors="none", zorder=2,
        )

    # Subject-level dots (larger, opaque) + mean ± SEM crosshair
    for si, st in enumerate(STATES):
        if st not in subj_piv:
            continue
        subj_vals = subj_piv[st].dropna().values
        if len(subj_vals) < 2:
            continue
        seed = si + 77 + (hash(metric_base) % 50)
        jit = np.random.default_rng(seed).uniform(-0.10, 0.10, len(subj_vals))
        ax.scatter(
            np.full(len(subj_vals), si) + jit, subj_vals,
            c=COL[st], s=28, alpha=0.6,
            edgecolors="white", linewidths=0.4, zorder=4,
        )

        mean_val = float(np.mean(subj_vals))
        sem_val = float(np.std(subj_vals, ddof=1) / np.sqrt(len(subj_vals)))
        ax.errorbar(
            si, mean_val, yerr=sem_val,
            fmt="+", color="k", markersize=11, markeredgewidth=1.8,
            capsize=4, capthick=1.2, lw=1.2, zorder=6,
        )
        ax.hlines(mean_val, si - 0.22, si + 0.22, colors="k", lw=1.2, zorder=5)

    # Significance brackets
    nonempty = [v for v in violin_data if len(v) > 0]
    if nonempty:
        y_max = float(max(v.max() for v in nonempty))
        y_top = y_max * 1.08
        bracket_i = 0
        for s1, s2 in [("W", "N"), ("W", "R"), ("N", "R")]:
            star, _p = get_star(lookup, metric_base, s1, s2, thr)
            if star in {"n.s.", "?"}:
                continue
            y = y_top + bracket_i * (y_max * 0.10)
            x1, x2 = STATES.index(s1), STATES.index(s2)
            ax.plot([x1, x2], [y, y], "k-", lw=0.6)
            ax.text((x1 + x2) / 2, y + y_max * 0.015,
                    star, ha="center", fontsize=10, fontweight="bold")
            bracket_i += 1

    ax.set_xticks(range(3))
    ax.set_xticklabels([LAB[s] for s in STATES], fontsize=11)
    ax.set_title(metric_label, fontsize=13, fontweight="bold")
    if show_ylabel:
        ax.set_ylabel("Fraction", fontsize=12)
    ax.set_xlim(-0.5, 2.5)


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    setup_style()

    if not DATA_PATH.exists():
        raise RuntimeError(f"Data not found: {DATA_PATH}\n"
                           f"Run build_popclass_for_r.py first.")
    if not CONTRASTS_PATH.exists():
        raise RuntimeError(f"Contrasts not found: {CONTRASTS_PATH}\n"
                           f"Run 8_unit_classes_glmm.R first.")

    pop = pd.read_csv(DATA_PATH)
    # Cohort is a READ-TIME filter (config.select_cohort / DISCO_COHORT); without it
    # the figure's n is whatever the staged input last held.
    _n0 = len(pop)
    pop = _cfg.select_cohort_by(pop, "subject", "experiment")
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    print(f"[cohort] popclass_data {_n0:,} -> {len(pop):,} rows")
    contrasts = pd.read_csv(CONTRASTS_PATH)
    print(f"Pop data:  {len(pop)} rows")
    print(f"Contrasts: {len(contrasts)} rows, "
          f"{contrasts['class'].nunique()} classes")

    lookup = make_star_lookup(contrasts)

    fig, axes = plt.subplots(
        len(THRESHOLDS), len(METRICS),
        figsize=(4.2 * len(METRICS), 5.5 * len(THRESHOLDS)),
        squeeze=False,
    )

    for ri, thr in enumerate(THRESHOLDS):
        for ci, (met_base, met_label) in enumerate(METRICS):
            ax = axes[ri, ci]
            draw_panel(ax, pop, lookup, met_base, met_label, thr,
                       show_ylabel=(ci == 0))

            # Row label on left
            if ci == 0:
                ax.annotate(
                    THR_LABEL[thr], xy=(-0.35, 0.5),
                    xycoords="axes fraction", fontsize=12,
                    fontweight="bold", rotation=90,
                    va="center", ha="center", color="#555",
                )

        # Column titles only on top row
        if ri > 0:
            for ci in range(len(METRICS)):
                axes[ri, ci].set_title("")

    fig.suptitle("Population response classes — cortex",
                 fontsize=15, fontweight="bold")
    plt.tight_layout(rect=[0.03, 0.0, 1.0, 0.96])

    out_png = FIG_DIR / "fig4_popclass.png"
    out_pdf = FIG_DIR / "fig4_popclass.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"\nSaved: {out_png}")
    print(f"Saved: {out_pdf}")
    plt.show()

    # Print summary
    print("\n── R LMM stats summary ──")
    for thr in THRESHOLDS:
        print(f"\n{thr}:")
        for met_base, met_label in METRICS:
            print(f"  {met_label}:")
            for s1, s2 in [("W", "N"), ("W", "R"), ("N", "R")]:
                star, p = get_star(lookup, met_base, s1, s2, thr)
                print(f"    {s1} vs {s2}: p={p:.3g} {star}")


if __name__ == "__main__":
    main()