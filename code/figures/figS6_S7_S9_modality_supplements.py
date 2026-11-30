"""
Figs S6, S7, S9 — the per-modality supplements assembled from the Fig 2 machinery.

Main Fig 2 stays as it is and carries CLICK. The other modalities, and the arousal
comparison, become supplements, each a two-panel figure:

    S5  Flash   A: responder % by region family (Wake / NREM / REM)
                B: change from wake, with neuron-level GLMM stars
    S6  Puff    same, for puff
    S8  All     A: change from wake pooled over modalities, with GLMM stars
                B: the same regions with "Arousal from NREM" overlaid

Panels A and B of S5/S6 and panel A of S8 are drawn by the Fig 2 functions themselves
(`make_panel_plot`, `make_change_from_wake_plot`), which take an optional target
figure/axes so nothing is re-implemented here and the supplements cannot drift from
the main figure.

Panel B of S8 is built here, from df_responders directly. It used to require reading
unified_responder_lookup.csv plus every per-probe *_perCL_avg.csv off NFS and
re-deriving the region groups, because build_responder_dataframe.py dropped the
arousal states. It no longer does: df_responders now carries "Arousal from N" and
region_group, so this is a groupby over one parquet.

Icons, the left-hand legend block and the final panel lettering in the submitted
versions are added by hand afterwards; this script produces the plots, correctly
grouped and named.

Cohort: DISCO_COHORT, via config.select_cohort (inherited from the Fig 2 module).
    Run with DISCO_COHORT=standard and DISCO_ARTIFACT=masked to match Fig 2.

Inputs:
  data/processed/df_responders.parquet
  data/r_stats/session_counts_{flash,puff,all}.csv   (from 2_responders_glmm.R)
  data/r_stats/pvalues_{flash,puff,all}_neuron.csv

Outputs:
  figures/figS6_flash_responders.{png,pdf}
  figures/figS7_puff_responders.{png,pdf}
  figures/panelsAB_all_modalities_arousal.{png,pdf}   (NOT fig S9 -- see below)
"""
from pathlib import Path
import sys as _sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(REPO_ROOT / "code"))
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as _cfg
import fig2_brainwide_responders_glmm as F2

FIG_DIR = F2.FIG_DIR

# Arousal panel
AROUSAL_STATE = "Arousal from N"
AR_COLORS = {"N": "#3B82F6", "R": "#E04B59", AROUSAL_STATE: "#F59E0B"}
AR_LABELS = {"N": "NREM", "R": "REM", AROUSAL_STATE: "Arousal from NREM"}
AR_OFFSETS = {"N": -0.18, "R": 0.0, AROUSAL_STATE: 0.18}
REG_MIN_SUBJECTS = 3


def load():
    df = pd.read_parquet(F2.DATA_PATH)
    n0 = len(df)
    df = _cfg.select_cohort(df)
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    print(f"[cohort] df_responders {n0:,} -> {len(df):,} rows "
          f"({'%d probes, %d subjects' % _cfg.cohort_counts(df)})")
    return df


# ─── S8 panel B — arousal overlay ───────────────────────────────────────────
def arousal_change_from_wake(df):
    """Per-region mean change from wake in responder %, for N, R and arousal.

    Collapsed to the neuron first (a neuron counts as a responder if it responds to
    ANY modality), then averaged over subjects, matching make_panel_plot's
    "All Modalities" pooling rather than pooling rows.
    """
    keep = ["W", "N", "R", AROUSAL_STATE]
    d = df[df["state"].astype(str).isin(keep)].copy()
    d = d[d["region_group"].isin(F2.PANEL_REGIONS)]

    neuron = (d.groupby(["subject", "subject_expt_probe", "cluster_ids",
                         "region_group", "state"], observed=True)
                .agg(is_resp=("is_responder", "any")).reset_index())
    per_subj = (neuron.groupby(["subject", "region_group", "state"], observed=True)
                      .agg(n_total=("is_resp", "size"), n_resp=("is_resp", "sum"))
                      .reset_index())
    per_subj["pct"] = 100.0 * per_subj["n_resp"] / per_subj["n_total"]

    wide = per_subj.pivot_table(index=["subject", "region_group"], columns="state",
                                values="pct", aggfunc="mean").reset_index()
    wide = wide.dropna(subset=["W"])
    for st in ["N", "R", AROUSAL_STATE]:
        if st not in wide.columns:
            wide[st] = np.nan
        wide[f"d_{st}"] = wide[st] - wide["W"]

    counts = wide.groupby("region_group").size()
    ok = set(counts[counts >= REG_MIN_SUBJECTS].index)
    wide = wide[wide["region_group"].isin(ok)]
    out = (wide.groupby("region_group")[[f"d_{s}" for s in ["N", "R", AROUSAL_STATE]]]
               .mean().reset_index())
    return out.sort_values("d_R").reset_index(drop=True)


def plot_arousal_overlay(mc, ax):
    regions = mc["region_group"].tolist()
    n = len(regions)
    ax.axhline(0, color="gray", lw=0.8, ls="--", zorder=1)
    ax.grid(True, axis="y", alpha=0.15, lw=0.5, color="gray", zorder=0)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)

    for i in range(n):
        ys = [mc.loc[i, f"d_{s}"] for s in ["N", "R", AROUSAL_STATE]]
        ys = [y for y in ys if np.isfinite(y)]
        if len(ys) >= 2:
            ax.plot([i, i], [min(ys), max(ys)], color="lightgray", lw=0.6, zorder=2)

    for st in ["N", "R", AROUSAL_STATE]:
        ax.scatter(np.arange(n) + AR_OFFSETS[st], mc[f"d_{st}"].values,
                   s=70, color=AR_COLORS[st], edgecolors="white", linewidths=0.8,
                   label=AR_LABELS[st], zorder=5)

    ax.set_xticks(range(n))
    ax.set_xticklabels(regions, rotation=45, ha="right", fontsize=9)
    ax.set_xlabel("Brain regions (most → least suppressed in REM)", fontsize=11)
    ax.set_ylabel("Change from Wake (%)", fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    print(f"  arousal overlay: {n} regions")


# ─── Composition ────────────────────────────────────────────────────────────
def _letter(fig, spec, ch):
    p = spec.get_position(fig)
    fig.text(p.x0 - 0.045, p.y1 + 0.005, ch, fontsize=22, fontweight="bold",
             va="bottom", ha="left", color="#111111")


def _state_legend(fig, spec, states, colors, labels):
    p = spec.get_position(fig)
    handles = [Line2D([], [], marker="o", ls="none", ms=8, mfc=colors[s],
                      mec="white", label=labels[s]) for s in states]
    fig.legend(handles, [labels[s] for s in states], loc="center left",
               bbox_to_anchor=(0.005, (p.y0 + p.y1) / 2), frameon=False, fontsize=10)


def build_stimulus_supplement(df, stim, label, outname):
    """S5 / S6: panel A = family grid, panel B = change from wake."""
    print(f"\n── {label} ──")
    fig = plt.figure(figsize=(14.5, 11.6))
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[6.5, 4.6], hspace=0.42,
                           left=0.095, right=0.975, top=0.955, bottom=0.085)

    sub = df[df["stimulus"] == stim]
    F2.make_panel_plot(sub, f"{label} responders", fig=fig, subplot_spec=gs[0],
                       legend=False, title=False)
    _state_legend(fig, gs[0], F2.KEEP_STATES, F2.STATE_COLORS, F2.STATE_LABELS)

    ax_b = fig.add_subplot(gs[1])
    if F2.make_change_from_wake_plot(stim, label, ax=ax_b, title=False) is None:
        ax_b.set_visible(False)

    for spec, ch in ((gs[0], "A"), (gs[1], "B")):
        _letter(fig, spec, ch)
    save(fig, outname)


def build_arousal_supplement(df, outname):
    """S8: panel A = pooled change from wake, panel B = arousal overlay."""
    print("\n── All modalities + arousal ──")
    fig = plt.figure(figsize=(14.5, 9.6))
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1, 1], hspace=0.55,
                           left=0.075, right=0.975, top=0.95, bottom=0.115)

    ax_a = fig.add_subplot(gs[0])
    if F2.make_change_from_wake_plot("all", "All modalities", ax=ax_a,
                                     title=False) is None:
        ax_a.set_visible(False)

    ax_b = fig.add_subplot(gs[1])
    plot_arousal_overlay(arousal_change_from_wake(df), ax_b)

    for spec, ch in ((gs[0], "A"), (gs[1], "B")):
        _letter(fig, spec, ch)
    save(fig, outname)


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    print(f"✓ Saved: {FIG_DIR / name}.png (+ .pdf)")


def main():
    F2.setup_style()
    df = load()
    build_stimulus_supplement(df, "flash", "Flash", "figS6_flash_responders")
    build_stimulus_supplement(df, "puff", "Puff", "figS7_puff_responders")
    # NOT NAMED figS9 ANY MORE (2026-11-30). Since 2026-11-27 fig S9 is the seven-panel
    # figS9_arousal_inclusion.py, which imports this module and calls the function above
    # to draw its panels A and B. This standalone render is the same two panels on their
    # own; it is kept because it is cheap and occasionally useful, but a file called
    # figS9_* sitting beside the real one is a trap when pulling figures into the
    # supplement, so it no longer carries that prefix.
    build_arousal_supplement(df, "panelsAB_all_modalities_arousal")


if __name__ == "__main__":
    main()
