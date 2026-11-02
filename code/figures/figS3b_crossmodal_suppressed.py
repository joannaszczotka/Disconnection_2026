"""
Fig S3b — if a unit is suppressed by one modality, what is it on another?

For every family x state x ORDERED modality pair (A -> B): take the units that are
PURE suppressed responders to A (inhibitory and not excitatory) and ask what fraction
of them are pure suppressed vs pure increased-firing responders to B. All six ordered
directions are kept separate, because the question is not symmetric: the units
suppressed by flash are not the same set as the units suppressed by click, so
F->C and C->F have different denominators and can differ.

Three columns, Wake / NREM / REM. Six rows per family, grouped by source modality.
Bars are hatched where the source cohort has fewer than 20 units; a family x state
with fewer than 20 units in total is dropped entirely.

Harvested 2026-10-27 from analysis/github_archive/scratch_notebooks/test.ipynb cell 6,
which was the fourth and final version of this analysis (the earlier cells there do
fold-enrichment and pooled/unordered variants and are superseded). Made self-contained
and cohort-aware in the process; the notebook version had neither.

Cohort: set by DISCO_COHORT, applied via config.select_cohort. Every panel is
    stimulus-evoked, so run with DISCO_COHORT=standard (28 animals) unless you are
    reproducing the submitted version (published, 24).

Inputs:
  data/processed/df_responders.parquet

Outputs:
  figures/figS3b_crossmodal_suppressed.png + .pdf
"""
from itertools import permutations
from pathlib import Path
import sys as _sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(REPO_ROOT / "code"))
import config as _cfg                                   # variant-aware paths
RESPONDERS_PATH = _cfg.PROCESSED / "df_responders.parquet"
FIG_DIR = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

# The region -> family mapping is defined ONCE, in the sibling figure that also uses it.
# Do not re-type it here: the audit found brainstem groupings that had silently diverged
# between copies.
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from figS3_incr_decrFR import REGION_GROUP_TO_FAMILY, FAMILY_ORDER  # noqa: E402

# ─── Constants ──────────────────────────────────────────────────────────────
STATES = ["W", "N", "R"]
STIMS = ["flash", "click", "puff"]
STATE_COLORS = {"W": "#2d2d2d", "N": "#3B82F6", "R": "#E04B59"}
STATE_LABELS = {"W": "Wake", "N": "NREM", "R": "REM"}
EXC_COLOR, INH_COLOR = "#E64B35", "#00A087"

PAIRS_ORDERED = list(permutations(STIMS, 2))
PAIR_KEY = {p: f"{p[0][0].upper()}→{p[1][0].upper()}" for p in PAIRS_ORDERED}
PAIR_LIST = ["F→C", "F→P", "C→F", "C→P", "P→F", "P→C"]
SOURCE_GROUPS = [["F→C", "F→P"], ["C→F", "C→P"], ["P→F", "P→C"]]

MIN_UNITS_CELL = 20     # drop a family x state with fewer units than this
MIN_UNITS_BAR = 20      # hatch a direction whose source cohort is smaller than this


# ─── Load ───────────────────────────────────────────────────────────────────
def load_responders():
    if not RESPONDERS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {RESPONDERS_PATH}. "
            "Run code/preprocessing/build_responder_dataframe.py first.")
    r = pd.read_parquet(RESPONDERS_PATH)
    n0 = len(r)
    r = _cfg.select_cohort(r)
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    print(f"[cohort] df_responders {n0:,} -> {len(r):,} rows "
          f"({'%d probes, %d subjects' % _cfg.cohort_counts(r)})")
    r = r[r["state"].isin(STATES) & r["stimulus"].isin(STIMS)].copy()
    r["family"] = r["region_group"].map(REGION_GROUP_TO_FAMILY)
    r = r.dropna(subset=["family"])
    for col in ("is_excitatory", "is_inhibitory"):
        r[col] = r[col].astype(bool)
    r["unit"] = (r["subject_expt_probe"].astype(str) + "|"
                 + r["cluster_ids"].astype(str))
    print(f"[responders] {len(r):,} rows  |  {r['unit'].nunique():,} unique units")
    return r


# ─── Compute ────────────────────────────────────────────────────────────────
def compute_transitions(resp):
    """One row per (family, state, ordered pair): p_inh, p_exc and the source n."""
    rows = []
    for fam in FAMILY_ORDER:
        for st in STATES:
            sl = resp[(resp["family"] == fam) & (resp["state"] == st)]
            if sl["unit"].nunique() < MIN_UNITS_CELL:
                continue
            # PURE classes: a unit that is both excited and suppressed by a stimulus
            # belongs to neither, so the two fractions below cannot double-count it.
            cls = {}
            for stim in STIMS:
                s = sl[sl["stimulus"] == stim]
                inh = set(s.loc[s["is_inhibitory"], "unit"])
                exc = set(s.loc[s["is_excitatory"], "unit"])
                cls[stim] = {"inh": inh - exc, "exc": exc - inh}
            for sa, sb in PAIRS_ORDERED:
                g = cls[sa]["inh"]
                if not g:
                    continue
                rows.append(dict(
                    family=fam, state=st, pair=PAIR_KEY[(sa, sb)],
                    p_inh=len(g & cls[sb]["inh"]) / len(g),
                    p_exc=len(g & cls[sb]["exc"]) / len(g),
                    n=len(g)))
    return pd.DataFrame(rows)


# ─── Layout ─────────────────────────────────────────────────────────────────
ROW_H, INTER_GROUP_GAP, FAM_GAP, BAR_H = 0.85, 0.45, 1.3, 0.30


def build_layout():
    y_pos, fam_centers, y = {}, {}, 0.0
    for fam in FAMILY_ORDER:
        fam_start = y
        for gi, group in enumerate(SOURCE_GROUPS):
            for pair in group:
                y_pos[(fam, pair)] = y
                y += ROW_H
            if gi < len(SOURCE_GROUPS) - 1:
                y += INTER_GROUP_GAP
        fam_centers[fam] = (fam_start + y - ROW_H) / 2
        y += FAM_GAP
    return y_pos, fam_centers, y - FAM_GAP + 0.5


# ─── Plot ───────────────────────────────────────────────────────────────────
def plot(df):
    y_pos, fam_centers, y_top = build_layout()
    xmax = df[["p_inh", "p_exc"]].max().max() * 1.30

    fig, axes = plt.subplots(1, 3, figsize=(15, 16), dpi=150, sharey=True, sharex=True)
    fig.subplots_adjust(top=0.91, bottom=0.06, left=0.19, right=0.96, wspace=0.06)

    for ax_i, st in enumerate(STATES):
        ax = axes[ax_i]
        for fi, fam in enumerate(FAMILY_ORDER):
            ys = [y_pos[(fam, p)] for p in PAIR_LIST if (fam, p) in y_pos]
            if ys and fi % 2 == 0:
                ax.axhspan(min(ys) - 0.4, max(ys) + 0.4, color="#F5F6F8", zorder=0)

        for fam in FAMILY_ORDER:
            for pair in PAIR_LIST:
                yp = y_pos.get((fam, pair))
                if yp is None:
                    continue
                r = df[(df["family"] == fam) & (df["state"] == st) & (df["pair"] == pair)]
                if r.empty:
                    continue
                p_inh, p_exc = r["p_inh"].iloc[0], r["p_exc"].iloc[0]
                n = int(r["n"].iloc[0])
                ok = n >= MIN_UNITS_BAR
                for val, off, col in ((p_inh, -BAR_H / 2 - 0.02, INH_COLOR),
                                      (p_exc, +BAR_H / 2 + 0.02, EXC_COLOR)):
                    ax.barh(yp + off, val, height=BAR_H,
                            color=col if ok else "white", edgecolor=col, lw=0.7,
                            alpha=0.92 if ok else 0.7,
                            hatch="" if ok else "////", zorder=3)
                    ax.text(val + xmax * 0.012, yp + off, f"{val*100:.0f}%",
                            va="center", fontsize=9, fontweight="bold", color=col)
                ax.text(xmax * 1.08, yp, f"n={n}", ha="right", va="center",
                        fontsize=7.5, color="#9CA3AF", fontstyle="italic")

        ax.set_xlim(0, xmax * 1.10)
        ax.set_ylim(y_top, -0.5)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax.tick_params(axis="x", labelsize=9)
        ax.set_title(STATE_LABELS[st], color=STATE_COLORS[st], fontsize=18,
                     fontweight="bold", pad=12)
        if ax_i == 0:
            yt = [y_pos[(f, p)] for f in FAMILY_ORDER for p in PAIR_LIST if (f, p) in y_pos]
            yl = [p for f in FAMILY_ORDER for p in PAIR_LIST if (f, p) in y_pos]
            ax.set_yticks(yt)
            ax.set_yticklabels(yl, fontsize=9.5, color="#374151")
            ax.tick_params(axis="y", length=0, pad=2)
            trans = ax.get_yaxis_transform()
            for fam in FAMILY_ORDER:
                ax.text(-0.30, fam_centers[fam], fam.upper(), transform=trans,
                        ha="right", va="center", fontsize=12, fontweight="bold",
                        color="#111827", clip_on=False)
        else:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", left=False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if ax_i == 1:
            ax.set_xlabel("% of units classified on stim B  "
                          "(out of units suppressed by stim A)",
                          fontsize=11, fontweight="bold", labelpad=8)

    fig.text(0.575, 0.96,
             "If a unit is suppressed by stim A, is it more likely "
             "to be suppressed or increased-firing on stim B?",
             ha="center", fontsize=13.5, fontweight="bold", color="#111827")
    fig.text(0.575, 0.935,
             "One row per ordered direction A→B  (the source modality is to the left "
             "of the arrow).",
             ha="center", fontsize=10, color="#666", style="italic")

    leg = [Patch(facecolor=INH_COLOR, alpha=0.92, label="→ suppressed on B"),
           Patch(facecolor=EXC_COLOR, alpha=0.92, label="→ increased firing on B"),
           Patch(facecolor="white", edgecolor="#888", hatch="////",
                 label=f"low n (< {MIN_UNITS_BAR})")]
    fig.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.575, 0.012),
               ncol=3, frameon=False, fontsize=10.5, columnspacing=2.5)
    return fig


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    resp = load_responders()
    df = compute_transitions(resp)
    fig = plot(df)

    png = FIG_DIR / "figS3b_crossmodal_suppressed.png"
    pdf = FIG_DIR / "figS3b_crossmodal_suppressed.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"\nSaved: {png}\nSaved: {pdf}")

    print("\n=== % suppressed-on-B given suppressed-on-A (per ordered direction) ===\n")
    summary = (df.pivot_table(index=["family", "state"], columns="pair",
                              values="p_inh") * 100)[PAIR_LIST]
    print(summary.round(0).to_string())


if __name__ == "__main__":
    main()
