"""
Fig S18 — subcortical cosine retention: thalamus (pooled) and brainstem.

Two rows x two columns:
    A  within-state template  — cosine of each trial's population vector to that
       state's own template, peak-aligned. Inset: per-animal half-life (t1/2),
       the time for the cosine to fall to half its peak.
    B  wake template          — the same populations scored against the WAKE
       template, aligned on the wake peak. Inset: per-animal peak cosine.
    Insets: paired per-animal dots, mean +- SEM, Wilcoxon W-vs-N and W-vs-R.

Harvested 2026-10-27 from manuscript/FIGURES/Fig5S_SUBCX_COS.ipynb (cell 4,
"Nature style v2", written 2026-04-01), which lived outside this repo and read
/Volumes/npx_nfs/... directly, so it could not follow DISCO_ARTIFACT and predated
both the artifact masking and the revision cohort. Its pooled-subcortex figure is
dropped here; only the per-family figure was used in the manuscript.

ARTIFACT: the inputs exist ONLY in the masked tree -- there is no
    cosine_*_subcort under data/processed/cosine_curves/. Run with
    DISCO_ARTIFACT=masked or this raises. That is deliberate: the April version of
    this figure showed the solenoid turn-off transient as a bump at ~200 ms in
    both panels, which is exactly what the mask removes.

COHORT: these curves are the full 31-animal superset INCLUDING the FAST_ISI
    animals, so select_cohort here is a real filter, not a no-op as it is for the
    df_responders figures. Run with DISCO_COHORT=standard. The stimulus guard
    below is independent of it on purpose, so neither silently depends on the other.

Inputs:
  data/processed/<artifact>/cosine_curves/cosine_hybrid_subcort/{cosine_curves,time_grid}.csv
  data/processed/<artifact>/cosine_curves/cosine_wake_template_subcort/{cosine_curves,time_grid}.csv

Outputs:
  figures/<artifact>/figS18_subcortical_cosine.{png,pdf}
"""
from pathlib import Path
import sys as _sys

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(REPO_ROOT / "code"))
import config as _cfg

CURVES_DIR = _cfg.PROCESSED / "cosine_curves"
FIG_DIR = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"],
    "font.size": 14, "axes.linewidth": 1.0, "figure.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "xtick.major.size": 6, "ytick.major.size": 6,
    "xtick.labelsize": 13, "ytick.labelsize": 13,
    "axes.labelsize": 15, "axes.titlesize": 16,
})

STATES = ["W", "N", "R"]
COL = {"W": "#2d2d2d", "N": "#3a7ebf", "R": "#c44e52"}
LAB = {"W": "Wake", "N": "NREM", "R": "REM"}
STIMS = ["flash", "click", "puff"]          # never fast_isi_click / omission
FAMILIES = ["Thal_pooled", "BS"]
FAM_LABEL = {"Thal_pooled": "Thalamus", "BS": "Brainstem"}


# Inset stars come from the LMM, NOT from the Wilcoxon below. code/analysis/
# 10_subcx_cos_lmm.R fits one model per inset on the same cohort and stimuli as this
# figure and writes lmm_contrasts_subcort.csv; fig4_cosine.py does the same for cortex.
# The Wilcoxon is kept only for the descriptive block printed at the end -- it is a
# per-animal test on ~22-26 animals, while the LMM is fit per probe x region, so the
# two will not always agree (brainstem W-vs-N: Wilcoxon p=0.074, LMM p=0.022).
LMM_CONTRASTS = _cfg.R_STATS / "cosine" / "lmm_contrasts_subcort.csv"
LMM_MODEL = {
    ("Thal_pooled", "tau"): "m2_tau_within_state_thal",
    ("BS", "tau"): "m2_tau_within_state_bs",
    ("Thal_pooled", "peak"): "m1b_peak_cos_wake_template_thal",
    ("BS", "peak"): "m1b_peak_cos_wake_template_bs",
}


def star(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def load_lmm_stars():
    """{(model, 'W - N'): star}. Empty dict if the R output is missing."""
    if not LMM_CONTRASTS.exists():
        print(f"  WARNING: {LMM_CONTRASTS} missing -- insets fall back to Wilcoxon.\n"
              f"  Regenerate with: DISCO_ARTIFACT={_cfg.ARTIFACT} "
              f"Rscript code/analysis/10_subcx_cos_lmm.R")
        return {}
    d = pd.read_csv(LMM_CONTRASTS)
    return {(r["model"], str(r["contrast"]).strip()): str(r["star"])
            for _, r in d.iterrows()}


def load(subdir):
    d = CURVES_DIR / subdir
    if not d.exists():
        raise FileNotFoundError(
            f"Missing {d}.\nThe subcortical cosine products exist only under "
            f"DISCO_ARTIFACT=masked; re-run with that set.")
    cur = pd.read_csv(d / "cosine_curves.csv")
    t_ms = pd.read_csv(d / "time_grid.csv")["time_s"].values * 1000
    cols = sorted([c for c in cur.columns if c.startswith("cos_")],
                  key=lambda c: int(c.split("_")[1]))
    n0 = len(cur)
    cur = _cfg.select_cohort(cur)
    cur = cur[cur["stimulus"].astype(str).isin(STIMS)]
    cur["subject"] = cur["subject_expt_probe"].str.split("_discoflow").str[0]
    cur["family_plot"] = cur["family"].replace({"Thal_FO": "Thal_pooled",
                                                "Thal_HO": "Thal_pooled"})
    print(f"  {subdir}: {n0:,} -> {len(cur):,} rows "
          f"({'%d probes, %d subjects' % _cfg.cohort_counts(cur)})")
    return cur, t_ms, cols


def time_to_half_peak(t_ms, y):
    """Time from the peak until the curve first falls to half its peak value."""
    pi = int(np.argmax(y))
    peak = y[pi]
    if peak <= 0:
        return np.nan, pi
    post = y[pi:]
    below = np.where(post <= peak / 2.0)[0]
    if len(below) == 0:
        return np.nan, pi
    fb = below[0]
    if fb == 0:
        return 0.0, pi
    t_post = t_ms[pi:]
    ya, yb = post[fb - 1], post[fb]
    ta, tb = t_post[fb - 1], t_post[fb]
    t_cross = ta if ya == yb else ta + (ya - peak / 2.0) / (ya - yb) * (tb - ta)
    return float(t_cross - t_ms[pi]), pi


def draw_stat_inset(ax_parent, piv, ylabel, title, lmm_key=None, lmm=None):
    ax_in = inset_axes(ax_parent, width="36%", height="46%", loc="upper right",
                       bbox_to_anchor=(0.0, 0.0, 0.97, 0.97),
                       bbox_transform=ax_parent.transAxes)
    for s1, s2 in [("W", "N"), ("W", "R")]:
        if s1 in piv and s2 in piv:
            for _, row in piv[[s1, s2]].dropna().iterrows():
                ax_in.plot([STATES.index(s1), STATES.index(s2)], [row[s1], row[s2]],
                           color="#d8d8d8", lw=0.5, zorder=1)
    for si, st in enumerate(STATES):
        vals = piv[st].dropna().values if st in piv else np.array([])
        if len(vals) < 2:
            continue
        jit = np.random.default_rng(si + 7).uniform(-0.1, 0.1, len(vals))
        ax_in.scatter(np.full(len(vals), si) + jit, vals, c=COL[st], s=26, alpha=0.55,
                      edgecolors="white", linewidths=0.4, zorder=3)
        ax_in.errorbar(si, np.mean(vals), yerr=np.std(vals, ddof=1) / np.sqrt(len(vals)),
                       fmt="o", color=COL[st], markersize=9, capsize=3.5, zorder=5,
                       markeredgecolor="white", markeredgewidth=0.5, lw=1.2)
    y_top = piv.max().max() * 1.08 if piv.max().max() > 0 else 1
    y_high = y_top
    for pi_, (s1, s2) in enumerate([("W", "N"), ("W", "R")]):
        if s1 in piv and s2 in piv:
            paired = piv[[s1, s2]].dropna()
            lab = (lmm or {}).get((lmm_key, f"{s1} - {s2}")) if lmm_key else None
            if lab is None and len(paired) >= 5:
                _, pv = wilcoxon(paired[s1], paired[s2])
                lab = star(pv)
            if lab is not None:
                y = y_top + pi_ * (y_top * 0.13)
                ax_in.plot([STATES.index(s1), STATES.index(s2)], [y, y], "k-", lw=0.6)
                ax_in.text((STATES.index(s1) + STATES.index(s2)) / 2, y + y_top * 0.02,
                           lab, ha="center", fontsize=11, fontweight="bold")
                y_high = max(y_high, y)
    # Brackets and stars are text/line artists, which do NOT expand the autoscaled
    # limits -- without this the top bracket runs into the inset title.
    y_lo = piv.min().min()
    y_lo = min(0.0, y_lo) if np.isfinite(y_lo) else 0.0
    ax_in.set_ylim(y_lo - 0.02 * y_top, y_high + 0.22 * y_top)
    ax_in.set_xticks(range(3))
    ax_in.set_xticklabels([LAB[s][0] for s in STATES], fontsize=11)
    ax_in.set_ylabel(ylabel, fontsize=11, fontweight="bold")
    if title:
        ax_in.set_title(title, fontsize=12, fontweight="bold", pad=7)
    ax_in.tick_params(labelsize=10, width=0.6, length=3.5)
    for sp in ("top", "right"):
        ax_in.spines[sp].set_visible(False)
    for sp in ax_in.spines.values():
        sp.set_edgecolor("#666"); sp.set_linewidth(0.6)
    return ax_in


def per_subject(cur, cols, t_ms, fam, state_col, metric):
    rows = []
    sel = cur[cur["family_plot"] == fam]
    for (subj, st), grp in sel.groupby(["subject", state_col]):
        m = np.nanmean(grp[cols].values, axis=0)
        v = time_to_half_peak(t_ms, m)[0] if metric == "tau" else float(np.nanmax(m))
        rows.append(dict(subject=subj, state=st, value=v))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).pivot(index="subject", columns="state", values="value")


def main():
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    lmm = load_lmm_stars()
    print(f"  LMM stars: {len(lmm)} contrasts from {LMM_CONTRASTS.name}")
    cos_w, t_ms, cols_w = load("cosine_hybrid_subcort")
    cos_k, t_k, cols_k = load("cosine_wake_template_subcort")
    k_state = "measure_state" if "measure_state" in cos_k.columns else "state"

    fams = [f for f in FAMILIES if f in set(cos_w["family_plot"])]
    fig, axes = plt.subplots(2, len(fams), figsize=(7 * len(fams), 12))
    if len(fams) == 1:
        axes = axes[:, np.newaxis]
    fig.subplots_adjust(bottom=0.10, hspace=0.32, wspace=0.32)

    for fi, fam in enumerate(fams):
        # ── row A: within-state template ──
        ax = axes[0, fi]
        for st in STATES:
            sub = cos_w[(cos_w["state"] == st) & (cos_w["family_plot"] == fam)]
            if sub.empty:
                continue
            v = sub[cols_w].values
            m = np.nanmean(v, axis=0)
            sem = np.nanstd(v, axis=0, ddof=1) / np.sqrt(
                np.sum(np.isfinite(v), axis=0).clip(1))
            ax.fill_between(t_ms, m - sem, m + sem, color=COL[st], alpha=0.1)
            ax.plot(t_ms, m, color=COL[st], lw=2.8)
            hl, pk = time_to_half_peak(t_ms, m)
            if not np.isnan(hl):
                t_half = t_ms[pk] + hl
                ax.plot(t_half, m[np.argmin(np.abs(t_ms - t_half))], "v", color=COL[st],
                        markersize=9, markeredgecolor="white", markeredgewidth=0.7,
                        zorder=5)
        ax.axvline(0, color="k", ls="--", lw=0.7, alpha=0.3)
        ax.axhline(0, color="k", lw=0.4, alpha=0.15)
        ax.set_xlim(-50, 400)
        ax.set_xlabel("Time from peak (ms)")
        ax.set_title(f"{FAM_LABEL[fam]}   Within-state template", fontweight="bold")
        if fi == 0:
            ax.set_ylabel("Cosine similarity")
        piv = per_subject(cos_w, cols_w, t_ms, fam, "state", "tau")
        if not piv.empty:
            draw_stat_inset(ax, piv, "t½ (ms)", "Half-life",
                            lmm_key=LMM_MODEL[(fam, "tau")], lmm=lmm)

        # ── row B: wake template ──
        ax = axes[1, fi]
        for st in STATES:
            sub = cos_k[(cos_k[k_state] == st) & (cos_k["family_plot"] == fam)]
            if sub.empty:
                continue
            v = sub[cols_k].values
            m = np.nanmean(v, axis=0)
            sem = np.nanstd(v, axis=0, ddof=1) / np.sqrt(
                np.sum(np.isfinite(v), axis=0).clip(1))
            ax.fill_between(t_k, m - sem, m + sem, color=COL[st], alpha=0.1)
            ax.plot(t_k, m, color=COL[st], lw=2.8)
        ax.axvline(0, color="k", ls="--", lw=0.7, alpha=0.3)
        ax.axhline(0, color="k", lw=0.4, alpha=0.15)
        ax.set_xlim(-50, 400)
        ax.set_xlabel("Time from Wake peak (ms)")
        ax.set_title(f"{FAM_LABEL[fam]}   Wake-template", fontweight="bold")
        if fi == 0:
            ax.set_ylabel("Cosine to Wake template")
        piv = per_subject(cos_k, cols_k, t_k, fam, k_state, "peak")
        if not piv.empty:
            draw_stat_inset(ax, piv, "Peak cos", "Peak cosine",
                            lmm_key=LMM_MODEL[(fam, "peak")], lmm=lmm)

    for row, letter in ((0, "A"), (1, "B")):
        p = axes[row, 0].get_position()
        fig.text(p.x0 - 0.055, p.y1 + 0.015, letter, fontsize=24, fontweight="bold")

    handles = [Line2D([0], [0], color=COL[s], lw=3.5, label=LAB[s]) for s in STATES]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=14, frameon=False,
               bbox_to_anchor=(0.5, 0.005))

    png = FIG_DIR / "figS18_subcortical_cosine.png"
    pdf = FIG_DIR / "figS18_subcortical_cosine.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {png}\nSaved: {pdf}")

    # ── stats to stdout, for the legend ──
    for fam in fams:
        print(f"\n══ {FAM_LABEL[fam].upper()} ══")
        for cur, cols, t, sc, metric, name, unit in (
                (cos_w, cols_w, t_ms, "state", "tau", "Half-life", " ms"),
                (cos_k, cols_k, t_k, k_state, "peak", "Peak cosine (wake tmpl)", "")):
            piv = per_subject(cur, cols, t, fam, sc, metric)
            if piv.empty:
                continue
            print(f"  {name}:")
            for st in STATES:
                v = piv[st].dropna() if st in piv else pd.Series(dtype=float)
                if len(v):
                    print(f"    {LAB[st]:>5}: {v.mean():.3f} ± "
                          f"{v.std(ddof=1)/len(v)**0.5:.3f}{unit} (n={len(v)})")
            for s1, s2 in [("W", "N"), ("W", "R"), ("N", "R")]:
                if s1 in piv and s2 in piv:
                    pr = piv[[s1, s2]].dropna()
                    if len(pr) >= 5:
                        _, pv = wilcoxon(pr[s1], pr[s2])
                        print(f"    {LAB[s1]} vs {LAB[s2]}: "
                              f"Δ={pr[s1].mean()-pr[s2].mean():+.3f}{unit}, "
                              f"p={pv:.3g} {star(pv)}")


if __name__ == "__main__":
    main()
