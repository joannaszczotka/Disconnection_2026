# %% ═══════════════════ CONTROL — is the OFF result detector-invariant? ════════
"""
Robustness control: does the OFF-period stratification depend on how OFFs are detected?

`has_truncating_off` is the stratification variable behind figS18b, figS19 and
11_OFF_class_BH_slope_lmm.R. If that label is an artefact of one detector's operating
point, every claim conditioned on it is too. This script runs the same trials through the
three detectors implemented in preprocessing/build_off_strata.py and asks whether the
conclusions move.

The three (see that script's docstring for the full definitions):

  quantile_pertrial  original. Threshold from THAT trial's own baseline -- so the
                     threshold tracks baseline depth and the criterion tightens exactly
                     where real OFFs are most likely. Kept to reproduce historical numbers.
  quantile_fixed     same statistic, one threshold per (probe, state). Default.
  oo_threshold       on_off_detection's `threshold` (Chen et al. 2009) on the pooled unit
                     train -- a genuinely unit-based detector from a different lab's
                     package, used read-only.

Reads the three per_trial.csv that build_off_strata.py writes, one per detector. It does
NOT re-detect: run the producer three times first (DISCO_OFF_DETECTOR=<name>), which is
what the defaults below point at.

Outputs
    data/r_stats/off_detector_comparison/yield_by_state.csv
    data/r_stats/off_detector_comparison/concordance.csv
    data/r_stats/off_detector_comparison/baseline_depth_bias.csv
    figures/ctrl_off_detector_comparison.{png,pdf}

Run: python code/controls/compare_off_detectors.py
"""
from __future__ import annotations

import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

# -- Paths ----------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code"))
import config as _cfg                                          # variant-aware paths

FIG_DIR = _cfg.FIG_DIR
OUT_DIR = _cfg.R_STATS / "off_detector_comparison"

PSTH_DIR = Path(os.environ.get(
    "DISCO_PSTH_DIR", "/Volumes/npx_nfs/shared_s3/disco-per-cl/psths"))

DETECTORS = ["quantile_pertrial", "quantile_fixed", "oo_threshold"]
DET_LABEL = {"quantile_pertrial": "quantile\nper-trial",
             "quantile_fixed":    "quantile\nfixed",
             "oo_threshold":      "on_off_detection\nthreshold"}
DET_COLOR = {"quantile_pertrial": "#c0392b",
             "quantile_fixed":    "#2c6fbb",
             "oo_threshold":      "#27926b"}

KEY_COLS = ["subject_expt_probe", "region", "stimulus", "state", "trial_idx"]

# -- Style ----------------------------------------------------------------
mpl.rcParams.update({
    "font.family":        "Arial",
    "mathtext.fontset":   "custom",     # else mathtext silently embeds DejaVu in the PDF
    "mathtext.rm":        "Arial",
    "mathtext.it":        "Arial:italic",
    "mathtext.bf":        "Arial:bold",
    "font.size":          11,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.linewidth":     0.9,
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "pdf.fonttype":       42,
    "ps.fonttype":        42,
})


# -- Load -----------------------------------------------------------------
def _path_for(det):
    return Path(os.environ.get(f"DISCO_OFF_OUT_{det.upper()}",
                               PSTH_DIR / f"off_truncation_aligned__{det}")) / "per_trial.csv"


def load_all():
    """Load the three per-trial tables, cohort-filtered, restricted to shared states."""
    frames = {}
    for det in DETECTORS:
        p = _path_for(det)
        if not p.exists():
            raise SystemExit(
                f"missing {p}\nRun: DISCO_OFF_DETECTOR={det} python "
                f"code/preprocessing/build_off_strata.py")
        df = pd.read_csv(p)
        df = _cfg.select_cohort(df)
        df = _cfg.relabel_stimuli(df)
        df["has_truncating_off"] = df["has_truncating_off"].astype(bool)
        frames[det] = df
        print(f"  {det:>18}: {len(df):>7,} trials | {df.subject.nunique()} animals "
              f"| states {sorted(df.state.unique())}")

    shared = set.intersection(*(set(d.state.unique()) for d in frames.values()))
    order = [s for s in ["W", "N", "R", "D", "Arousal from N", "Arousal from R"]
             if s in shared]
    dropped = {s for d in frames.values() for s in d.state.unique()} - shared
    if dropped:
        print(f"\n  ! states not present in every detector run, excluded: {sorted(dropped)}")
        print(f"    (rebuild the others with the current STATES list to include them)")
    return {k: v[v.state.isin(order)].copy() for k, v in frames.items()}, order


def joined(frames, states):
    """One row per trial, one has_truncating_off column per detector."""
    out = None
    for det, df in frames.items():
        cols = KEY_COLS + ["has_truncating_off", "n_offs_total",
                           "first_off_onset_ms", "base_af"]
        sub = df[cols].rename(columns={
            "has_truncating_off": f"off__{det}",
            "n_offs_total":       f"n__{det}",
            "first_off_onset_ms": f"onset__{det}",
            "base_af":            f"baf__{det}"})
        out = sub if out is None else out.merge(sub, on=KEY_COLS, how="inner")
    print(f"\n  paired on all three detectors: {len(out):,} trials")
    return out


# -- Analyses -------------------------------------------------------------
def yield_by_state(frames, states):
    rows = []
    for det, df in frames.items():
        for st in states:
            d = df[df.state == st]
            if not len(d):
                continue
            on = d[d.has_truncating_off]
            rows.append(dict(
                detector=det, state=st, n_trials=len(d),
                pct_truncating_off=100 * d.has_truncating_off.mean(),
                mean_n_offs=d.n_offs_total.mean(),
                median_first_onset_ms=on.first_off_onset_ms.median() if len(on) else np.nan))
    return pd.DataFrame(rows)


def _kappa(a, b):
    """Cohen's kappa for two boolean labellings of the same trials."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan, po


def concordance(J, states):
    rows = []
    for st in states + ["ALL"]:
        d = J if st == "ALL" else J[J.state == st]
        if len(d) < 10:
            continue
        for x, y in combinations(DETECTORS, 2):
            k, po = _kappa(d[f"off__{x}"], d[f"off__{y}"])
            rows.append(dict(state=st, det_a=x, det_b=y, n=len(d),
                             agreement=po, kappa=k,
                             pct_off_a=100 * d[f"off__{x}"].mean(),
                             pct_off_b=100 * d[f"off__{y}"].mean()))
    return pd.DataFrame(rows)


def baseline_depth_bias(frames, state="N", nq=4):
    """The diagnostic that motivated quantile_fixed.

    Within each (probe, state), rank trials by baseline active fraction and bin into
    quartiles. A detector whose threshold tracks the trial's own baseline will call FEWER
    OFFs in the DEEPEST-baseline trials -- backwards, since those are the trials most
    likely to contain a real OFF. A baseline-independent detector should be flat, or
    rise slightly with depth.
    """
    rows = []
    for det, df in frames.items():
        d = df[(df.state == state) & df.base_af.notna()].copy()
        if not len(d):
            continue
        d["q"] = (d.groupby("subject_expt_probe")["base_af"]
                    .transform(lambda s: pd.qcut(s.rank(method="first"), nq,
                                                 labels=False, duplicates="drop")))
        for q, g in d.dropna(subset=["q"]).groupby("q"):
            rows.append(dict(detector=det, state=state, baseline_quartile=int(q) + 1,
                             n_trials=len(g), mean_base_af=g.base_af.mean(),
                             pct_truncating_off=100 * g.has_truncating_off.mean()))
    out = pd.DataFrame(rows)
    # quartile 1 = lowest base_af (fewest units active) = DEEPEST NREM;
    # quartile nq = highest base_af = lightest.
    return out


# -- Figure ---------------------------------------------------------------
def build_figure(Y, C, B, states, frames):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    a, b, c, d = axes

    # (a) OFF prevalence by state
    w = 0.26
    xs = np.arange(len(states))
    for i, det in enumerate(DETECTORS):
        v = [Y[(Y.detector == det) & (Y.state == s)].pct_truncating_off.squeeze()
             if len(Y[(Y.detector == det) & (Y.state == s)]) else np.nan for s in states]
        a.bar(xs + (i - 1) * w, v, w, color=DET_COLOR[det],
              label=DET_LABEL[det].replace("\n", " "), edgecolor="none")
    a.set_xticks(xs); a.set_xticklabels(states)
    a.set_ylabel("trials with a truncating OFF (%)")
    a.set_title("a  Prevalence by state", loc="left", fontweight="bold")
    a.legend(frameon=False, fontsize=8.5)

    # (b) baseline-depth bias
    for det in DETECTORS:
        g = B[B.detector == det].sort_values("baseline_quartile")
        if not len(g):
            continue
        b.plot(g.baseline_quartile, g.pct_truncating_off, "o-", color=DET_COLOR[det],
               lw=2, ms=6, label=DET_LABEL[det].replace("\n", " "))
    b.set_xticks(sorted(B.baseline_quartile.unique()))
    b.set_xlabel("baseline active-fraction quartile\n(1 = deepest NREM, 4 = lightest)")
    b.set_ylabel("trials called OFF (%)")
    b.set_title("b  Baseline-depth bias (NREM)", loc="left", fontweight="bold")
    b.legend(frameon=False, fontsize=8.5)

    # (c) pairwise kappa in NREM
    Cn = C[C.state == "N"]
    labs = [d.replace("\n", " ") for d in DET_LABEL.values()]
    M = np.full((3, 3), np.nan)
    for _, r in Cn.iterrows():
        i, j = DETECTORS.index(r.det_a), DETECTORS.index(r.det_b)
        M[i, j] = M[j, i] = r.kappa
    np.fill_diagonal(M, 1.0)
    im = c.imshow(M, cmap="viridis", vmin=0, vmax=1)
    c.set_xticks(range(3)); c.set_xticklabels(DET_LABEL.values(), fontsize=8)
    c.set_yticks(range(3)); c.set_yticklabels(DET_LABEL.values(), fontsize=8)
    for i in range(3):
        for j in range(3):
            if np.isfinite(M[i, j]):
                c.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                       color="w" if M[i, j] < .6 else "k", fontsize=10)
    c.set_title("c  Label concordance, $\\kappa$ (NREM)", loc="left", fontweight="bold")
    c.spines[:].set_visible(False)
    fig.colorbar(im, ax=c, fraction=0.046, pad=0.04)

    # (d) first-OFF onset -- full distribution, not just the median: do the detectors
    #     agree about WHEN the OFF starts, given that they agree it happened?
    for det in DETECTORS:
        v = frames[det]
        v = v[(v.state == "N") & v.has_truncating_off & v.first_off_onset_ms.notna()]
        x = np.sort(v.first_off_onset_ms.to_numpy())
        if not x.size:
            continue
        d.plot(x, np.arange(1, x.size + 1) / x.size, color=DET_COLOR[det], lw=2,
               label=f'{DET_LABEL[det].replace(chr(10), " ")} (n={x.size:,})')
    # the 50-200 ms range is POST_STIM_OFF_WIN by construction, not a measurement --
    # what is informative is the SHAPE within it.
    d.set_xlabel("first-OFF onset (ms)\n(search window 50–200 ms)")
    d.set_ylabel("cumulative fraction of OFF trials")
    d.set_title("d  OFF timing (NREM)", loc="left", fontweight="bold")
    d.legend(frameon=False, fontsize=8)

    fig.suptitle("OFF-detector robustness control — same trials, three operating points",
                 fontsize=13, fontweight="bold", y=1.04)
    fig.tight_layout()
    return fig


# -- Main -----------------------------------------------------------------
def main(save=True):
    print("Loading detector runs:")
    frames, states = load_all()
    J = joined(frames, states)

    Y = yield_by_state(frames, states)
    C = concordance(J, states)
    B = baseline_depth_bias(frames, state="N")

    print("\n── Prevalence of has_truncating_off ──")
    print(Y.pivot(index="state", columns="detector",
                  values="pct_truncating_off").round(1).to_string())
    print("\n── NREM concordance ──")
    print(C[C.state == "N"][["det_a", "det_b", "n", "agreement", "kappa"]]
          .round(3).to_string(index=False))
    print("\n── NREM baseline-depth bias (% called OFF by baseline quartile) ──")
    print(B.pivot(index="baseline_quartile", columns="detector",
                  values="pct_truncating_off").round(1).to_string())

    if save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        Y.to_csv(OUT_DIR / "yield_by_state.csv", index=False)
        C.to_csv(OUT_DIR / "concordance.csv", index=False)
        B.to_csv(OUT_DIR / "baseline_depth_bias.csv", index=False)
        print(f"\n✓ tables → {OUT_DIR}")

    fig = build_figure(Y, C, B, states, frames)
    if save:
        for ext in ("png", "pdf"):
            p = FIG_DIR / f"ctrl_off_detector_comparison.{ext}"
            fig.savefig(p, bbox_inches="tight")
            print(f"✓ {p}")
    return fig, dict(yield_by_state=Y, concordance=C, baseline_depth_bias=B)


if __name__ == "__main__":
    main(save=True)
