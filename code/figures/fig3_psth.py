"""
Fig 3: PSTH and evoked LFP per region, across vigilance states.

Renders one figure for cortex (9 fixed regions in a single layout) and one
figure per subcortical family. Each region shows:

    Header (region name)
    %responders inset (per state)
    PSTH row: responders solid + non-responders dashed, per state
    Evoked LFP row: per state
    Baseline FR violins: responders vs non-responders, all 3 states

Inputs:
    data/processed/{cortex,subcort}/group_<REGION>.parquet
    data/processed/evoked_lfps.parquet
    (df_responders.parquet — the unified lookup is consumed upstream, not here)

Outputs:
    figures/fig3_cortex.png + .pdf
    figures/fig3_subcort_<family_id>.png + .pdf  (one per family)

"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D


# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
DATA_DIR = _cfg.PROCESSED
PSTH_CACHE = _cfg.PSTH_CACHE
# Artifact-AWARE. An earlier fix pointed this at SHARED_PROCESSED on the belief that a
# spike-band mask could not reach the LF band. Measurement disproved that: the transient is
# in the bipolar evoked LFP too, so there is now a corrected product written by
# preprocessing/mask_lfp_artifact.py and this must follow DISCO_ARTIFACT like everything
# else. Under raw, PROCESSED == SHARED_PROCESSED, so the published figure is unchanged.
LFP_PATH = DATA_DIR / "evoked_lfps.parquet"
RESPONDERS_PATH = DATA_DIR / "df_responders.parquet"   # artifact-aware, must NOT be shared
FIG_DIR = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ─── Constants ──────────────────────────────────────────────────────────────
METRIC_COL = "fr_hz"
BASELINE_COL = "fr_hz"
STATES = ["W", "N", "R"]
STIMS = ("flash", "click", "puff")
STATE_COLORS = {"W": "#000000", "N": "#1f77b4", "R": "#d62728"}

XLIM = (-0.20, 0.60)
XTICKS = [0.0, 0.4]
BASE_WIN = (-0.150, -0.050)
SHOW_SEM = True

# Which LFP readout to plot (the parquet contains both regional_mean and peak_channel)
LFP_READOUT = "regional_mean"


# ─── Region configs ─────────────────────────────────────────────────────────
# Cortex: single figure, 9 fixed regions
CORTEX_ORDER = ["VISp", "VISpm", "VISam", "VISa", "RSP", "SSp", "MOp", "ACA", "MOs"]

# Subcortical: one figure per family. Note CUN is in Brainstem (not Cerebellum).
# Each entry: (family_id_for_filename, family_label_for_title) -> [region order]
FAMILIES = {
    ("hippocampus",  "Hippocampal Formation"):
        ["CA1", "CA3", "CA2", "DG", "SUB", "POST", "HPF"],
    ("basal_ganglia", "Basal Ganglia"):
        ["CP", "SNr", "SNc", "LS", "GP", "PAL", "SF"],
    ("thalamus_ho",  "Thalamus (higher-order)"):
        ["LP", "MD", "VAL", "PO", "PF", "CL", "CM", "VM", "LD", "PCN", "PVT", "RT"],
    ("thalamus_fo",  "Thalamus (first-order)"):
        ["LG", "MG", "VPM", "VPL"],
    ("brainstem",    "Midbrain / Brainstem"):
        ["SC", "MRN", "PAG", "IC", "APN", "VTA", "RN", "NPC", "MB",
         "PPT", "RPF", "CS", "PRNc", "P", "NOT", "CUN"],
    ("cerebellum",   "Cerebellum"):
        ["CUL", "CENT", "CB"],
    ("other",        "Other Subcortical"):
        ["ZI", "LH", "MH"],
}


# ─── Style ──────────────────────────────────────────────────────────────────
_DPI      = 300
_TK       = 11.0
_INSET    = 11.0
_TITLE    = 14.0
_LW_RESP  = 2.0
_LW_NON   = 1.45
_COL_NON  = "#9aa0a6"
_LFP_LW   = 1.25
_LFP_SEMA = 0.16
_DOT_R    = 115
_DOT_N    = 105

# Layout
_BASE_W  = 1.05
_GAP_W   = 0.32
_STATE_W = 1.40
_MOD_W   = 0.55
_HDR_H   = 0.38
_PCT_H   = 0.28
_UNIT_H  = 1.85
_LFP_H   = 1.35
_RGAP_H  = 0.12


# ─── String helpers ─────────────────────────────────────────────────────────
def _ns(s):  return s.astype(str).str.strip().str.lower()
def _nst(s): return s.astype(str).str.strip()


# ─── Loading ────────────────────────────────────────────────────────────────
def load_meta():
    with open(PSTH_CACHE / "meta.json") as f:
        return json.load(f)


def load_group(tier, region):
    """Return PSTH cache for a single region in a given tier, or None."""
    p = PSTH_CACHE / tier / f"group_{region}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def load_responder_keys(stims_norm):
    """Return two sets of 'subject_expt_probe|cluster_ids|state|stimulus' keys:
        'exc'  — excitatory responders only (solid colored traces in fig3)
        'any'  — excitatory OR inhibitory; used to exclude inhibitory responders
                 from the non-responder grey trace, so grey = truly neither.
    """
    r = pd.read_parquet(RESPONDERS_PATH)
    # Cohort is a READ-TIME filter (config.select_cohort / DISCO_COHORT); without it
    # the figure's n is whatever the staged input last held.
    _n0 = len(r)
    r = _cfg.select_cohort(r)
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    print(f"[cohort] df_responders {_n0:,} -> {len(r):,} rows")
    r["state"] = _nst(r["state"])
    r["stimulus"] = _ns(r["stimulus"])
    r = r[r["state"].isin(STATES) & r["stimulus"].isin(list(stims_norm))]
    for c in ("is_excitatory", "is_inhibitory"):
        r[c] = r[c].astype(bool)

    def _make_keys(sub):
        return set(
            sub["subject_expt_probe"].astype(str) + "|" +
            sub["cluster_ids"].astype(str) + "|" +
            sub["state"] + "|" + sub["stimulus"]
        )

    return {
        "exc": _make_keys(r[r["is_excitatory"]]),
        "any": _make_keys(r[r["is_excitatory"] | r["is_inhibitory"]]),
    }


def load_lfp_aggregated():
    """Load evoked_lfps.parquet, filter to LFP_READOUT, and aggregate across
    recordings into mean ± SEM per (region_group, stimulus, state, time)."""
    if not LFP_PATH.exists():
        print(f"  No LFP parquet at {LFP_PATH}; LFP rows will be empty.")
        return pd.DataFrame(columns=[
            "region_group", "stimulus", "state", "time", "mean", "sem",
        ])

    lfp = pd.read_parquet(LFP_PATH)
    # Cohort is a READ-TIME filter (config.select_cohort / DISCO_COHORT); without it
    # the figure's n is whatever the staged input last held.
    _n0 = len(lfp)
    lfp = _cfg.select_cohort(lfp, session_col="file_id")
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    print(f"[cohort] evoked_lfps {_n0:,} -> {len(lfp):,} rows")
    if "readout" in lfp.columns:
        lfp = lfp[lfp["readout"] == LFP_READOUT].copy()
    lfp = lfp[(lfp["time"] >= XLIM[0]) & (lfp["time"] <= XLIM[1])].copy()
    lfp["time"] = lfp["time"].round(4)

    agg = (
        lfp.groupby(["region_group", "stimulus", "state", "time"])
           .agg(mean=("lfp_bs", "mean"),
                sem=("lfp_bs", _sem_files))
           .reset_index()
    )
    return agg


# ─── Math helpers ───────────────────────────────────────────────────────────
def _sem_ss(s, sq, n):
    """SEM from sums and sums-of-squares per time bin."""
    n = n.astype(float)
    m = s / np.maximum(n, 1)
    v = (sq / np.maximum(n, 1)) - m**2
    v = np.maximum(v, 0)
    v = np.where(n > 1, v * (n / (n - 1)), np.nan)
    return np.sqrt(v) / np.sqrt(n)


def _sem_files(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.std(x, ddof=1) / np.sqrt(x.size)) if x.size >= 2 else np.nan


def summarize_psth(df, sc, cc):
    """Return {state: DataFrame[t, mean, sem, n]} for the PSTH metric."""
    out = {s: None for s in STATES}
    if df is None or df.empty:
        return out
    d = df[["state", "stimulus", "bin_time", sc, cc, METRIC_COL]].copy()
    d[METRIC_COL] = pd.to_numeric(d[METRIC_COL], errors="coerce")
    d = d[np.isfinite(d[METRIC_COL])]
    if d.empty:
        return out
    # one row per (state, time, cluster)
    d = d.groupby(["state", "bin_time", sc, cc], as_index=False)[METRIC_COL].mean()

    for s in STATES:
        ds = d[d["state"] == s]
        if ds.empty:
            continue
        g = ds.groupby("bin_time")[METRIC_COL].agg(
            ["count", "sum", lambda x: np.sum(np.square(x))]
        ).reset_index()
        g.columns = ["t", "n", "s_", "sq"]
        g["mean"] = g["s_"] / g["n"].clip(lower=1)
        g["sem"] = _sem_ss(
            g["s_"].values.astype(float),
            g["sq"].values.astype(float),
            g["n"].values.astype(float),
        )
        out[s] = g[["t", "mean", "sem", "n"]].sort_values("t")
    return out


def ylim_units(sn, sr, pad=1.12):
    vs = []
    for sm in (sn, sr):
        if sm is None:
            continue
        for st in STATES:
            d = sm.get(st)
            if d is None or d.empty:
                continue
            m = d["mean"].values.astype(float)
            se = d["sem"].values.astype(float)
            se = np.where(np.isfinite(se), se, 0)
            vs.extend([m, m + se, m - se])
    if not vs:
        return (0, 15)
    v = np.concatenate(vs)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (0, 15)
    lo, hi = float(v.min()), float(v.max())
    sp = hi - lo if hi > lo else max(1, abs(hi))
    lo -= 0.06 * sp
    hi += 0.12 * sp
    mid = (lo + hi) / 2
    h = (hi - lo) / 2 * pad
    return (mid - h, mid + h)


def ylim_lfp(dds, pad=1.12, mn=0.25):
    vm = 0
    for d in dds:
        if d is None or d.empty:
            continue
        m = d["mean"].values.astype(float)
        se = d["sem"].values.astype(float)
        m = np.where(np.isfinite(m), m, 0)
        se = np.where(np.isfinite(se), se, 0)
        vm = max(vm, float(np.max(np.abs(m) + se)))
    vm = max(vm * pad, mn)
    return (-vm, vm)


# ─── Baseline FR ────────────────────────────────────────────────────────────
def baseline_per_cluster(df, sc, cc):
    """One row per (state, cluster): mean FR in BASE_WIN."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["state", sc, cc, "baseline"])
    d = df[(df["bin_time"] >= BASE_WIN[0]) & (df["bin_time"] < BASE_WIN[1])].copy()
    if d.empty:
        return pd.DataFrame(columns=["state", sc, cc, "baseline"])
    d[BASELINE_COL] = pd.to_numeric(d[BASELINE_COL], errors="coerce")
    d = d[np.isfinite(d[BASELINE_COL])]
    if d.empty:
        return pd.DataFrame(columns=["state", sc, cc, "baseline"])
    return (
        d.groupby(["state", sc, cc], as_index=False)[BASELINE_COL]
         .mean()
         .rename(columns={BASELINE_COL: "baseline"})
    )


def baseline_arrays_by_state(df, sc, cc):
    """{state: 1D array of per-cluster baselines}."""
    out = {}
    for st in STATES:
        d = df[df["state"] == st]
        if d.empty:
            out[st] = np.array([], dtype=float)
            continue
        b = baseline_per_cluster(d, sc, cc)
        if b.empty:
            out[st] = np.array([], dtype=float)
            continue
        vals = pd.to_numeric(b["baseline"], errors="coerce").dropna().values
        out[st] = vals.astype(float)
    return out


# ─── Drawing primitives ─────────────────────────────────────────────────────
def _xtk(ax, show):
    ax.set_xticks(XTICKS)
    if show:
        ax.set_xticklabels([f"{x:g}" for x in XTICKS], fontsize=_TK)
        ax.tick_params(axis="x", bottom=True, labelbottom=True,
                       length=3, width=0.9, pad=2, direction="out")
    else:
        ax.set_xticklabels([])
        ax.tick_params(axis="x", bottom=False, labelbottom=False, length=0)


def draw_baseline_panel(ax, b_resp, b_non):
    """Violins + scatter + mean dot for baseline FR per state, R vs N split."""
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    xs = {"W": 0, "N": 1, "R": 2}
    ys = []
    for st in STATES:
        r = np.asarray(b_resp.get(st, []), float)
        n = np.asarray(b_non.get(st, []), float)
        if r.size:
            ys.append(np.nanpercentile(r, 99))
        if n.size:
            ys.append(np.nanpercentile(n, 99))
    yhi = max(ys) if ys else 1.0
    yhi = max(yhi, 0.5)

    ax.set_ylim(0, yhi * 1.12)
    ax.set_xlim(-0.6, 2.6)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["W", "N", "R"], fontsize=_TK)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Baseline FR", fontsize=_TK, labelpad=2.5)
    ax.tick_params(axis="y", labelsize=_TK, width=0.8, length=2.5)
    ax.yaxis.grid(True, alpha=0.08, lw=0.9)

    def _violin(data, x, c, a, w=0.34):
        if data is None or len(data) < 5:
            return
        ps = ax.violinplot([data], positions=[x], widths=w,
                           showmeans=False, showmedians=False, showextrema=False)
        for pc in ps["bodies"]:
            pc.set_facecolor(c)
            pc.set_edgecolor("none")
            pc.set_alpha(a)

    rng = np.random.default_rng(0)
    for st in STATES:
        x0 = xs[st]
        col = STATE_COLORS[st]
        r = np.asarray(b_resp.get(st, []), float)
        n = np.asarray(b_non.get(st, []), float)

        _violin(n, x0 + 0.14, "#c5c9ce", 0.55)
        if n.size:
            ax.scatter(
                (x0 + 0.14) + rng.uniform(-0.09, 0.09, size=n.size),
                n, s=7, c="#9aa0a6", alpha=0.38,
                edgecolors="none", zorder=2,
            )
            ax.scatter([x0 + 0.14], [np.mean(n)], s=_DOT_N,
                       c="#6B7280", alpha=0.88,
                       edgecolors="white", linewidths=0.8, zorder=10)

        _violin(r, x0 - 0.14, col, 0.30)
        if r.size:
            ax.scatter(
                (x0 - 0.14) + rng.uniform(-0.09, 0.09, size=r.size),
                r, s=7.5, c=col, alpha=0.55,
                edgecolors="none", zorder=3,
            )
            ax.scatter([x0 - 0.14], [np.mean(r)], s=_DOT_R,
                       c=col, alpha=0.92,
                       edgecolors="white", linewidths=0.9, zorder=11)


def draw_psth_panel(ax, sr, sn, st, ylu, yhu, xmn, xmx):
    ax.set_facecolor("white")
    ax.yaxis.grid(True, alpha=0.08, lw=0.8)
    ax.tick_params(axis="y", labelsize=_TK, pad=1)
    ax.axvline(0, color="k", ls="--", lw=0.9, alpha=0.55, zorder=1)

    col = STATE_COLORS[st]
    dd = sr.get(st)
    if dd is not None and not dd.empty:
        if SHOW_SEM:
            ax.fill_between(dd["t"], dd["mean"] - dd["sem"], dd["mean"] + dd["sem"],
                            color=col, alpha=0.14, lw=0, zorder=2)
        ax.plot(dd["t"], dd["mean"], color=col, alpha=0.98, lw=_LW_RESP, zorder=3)
    dd = sn.get(st)
    if dd is not None and not dd.empty:
        ax.plot(dd["t"], dd["mean"], color=_COL_NON, alpha=0.95,
                lw=_LW_NON, ls="--", zorder=4)

    ax.set_xlim(xmn, xmx)
    ax.set_ylim(ylu, yhu)
    _xtk(ax, False)


def draw_lfp_panel(ax, dl, st, yll, yhl, xmn, xmx):
    ax.set_facecolor("white")
    ax.yaxis.grid(True, alpha=0.10, lw=0.8)
    ax.tick_params(axis="y", labelsize=_TK, pad=1)
    ax.axvline(0, color="k", ls="--", lw=0.9, alpha=0.55, zorder=1)
    ax.axhline(0, color="k", lw=0.8, alpha=0.14, zorder=0)

    col = STATE_COLORS[st]
    if dl is not None and not dl.empty:
        t = dl["time"].values.astype(float)
        m = dl["mean"].values.astype(float)
        s = dl["sem"].values.astype(float)
        s = np.where(np.isfinite(s), s, 0)
        ax.fill_between(t, m - s, m + s, alpha=_LFP_SEMA, lw=0, color=col, zorder=2)
        ax.plot(t, m, lw=_LFP_LW, alpha=0.98, color=col, zorder=3)

    ax.set_xlim(xmn, xmx)
    ax.set_ylim(yll, yhl)
    _xtk(ax, True)


# ─── Filtering helpers ──────────────────────────────────────────────────────
def has_all_states(df, sc, cc):
    if df is None or df.empty:
        return False
    df = df.copy()
    df["state"] = _nst(df["state"])
    df["stimulus"] = _ns(df["stimulus"])
    df = df[df["state"].isin(STATES) & df["stimulus"].isin(STIMS)]
    states_present = df["state"].unique()
    return all(s in states_present for s in STATES)


def get_lfp_for_region(lfp_agg, region):
    """Return {state: DataFrame[time, mean, sem]} for a region."""
    if lfp_agg is None or lfp_agg.empty:
        return {st: None for st in STATES}
    lr = lfp_agg[lfp_agg["region_group"] == region]
    out = {}
    for st in STATES:
        d = lr[lr["state"] == st]
        if d.empty:
            out[st] = None
        else:
            out[st] = (
                d.groupby("time", as_index=False)[["mean", "sem"]]
                 .mean()
                 .sort_values("time")
            )
    return out


# ─── Figure rendering ───────────────────────────────────────────────────────
def render_figure(region_order, tier, family_label, output_stem,
                  lfp_agg, schema, resp_keys):
    """Render one figure for the given region order in the given tier."""
    sc = schema["subj_col"]
    cc = schema["clust_col"]

    # Filter to regions that actually have data with all 3 states
    available = []
    for r in region_order:
        df0 = load_group(tier, r)
        if df0 is not None and has_all_states(df0, sc, cc):
            available.append(r)
    if not available:
        print(f"  [skip] {family_label}: no regions with all 3 states")
        return
    region_order = available
    nr = len(region_order)

    # Build column / row layouts (matching her originals)
    wr, cm, c = [], {}, 0
    for si, stim in enumerate(STIMS):
        wr.append(_BASE_W);  cm[(stim, "base")] = c; c += 1
        wr.append(_GAP_W);   cm[(stim, "gap")]  = c; c += 1
        for st in STATES:
            wr.append(_STATE_W); cm[(stim, st)] = c; c += 1
        if si < len(STIMS) - 1:
            wr.append(_MOD_W); cm[(stim, "mg")] = c; c += 1

    hr = []
    for i in range(nr):
        if i > 0:
            hr.append(_RGAP_H)
        hr.extend([_HDR_H, _PCT_H, _UNIT_H, _LFP_H])

    fig = plt.figure(figsize=(sum(wr) * 1.02, sum(hr) * 0.92), dpi=_DPI)
    gs = GridSpec(nrows=len(hr), ncols=len(wr),
                  width_ratios=wr, height_ratios=hr,
                  wspace=0, hspace=0.06)

    fig.legend(handles=[
        Line2D([0], [0], color=STATE_COLORS["W"], lw=2, label="Wake (responders)"),
        Line2D([0], [0], color=STATE_COLORS["N"], lw=2, label="NREM (responders)"),
        Line2D([0], [0], color=STATE_COLORS["R"], lw=2, label="REM (responders)"),
        Line2D([0], [0], color=_COL_NON, lw=_LW_NON, ls="--", label="Non-responders"),
    ], loc="upper left", bbox_to_anchor=(0.06, 0.955), ncol=4,
       frameon=False, fontsize=_TK)

    # Family title (shown for subcortical figures; cortex omits — too long)
    if family_label and tier == "subcort":
        fig.text(0.06, 0.97, family_label, ha="left", va="top",
                 fontsize=_TITLE + 2, fontweight="bold")

    # Modality column titles
    for stim in STIMS:
        ax_t = fig.add_subplot(gs[0, cm[(stim, "N")]])
        bb = ax_t.get_position()
        plt.delaxes(ax_t)
        fig.text((bb.x0 + bb.x1) / 2, 0.985, stim.upper(),
                 ha="center", va="top",
                 fontsize=_TITLE, fontweight="bold")

    fig.subplots_adjust(left=0.06, right=0.995, top=0.885, bottom=0.06)
    xmn, xmx = XLIM

    for ri, region in enumerate(region_order):
        r0 = ri * 4 + ri if ri > 0 else 0
        rH, rP, rU, rL = r0, r0 + 1, r0 + 2, r0 + 3

        # Visual gap between region blocks
        if ri > 0:
            for ci in range(len(wr)):
                fig.add_subplot(gs[r0 - 1, ci]).axis("off")

        # Header (region label appears once on the left, blanks elsewhere)
        for stim in STIMS:
            axH = fig.add_subplot(gs[rH, cm[(stim, "base")]])
            axH.axis("off")
            axH.text(0.5, 0.55, region, transform=axH.transAxes,
                     ha="center", va="center",
                     fontsize=_TK + 0.5, fontweight="bold", color="#333")
            fig.add_subplot(gs[rH, cm[(stim, "gap")]]).axis("off")
            for st in STATES:
                fig.add_subplot(gs[rH, cm[(stim, st)]]).axis("off")
        for stim in STIMS[:-1]:
            fig.add_subplot(gs[rH, cm[(stim, "mg")]]).axis("off")

        # Per-modality content
        df0 = load_group(tier, region)
        if df0 is None or df0.empty:
            for stim in STIMS:
                fig.add_subplot(gs[rP:rL + 1, cm[(stim, "base")]]).axis("off")
                fig.add_subplot(gs[rP:rL + 1, cm[(stim, "gap")]]).axis("off")
                if (stim, "mg") in cm:
                    fig.add_subplot(gs[rP:rL + 1, cm[(stim, "mg")]]).axis("off")
                for st in STATES:
                    fig.add_subplot(gs[rP, cm[(stim, st)]]).axis("off")
                    for rr in (rU, rL):
                        ax = fig.add_subplot(gs[rr, cm[(stim, st)]])
                        ax.set_facecolor("white")
                        ax.set_xlim(xmn, xmx)
                        ax.set_yticks([])
                        _xtk(ax, rr == rL)
                        for sp in ax.spines.values():
                            sp.set_visible(False)
            continue

        for stim in STIMS:
            axB = fig.add_subplot(gs[rP:rL + 1, cm[(stim, "base")]])
            fig.add_subplot(gs[rP:rL + 1, cm[(stim, "gap")]]).axis("off")
            if (stim, "mg") in cm:
                fig.add_subplot(gs[rP:rL + 1, cm[(stim, "mg")]]).axis("off")

            df = df0.copy()
            df["state"] = _nst(df["state"])
            df["stimulus"] = _ns(df["stimulus"])
            df = df[(df["stimulus"] == stim) & (df["state"].isin(STATES))].copy()
            if df.empty:
                axB.axis("off")
                for st in STATES:
                    fig.add_subplot(gs[rP, cm[(stim, st)]]).axis("off")
                    for rr in (rU, rL):
                        ax = fig.add_subplot(gs[rr, cm[(stim, st)]])
                        ax.set_facecolor("white")
                        ax.set_xlim(xmn, xmx)
                        ax.set_yticks([])
                        _xtk(ax, rr == rL)
                        for sp in ax.spines.values():
                            sp.set_visible(False)
                continue

            df["_k"] = (
                df[sc].astype(str) + "|" + df[cc].astype(str) + "|" +
                df["state"] + "|" + df["stimulus"]
            )
            keys = resp_keys[stim]
            dr = df[df["_k"].isin(keys["exc"])].copy()       # excitatory only
            dn = df[~df["_k"].isin(keys["any"])].copy()      # neither exc nor inh

            sr = summarize_psth(dr, sc, cc)
            sn = summarize_psth(dn, sc, cc)
            ylu, yhu = ylim_units(sn, sr)

            npop = df.drop_duplicates(["state", sc, cc]).groupby("state").size().to_dict()
            # Inset percentage uses all responders (exc | inh) — the typical
            # "responder fraction" reported in the literature. The PSTH traces
            # and violins above use dr (exc only) for cleaner sign behaviour.
            d_any = df[df["_k"].isin(keys["any"])]
            nresp = d_any.drop_duplicates(["state", sc, cc]).groupby("state").size().to_dict()
            pct = {
                st: (100 * nresp.get(st, 0) / npop[st]) if npop.get(st, 0) > 0 else None
                for st in STATES
            }

            draw_baseline_panel(
                axB,
                baseline_arrays_by_state(dr, sc, cc),
                baseline_arrays_by_state(dn, sc, cc),
            )

            lfp_for_region = get_lfp_for_region(lfp_agg, region)
            # Filter LFP to this stim
            if lfp_agg is not None and not lfp_agg.empty:
                lr = lfp_agg[
                    (lfp_agg["stimulus"] == stim) &
                    (lfp_agg["region_group"] == region)
                ]
                lbs = {}
                for st in STATES:
                    ds = lr[lr["state"] == st]
                    if ds.empty:
                        lbs[st] = None
                    else:
                        lbs[st] = (
                            ds.groupby("time", as_index=False)[["mean", "sem"]]
                              .mean()
                              .sort_values("time")
                        )
            else:
                lbs = {st: None for st in STATES}
            yll, yhl = ylim_lfp([lbs[s] for s in STATES])

            for st in STATES:
                col = STATE_COLORS[st]
                nP = int(npop.get(st, 0))
                pc = pct.get(st)

                # %responders inset
                axP = fig.add_subplot(gs[rP, cm[(stim, st)]])
                axP.axis("off")
                if pc is not None:
                    axP.text(0.50, 0.3, f"{pc:.0f}%",
                             transform=axP.transAxes,
                             ha="right", va="center",
                             fontsize=_INSET - 0.5, color=col,
                             fontweight="bold", clip_on=False)
                    axP.text(0.52, 0.3, f"({nP})",
                             transform=axP.transAxes,
                             ha="left", va="center",
                             fontsize=_INSET - 1.0, color="black",
                             fontweight="normal", clip_on=False)

                # PSTH panel
                axU = fig.add_subplot(gs[rU, cm[(stim, st)]])
                draw_psth_panel(axU, sr, sn, st, ylu, yhu, xmn, xmx)
                if st != "W":
                    axU.set_yticklabels([])

                # LFP panel
                axL = fig.add_subplot(gs[rL, cm[(stim, st)]])
                draw_lfp_panel(axL, lbs.get(st), st, yll, yhl, xmn, xmx)
                if st != "W":
                    axL.set_yticklabels([])

    out_png = FIG_DIR / f"{output_stem}.png"
    out_pdf = FIG_DIR / f"{output_stem}.pdf"
    fig.savefig(out_png, dpi=_DPI, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_png.name} ({len(region_order)} regions)")


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    print("Loading PSTH cache metadata...")
    meta = load_meta()
    schema = meta["schema"]

    print("Loading responder lookup...")
    resp_keys = {stim: load_responder_keys({stim}) for stim in STIMS}

    print(f"Loading evoked LFP parquet (filter to readout='{LFP_READOUT}')...")
    lfp_agg = load_lfp_aggregated()
    print(f"  {len(lfp_agg)} aggregated rows, "
          f"{lfp_agg['region_group'].nunique() if not lfp_agg.empty else 0} regions")

    # Cortex (single figure)
    print("\nRendering cortex...")
    render_figure(
        CORTEX_ORDER, tier="cortex",
        family_label="Cortex", output_stem="fig3_cortex",
        lfp_agg=lfp_agg, schema=schema, resp_keys=resp_keys,
    )

    # Subcortical (one figure per family)
    print("\nRendering subcortical families...")
    for (fam_id, fam_label), regions in FAMILIES.items():
        render_figure(
            regions, tier="subcort",
            family_label=fam_label,
            output_stem=f"fig3_subcort_{fam_id}",
            lfp_agg=lfp_agg, schema=schema, resp_keys=resp_keys,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()