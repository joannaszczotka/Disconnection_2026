"""
Fig S23 - cortical firing and LFP responses by state and trial outcome.

Nine cortical areas as rows, flash / click / air puff as column blocks. Within each
block: baseline firing at -150 to -50 ms as violins with the individual neurons and a
mean dot, then population PSTHs and evoked LFPs for wake (black), NREM (blue) and NREM
followed by arousal (orange). Solid PSTH lines are responders, dashed grey are non-
responders, shading is SEM across neurons; LFP shading is SEM across probes.

THIS IS FIG 3's RENDERER, NOT A COPY OF IT. The figure is produced by importing
code/figures/fig3_psth.py and patching four things into it, so the supplement and the
main figure can never drift apart in style, layout or statistics:

    1  F3.STATES becomes [W, N, A] -- the third column is "Arousal from N"
    2  load_group() gains a row filter that keeps the arousal state and renames it
    3  load_responder_keys() fetches under the RAW arousal label, then rewrites the
       key strings, because the responder cache spells the state out in full
    4  draw_baseline_panel() is made generic over F3.STATES instead of assuming three
       fixed states

render_figure() writes its own file, and its legend hardcodes "REM (responders)" for the
third entry. So its savefig is intercepted, the legend's third entry is corrected to
"Arousal from N (responders)", and the figure is saved here instead. That interception
is the only reason this script looks indirect.

THE LFP CACHE. fig3_psth reads an evoked-LFP cache built for W/N/R only. This figure
needs the arousal states, so ensure_allstates_lfp() re-runs
code/preprocessing/build_lfp_cache.py with STATES widened and the output redirected --
the only change made to that producer. It builds once (minutes) and is reused after.

Cohort: DISCO_COHORT, defaulting to `standard` (28 animals). The published evoked
analyses run on standard; extended adds the three FAST_ISI animals whose click is
relabelled fast_isi_click, so they carry no comparable click or puff.

Inputs:
  <psth cache>/cortex/group_<region>.parquet   (code/preprocessing/build_psth_cache_flat.py)
  data/processed/df_responders.parquet         (code/preprocessing/build_responder_dataframe.py)
  <revision>/fig3_arousal/evoked_lfps_allstates.parquet
                                               (built here from build_lfp_cache.py)

Outputs:
  figures/<artifact>/figS23_cortex_arousal.{png,pdf}

Harvested 2026-10-31 from notebooks/revision_reply/03_arousal/fig3_psth_arousal.ipynb,
cells 2/4/6/8. Changes on the way in: paths through config, the notebook's display loop
replaced by a save, and the subcortical variant (its cell 10) left behind -- it is not a
figure in the paper.
"""
import glob
import importlib.util
import os
import sys as _sys
from contextlib import contextmanager
from pathlib import Path as _P

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

_REPO = _P(__file__).resolve().parents[2]
for _p in (_REPO / "code", _REPO / "code" / "figures"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

# Cohort is a read-time filter over a 31-animal superset cache, so it must be chosen
# BEFORE `cohort` is imported. setdefault lets an explicit DISCO_COHORT still win.
os.environ.setdefault("DISCO_COHORT", "standard")

import config as CFG
import cohort as COH
import fig3_psth as F3          # the published Fig 3 renderer - patched below, not copied
from config import FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

AR_RAW   = "Arousal from N"     # label as it appears in the caches
AR       = "A"                  # short key for the third column
AR_COL   = "#E67E22"
AR_LABEL = "Arousal from N"
STATE_LABELS = {"W": "Wake", "N": "NREM", AR: AR_LABEL}

DISCO = _REPO
REV = _P(CFG.REVISION_OUT)
CACHE_DIR = REV / "fig3_arousal"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
LFP_ALLSTATES = CACHE_DIR / "evoked_lfps_allstates.parquet"

print(CFG.describe())
print(f"cohort   : {COH.COHORT}  ({len(COH.SUBJECTS)} animals)")
print(f"lfp cache: {LFP_ALLSTATES}")

F3.STATES = ["W", "N", AR]
F3.STATE_COLORS = {"W": "#000000", "N": "#1f77b4", AR: AR_COL, "R": AR_COL}

# ── 2 · PSTH cache loader: column + row pushdown, cohort filter, state rename ──
_PSTH_COLS = ["subject_expt_probe", "cluster_ids", "bin_time", "state", "stimulus", "fr_hz"]

def load_group(tier, region):
    p = F3.PSTH_CACHE / tier / f"group_{region}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(
        p, columns=_PSTH_COLS,
        filters=[("state", "in", ["W", "N", AR_RAW]),
                 ("stimulus", "in", list(F3.STIMS))],
    )
    if df.empty:
        return df
    df = CFG.select_cohort(df)                      # 31-animal superset -> active cohort
    df["state"] = df["state"].astype(str).str.strip().replace({AR_RAW: AR})
    return df

F3.load_group = load_group

# ── 3 · responder keys: fetch under the raw label, then rewrite the key strings ──
_load_keys_orig = F3.load_responder_keys

def load_responder_keys(stims_norm):
    saved = F3.STATES
    F3.STATES = ["W", "N", AR_RAW]                  # so the raw arousal rows survive the filter
    try:
        keys = _load_keys_orig(stims_norm)
    finally:
        F3.STATES = saved
    return {k: {s.replace(f"|{AR_RAW}|", f"|{AR}|") for s in v} for k, v in keys.items()}

F3.load_responder_keys = load_responder_keys

# ── 4 · baseline violin panel, generic over F3.STATES ──────────────────────────
def draw_baseline_panel(ax, b_resp, b_non):
    """Violins + scatter + mean dot for baseline FR per state, responders vs non.
    Same as fig3_psth.draw_baseline_panel but with the x axis built from F3.STATES."""
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    states = list(F3.STATES)
    xs = {st: i for i, st in enumerate(states)}

    ys = []
    for st in states:
        for a in (np.asarray(b_resp.get(st, []), float),
                  np.asarray(b_non.get(st, []), float)):
            if a.size:
                ys.append(np.nanpercentile(a, 99))
    yhi = max(max(ys) if ys else 1.0, 0.5)

    ax.set_ylim(0, yhi * 1.12)
    ax.set_xlim(-0.6, len(states) - 0.4)
    ax.set_xticks(list(range(len(states))))
    ax.set_xticklabels([st[0] for st in states], fontsize=F3._TK)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Baseline FR", fontsize=F3._TK, labelpad=2.5)
    ax.tick_params(axis="y", labelsize=F3._TK, width=0.8, length=2.5)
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
    for st in states:
        x0 = xs[st]
        col = F3.STATE_COLORS[st]
        r = np.asarray(b_resp.get(st, []), float)
        n = np.asarray(b_non.get(st, []), float)

        _violin(n, x0 + 0.14, "#c5c9ce", 0.55)
        if n.size:
            ax.scatter((x0 + 0.14) + rng.uniform(-0.09, 0.09, size=n.size), n,
                       s=7, c="#9aa0a6", alpha=0.38, edgecolors="none", zorder=2)
            ax.scatter([x0 + 0.14], [np.mean(n)], s=F3._DOT_N, c="#6B7280",
                       alpha=0.88, edgecolors="white", linewidths=0.8, zorder=10)

        _violin(r, x0 - 0.14, col, 0.30)
        if r.size:
            ax.scatter((x0 - 0.14) + rng.uniform(-0.09, 0.09, size=r.size), r,
                       s=7.5, c=col, alpha=0.55, edgecolors="none", zorder=3)
            ax.scatter([x0 - 0.14], [np.mean(r)], s=F3._DOT_R, c=col,
                       alpha=0.92, edgecolors="white", linewidths=0.9, zorder=11)

F3.draw_baseline_panel = draw_baseline_panel

# ── render helpers ─────────────────────────────────────────────────────────────
@contextmanager
def capture_figures():
    """Intercept render_figure's savefig/close so figures stay in memory and NOTHING
    is written to figures/ — notebooks display, producers write files."""
    figs = []
    real_savefig, real_close = Figure.savefig, plt.close

    def _fake_savefig(self, *a, **k):
        if self not in figs:
            figs.append(self)

    Figure.savefig, plt.close = _fake_savefig, (lambda *a, **k: None)
    try:
        yield figs
    finally:
        Figure.savefig, plt.close = real_savefig, real_close


def relabel_legend(fig):
    """render_figure hardcodes 'Wake / NREM / REM (responders)'; fix the third entry."""
    for lg in fig.legends:
        for t, st in zip(lg.get_texts(), F3.STATES):
            t.set_text(f"{STATE_LABELS[st]} (responders)")
    return fig

print("patched:", F3.STATES, "->", [F3.STATE_COLORS[s] for s in F3.STATES])

def ensure_allstates_lfp(rebuild=False, path=LFP_ALLSTATES):
    """Build (once) an evoked-LFP parquet that keeps the arousal states, by running
    code/preprocessing/build_lfp_cache.py with STATES widened and OUTPUT_PATH redirected."""
    if path.exists() and not rebuild:
        return path

    src = DISCO / "code" / "preprocessing" / "build_lfp_cache.py"
    spec = importlib.util.spec_from_file_location("build_lfp_cache_allstates", src)
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)

    n_raw = len(glob.glob(B.LFP_GLOB))
    if n_raw == 0:
        raise RuntimeError(
            f"No raw evoked-LFP CSVs at {B.LFP_GLOB}.\n"
            f"Set DISCOFLOW_DATA_ROOT, or mount the data root, and re-run."
        )

    B.STATES = ["W", "N", "R", "Arousal from N", "Arousal from R"]   # <- the only change
    B.OUTPUT_PATH = path
    print(f"Building all-states evoked-LFP cache from {n_raw} CSVs (minutes)...")
    B.main()
    return path


def load_lfp_arousal(readout=None):
    """fig3_psth.load_lfp_aggregated(), but off the all-states cache, cohort-filtered,
    with 'Arousal from N' renamed to the short key."""
    readout = readout or F3.LFP_READOUT
    lfp = pd.read_parquet(ensure_allstates_lfp())
    lfp = lfp[lfp["readout"] == readout].copy()
    lfp["state"] = lfp["state"].astype(str).str.strip().replace({AR_RAW: AR})
    lfp = lfp[lfp["state"].isin(F3.STATES)]
    lfp = CFG.select_cohort(lfp, session_col="file_id")
    lfp = lfp[(lfp["time"] >= F3.XLIM[0]) & (lfp["time"] <= F3.XLIM[1])].copy()
    lfp["time"] = lfp["time"].round(4)
    return (lfp.groupby(["region_group", "stimulus", "state", "time"])
               .agg(mean=("lfp_bs", "mean"), sem=("lfp_bs", F3._sem_files))
               .reset_index())


LFP_AGG = load_lfp_arousal()
print(f"{len(LFP_AGG):,} aggregated rows | "
      f"{LFP_AGG['region_group'].nunique()} regions | "
      f"states {sorted(LFP_AGG.state.unique())}")

# ============================================================================
# render
# ============================================================================
META = F3.load_meta()
RESP_KEYS = {stim: F3.load_responder_keys({stim}) for stim in F3.STIMS}
print("responder keys (excitatory):",
      {s: len(RESP_KEYS[s]["exc"]) for s in F3.STIMS})

with capture_figures() as figs:
    F3.render_figure(F3.CORTEX_ORDER, tier="cortex", family_label="Cortex",
                     output_stem="figS23_cortex_arousal",
                     lfp_agg=LFP_AGG, schema=META["schema"], resp_keys=RESP_KEYS)

if not figs:
    raise SystemExit("render_figure produced no figure")
fig = relabel_legend(figs[0])
png = FIG_DIR / "figS23_cortex_arousal.png"
pdf = FIG_DIR / "figS23_cortex_arousal.pdf"
fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
print(f"\nSaved: {png}\nSaved: {pdf}")
