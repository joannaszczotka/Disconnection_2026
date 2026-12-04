"""
Fig S24 - the NREM arousal figure, in two parts.

PART A  cortical firing and LFP responses by state and trial outcome.
PART B  what predicts arousal, and what the evoked response looks like when it happens
        (panels B-E; fig. R4 of the response letter, moved into the manuscript at
        Chiara's suggestion, 2026-11-26). Drawn by _figS24_partB.py, harvested from
        notebooks/revision_reply/03_arousal/prestim_off_arousal_v3.ipynb.

The two are JOINED here into one figure -- see the join section at the bottom for why it
is raster and how the scales are made to agree. fig. S28 asks part B's question of REM;
until now nothing in the manuscript asked it of NREM, which is what part B fixes.

Part A, below, is unchanged by the join.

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
  figures/<artifact>/figS24_cortex_arousal.{png,pdf}        parts A and B joined (THE figure)
  figures/<artifact>/figS24_cortex_arousal_partA.{png,pdf}  part A alone; the PDF is vector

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
from matplotlib.lines import Line2D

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


# ── header geometry (2026-11-26, JS: "too much white space between A legend and
#    subplots ... legend too small") ─────────────────────────────────────────────
# THE TYPE IS NOT SMALL; THE PLATE IS HUGE. render_figure sizes itself off the region
# count, so cortex comes out 17.8 x 30.8 in. Printed at the 7.3 in supplementary width
# that is a 0.41x reduction, and fig3_psth's _TK = 11 pt legend lands on the page at
# 4.5 pt. Every type size in this figure is scaled the same way; the legend is simply
# the one that fell below legibility first.
#
# AND THE HEADER BAND IS MOSTLY AIR. render_figure anchors the legend at y = 0.955 and
# starts the axes at top = 0.885, so ~0.06 of a 30.8 in figure -- about 1.8 in, printed
# -- sits empty between the key and the first row of panels.
#
# Both are fixed HERE rather than in fig3_psth.py on purpose: those constants are main
# fig. 3's as well, and fig. 3 is a different shape with a different reduction factor.
# Touching them would move a published main figure to tidy a supplement.
LEGEND_FS   = 16.0     # was fig3_psth._TK = 11.0  -> ~6.6 pt on the printed page
LEGEND_LW   = 3.2      # the swatch has to grow with the text or it reads as a hairline
HEADER_TOP  = 0.958    # was 0.885 -- the axes reclaim the dead band
LEGEND_Y    = 0.980    # legend TOP, centred; was anchored at 0.955 on the left.
                       # Mocked at the real 17.8 x 31 in plate size: this leaves
                       # ~0.009 fig-fraction under the legend, about 3 mm printed.
                       # At 0.978/0.962 it was 0.003 -- legal but glued on.
TITLE_Y     = 0.996    # was 0.985; FLASH/CLICK/PUFF sit above the legend
_STIM_TITLES = {s.upper() for s in F3.STIMS}


def tighten_header(fig):
    """Pull the legend down onto the panels, centre it, and size it for the reduction.

    THE LEGEND IS REBUILT, NOT NUDGED, and the first attempt is why. Moving the existing
    legend with set_bbox_to_anchor keeps render_figure's default borderaxespad, which eats
    ~0.02 of figure height below the anchor: with the axes top raised to 0.955 the legend's
    own top landed at 0.953, i.e. INSIDE the first row of panels, and it was painted over
    by their white facecolors. It did not error -- it simply disappeared from the plate.
    So the legend is removed and remade with borderaxespad=0 and an explicit centre, and
    the assertion below fails the render rather than shipping a figure with no key.
    """
    fig.subplots_adjust(top=HEADER_TOP)
    handles = [Line2D([0], [0], color=F3.STATE_COLORS[st], lw=LEGEND_LW,
                      label=f"{STATE_LABELS[st]} (responders)") for st in F3.STATES]
    handles.append(Line2D([0], [0], color=F3._COL_NON, lw=LEGEND_LW, ls="--",
                          label="Non-responders"))
    for lg in list(fig.legends):
        lg.remove()
    lg = fig.legend(handles=handles, loc="upper center",
                    bbox_to_anchor=(0.5, LEGEND_Y), ncol=len(handles), frameon=False,
                    fontsize=LEGEND_FS, borderaxespad=0, handlelength=2.4,
                    handletextpad=0.8, columnspacing=2.8)
    for t in fig.texts:
        if t.get_text() in _STIM_TITLES:
            t.set_position((t.get_position()[0], TITLE_Y))

    # GUARD. The legend must clear the top of every panel, or it is invisible.
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    lo = lg.get_window_extent(renderer=r).y0 / fig.bbox.height
    hi = max(a.get_position().y1 for a in fig.axes)
    print(f"[header] legend bottom {lo:.4f} vs highest panel top {hi:.4f} "
          f"-> clearance {lo - hi:+.4f}")
    assert lo > hi, ("the legend sits inside the panels and will be painted over; "
                     "raise LEGEND_Y or lower HEADER_TOP")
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
                     output_stem="figS24_cortex_arousal",
                     lfp_agg=LFP_AGG, schema=META["schema"], resp_keys=RESP_KEYS)

if not figs:
    raise SystemExit("render_figure produced no figure")
figA = tighten_header(relabel_legend(figs[0]))

# ── part A on its own ────────────────────────────────────────────────────────────────
# Kept, and kept FIRST, for two reasons: its PDF is the only VECTOR copy of the cortical
# plate (the joint figure below embeds rasters), and if the join ever fails the expensive
# half of this run is already on disk.
pngA = FIG_DIR / "figS24_cortex_arousal_partA.png"
pdfA = FIG_DIR / "figS24_cortex_arousal_partA.pdf"
figA.savefig(pngA, dpi=300, bbox_inches="tight")
figA.savefig(pdfA, bbox_inches="tight")
print(f"\nSaved: {pngA}\nSaved: {pdfA}")

# ============================================================================
# part B, and the join  (folded in 2026-11-26)
# ============================================================================
# WHY THE JOIN IS RASTER. render_figure builds and owns its own Figure and cannot be
# handed a sub-gridspec; part B is a free-standing composite with its own canvas. Neither
# can draw into the other, and there is no pypdf/PyMuPDF in this environment to compose
# the two vector pages. So they are joined as images -- but at EXACT 1:1 pixel scale, so
# nothing is resampled:
#
#   part A is 17.8 in wide at 300 dpi = W px. Part B is drawn for a 9.6 in canvas, so it
#   is re-rendered at dpi = W / 9.6, which gives it the same W. Raising dpi scales a
#   matplotlib figure UNIFORMLY -- type, line widths and markers together -- whereas
#   enlarging figsize would hold point sizes fixed and shrink the type relative to the
#   plate. The two are then pasted into a canvas of exactly their combined pixel size at
#   300 dpi, so interpolation="none" is honest rather than hopeful.
#
# TYPE ON THE PAGE. The joint figure is 17.8 in wide, the same as part A alone, so at the
# 7.3 in supplementary width the reduction is still 0.41x and part A's type prints exactly
# as it did before the join. Part B's 9.2 pt key prints at 9.2 x 1.854 x 0.41 = 7.0 pt,
# which is why it was sized that way.
#
# WHAT IT COSTS. ~17.8 x 43.6 in; at 7.3 in wide that is ~17.9 in tall, about 1.6 pages.
# That is what "one figure" means at these two parts' sizes; the alternative is shrinking
# part A, which is a different decision.
import io as _io

from PIL import Image as _Image
_Image.MAX_IMAGE_PIXELS = None      # the joint plate is ~70 Mpx; Pillow warns at 89

JOIN_GAP_IN = 0.55                  # white band between the parts, in canvas inches
JOIN_LETTER_FS = 34                 # part A carries no letter of its own; part B is B-E
JOIN_LETTER_PAD_IN = 0.18
PART_B_SRC = _P(__file__).resolve().parent / "_figS24_partB.py"


def _fig_to_array(fig, **savekw):
    buf = _io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white", **savekw)
    buf.seek(0)
    return np.asarray(_Image.open(buf).convert("RGB"))


def build_part_b(target_w_px):
    """Exec part B and re-render it at the dpi that makes it exactly target_w_px wide."""
    ns = {"__name__": "_figS24_partB"}
    exec(compile(PART_B_SRC.read_text(), str(PART_B_SRC), "exec"), ns)
    figB = ns["fig"]
    w_in, h_in = figB.get_size_inches()
    dpi = target_w_px / w_in
    # bbox_inches is deliberately NOT "tight": a tight box crops to the ink and breaks the
    # exact width, which is the one thing this function exists to guarantee.
    arr = _fig_to_array(figB, dpi=dpi)
    plt.close(figB)
    print(f"[part B] rebuilt at {dpi:.1f} dpi -> {arr.shape[1]}x{arr.shape[0]} px "
          f"(from {w_in:.2f} x {h_in:.2f} in)")
    if arr.shape[1] != target_w_px:     # rounding; pad/crop rather than resample
        arr = (arr[:, :target_w_px] if arr.shape[1] > target_w_px else
               np.pad(arr, ((0, 0), (0, target_w_px - arr.shape[1]), (0, 0)),
                      constant_values=255))
    return arr


a = _fig_to_array(figA, dpi=300, bbox_inches="tight")
plt.close(figA)
W = a.shape[1]
print(f"[part A] {W}x{a.shape[0]} px")
b = build_part_b(W)

_gap = int(round(JOIN_GAP_IN * 300))
H = a.shape[0] + _gap + b.shape[0]
canvas = np.full((H, W, 3), 255, dtype=np.uint8)
canvas[: a.shape[0]] = a
canvas[a.shape[0] + _gap:] = b

fig = plt.figure(figsize=(W / 300, H / 300), dpi=300)
_ax = fig.add_axes([0, 0, 1, 1])
_ax.imshow(canvas, interpolation="none")
_ax.set_axis_off()
# Part A has no letter of its own -- render_figure never drew one, because until the join
# it was the whole figure. Part B already carries B-E.
_pad = JOIN_LETTER_PAD_IN * 300
_ax.text(_pad, _pad, "A", fontsize=JOIN_LETTER_FS, fontweight="bold", color="#1a1a1a",
         va="top", ha="left")

png = FIG_DIR / "figS24_cortex_arousal.png"
pdf = FIG_DIR / "figS24_cortex_arousal.pdf"
fig.savefig(png, dpi=300, facecolor="white")
fig.savefig(pdf, dpi=300, facecolor="white")
plt.close(fig)
print(f"\njoint figure {W} x {H} px = {W/300:.1f} x {H/300:.1f} in at 300 dpi")
print(f"  printed at 7.3 in wide -> {7.3*H/W:.1f} in tall ({7.3*H/W/11:.2f} pages)")
print(f"\nSaved: {png}\nSaved: {pdf}")
