"""
Fig S25 - firing-rate headroom and sensory discriminability in REM.

Two pages, five panels. Page one:

    A  pre-stimulus rate against each neuron's own sustained ceiling, ranked, split by
       putative excitatory and inhibitory type
    B  REM occupancy per area as ridgelines, with the fraction exceeding each neuron's
       wake-evoked MEAN response. NOT the wake peak: the reference was changed to the
       mean so that the right-hand histogram and the per-area ticks answer the same
       question (see the comment on _satf_state). The in-figure labels say MEAN; this
       docstring was the last place still saying "peak".

Page two, relabelled A-C in the submitted figure:

    C  heatmaps ordered by intrinsic crowding
    D  wake-evoked against REM pre-stimulus firing, responders (Di) and non-responders
       (Dii); the diagonal is signal = noise and below it the drive is buried
    E  single-neuron d' and AUROC oriented to the preferred wake direction, and their
       dose-response to the crowding index

THE CLAIM AND ITS STATISTIC. This figure carries the crowding claim: that REM intrinsic
firing occupying the sensory-response range is what costs discriminability. The panels
show medians, bootstrap CIs and a decile dose-response, which read the SHAPE of that
relation; the inference belongs on the continuous variable with the nesting respected,
and lives in code/analysis/15_crowding_lmm.R:

    REM discriminability ~ C + wake discriminability + tier + wake latency
                           + (1 | animal/session/probe)

fitted for AUROC and for d'. Crowding survives adjustment for wake discriminability -
the obvious confound, since neurons that discriminate better in wake have more to lose -
and neither latency nor tier carries the effect. Panel E reads that contrast.

HARVESTED 2026-11-02 from notebooks/revision_reply/04_rem_crowding/rem_dprime.ipynb,
cells 42-52. The notebook kept five standalone panel cells plus a composite that read
its own .ipynb off disk, sliced each panel out by a `# @PANEL_X` marker and re-rooted
its gridspec into a row. That indirection existed because the notebook held two copies
that could drift apart; a script holds one, so the slicing is done here once, at harvest
time, and the result written out. The _Row proxy is kept verbatim: it is what lets each
panel keep its own layout code while drawing into a row of the shared figure.

Cohort: DISCO_COHORT, applied by the shared builds this file bootstraps.

Inputs:
  <revision>/rem_ceiling/per_neuron_state.parquet
  <revision>/empirical_dprime_full.parquet   (code/preprocessing/build_empirical_dprime.py)
  data/processed/df_responders.parquet
  <r_stats>/crowding/crowding_contrasts.csv  (code/analysis/15_crowding_lmm.R)

Outputs:
  figures/<artifact>/figS25_rem_headroom.{png,pdf}        panels A-B
  figures/<artifact>/figS25_rem_headroom_cont.{png,pdf}   panels C-E
"""

# ═══ PANEL A — standalone ══════════════════════════════════════════════════
# Same code as the composite (cell 2); only the gridspec is re-rooted to its own
# figure, so this panel can be rendered and tweaked on its own.
if "ensure_perneuron" not in globals():        # cold kernel: load the shared builds
    # repo-relative, NOT absolute: this has to run on a clone. _shared_builds.py is a
    # plain module that happens to live in the notebook tree; it is tracked for exactly
    # this reason even though the .ipynb files around it are not.
    from pathlib import Path as _PP
    _SB = (_PP(__file__).resolve().parents[2]
           / "notebooks/revision_reply/04_rem_crowding/_shared_builds.py")
    exec(open(_SB).read(), globals())
ensure_raw()
ensure_perneuron()

# ============================================================================
# shared preamble: builders, data prep, panel-label helper
# ============================================================================
def _smooth(v, win):
    """rolling mean that IGNORES NaN. uniform_filter1d propagates them, and with a
    291-sample window 78 scattered NaNs turned the whole NREM trace into NaN."""
    return (pd.Series(np.asarray(v, float))
              .rolling(win, center=True, min_periods=max(1, win//8)).mean().to_numpy())
# ══════════ REM figure · A ladder · B bellies · C d′ heatmap · D signal/noise ══════════
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import config as _cfg
from config import FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)
import os, glob, json as _json, warnings
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpecFromSubplotSpec
from scipy.ndimage import uniform_filter1d, gaussian_filter1d
from scipy.stats import gaussian_kde
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.collections import LineCollection
_TM_M = {"cortex":"o","thalamus":"D","brainstem":"^","other":"."}
warnings.filterwarnings("ignore")

MANx = str(_P(__file__).resolve().parents[3])
DISx = str(_P(__file__).resolve().parents[2])

# MIXED ACROSS THE ARTIFACT AXIS, and it says so. Only per_neuron_state has a masked
# build; empirical_dprime_full is artifact-INVARIANT by measurement (d' recomputed from
# corrected and uncorrected histograms was identical on 30 probes, max|diff| 0.0, because
# its windows end at 150 ms and the edit starts at 197.5 ms), the CCG labels are
# invariant because they read spikes from the sorting, and the max_fr lookups have no
# masked build at all. _art() resolves each where it exists and prints what it chose.
_PROV = {}


def _art(name):
    cand = _P(_cfg.REVISION_OUT) / name
    if cand.exists():
        _PROV[name] = ("masked" if str(_cfg.REVISION_OUT) != str(_cfg.SHARED_REVISION_OUT)
                       else "raw")
        return str(cand)
    _PROV[name] = "raw (no masked build)"
    return str(_P(_cfg.SHARED_REVISION_OUT) / name)


REVx = str(_cfg.SHARED_REVISION_OUT)      # only for paths _art() has not been applied to
# config is imported once, at the top of this file
EXC, INH, WK = "#3B6EA5", "#C7382D", "#3A3A3A"
CEIL_COL = "maxfr_2000ms_p999"          # 2 s sustained ceiling, as in rem_ceiling_plots

# ── ceiling + occupancy, same construction as rem_ceiling_plots.ipynb ──
_tab = _cfg.select_cohort(pd.read_parquet(_art("rem_ceiling/per_neuron_state.parquet")))
_s = pd.read_csv(_art("max_fr_lookup.csv"))
_l = pd.read_csv(_art("max_fr_lookup_long.csv"))
_mx = _s.merge(_l.drop(columns=[c for c in ["n_spikes","mean_fr"] if c in _l.columns]),
               on=["subject_expt_probe","cluster_ids"], how="outer")
D = _tab.merge(_mx[["subject_expt_probe","cluster_ids",CEIL_COL]],
               on=["subject_expt_probe","cluster_ids"], how="left")
D = D.rename(columns={CEIL_COL:"ceiling"})
D = D[(D.ceiling > 1) & (D.baseline > 0.05)].copy()
D["occ"] = 100*D.baseline/D.ceiling

# ── E/I: FSI for cortex, Lozano CCG for brainstem ──
_fsi = _json.load(open(f"{DISx}/data/processed/fsi_clusters.json"))
FSI = {k:set(int(x) for x in v) for k,v in _fsi.items()}
LOZ = {}
for f in glob.glob(_art("brainstem_ei_lozano_v2/ALL_neuron_labels.csv")):
    _L = pd.read_csv(f); _L = _L[_L.ei.isin(["excitatory","inhibitory"])]
    LOZ.update({(r.sep,int(r.source)):("inh" if r.ei=="inhibitory" else "exc") for r in _L.itertuples()})
def ei_of(sep,cid,reg):
    if reg in CORTEX: return "inh" if int(cid) in FSI.get(sep,set()) else "exc"
    return LOZ.get((sep,int(cid)))
D["ei"] = [ei_of(s,c,g) for s,c,g in zip(D.subject_expt_probe,D.cluster_ids,D.region_base)]

NK = ["subject_expt_probe","cluster_ids"]
_w = D[D.state=="W"].groupby(NK).agg(ceiling=("ceiling","first"), wpk=("evoked_pk","max"),
                                     wmn=("evoked_mn","max"), reg=("region_base","first"),
                                     ei=("ei","first")).reset_index()
_occ = D.pivot_table(index=NK, columns="state", values="occ").reset_index()
L = _w.merge(_occ, on=NK).dropna(subset=["W","R"])
L["wpk_pct"] = 100*L.wpk/L.ceiling      # wake MAX  evoked response, as % of ceiling
L["wmn_pct"] = 100*L.wmn/L.ceiling      # wake MEAN evoked response, as % of ceiling
WAKE_MAX_EVK  = float(L.wpk_pct.median())
WAKE_MEAN_EVK = float(L.wmn_pct.median())
# tiers, so brainstem is represented rather than crowded out by cortex's much larger n
import sys as _sys; _sys.path.insert(0, f"{MANx}/revision")
try:    from regions import CORTEX_SET as _CX, BRAINSTEM_SET as _BS
except Exception: _CX, _BS = set(CORTEX), set()
_TH = {"PO","MD","VPM","VPL","LD","LP","LGd","LGv","VAL","VM","PF","CL","CM","PCN",
       "PVT","RT","MGv","MGm","MGd","MH","LH"}
_SUBDIV = r"^(SC(dg|dw|ig|iw|op|sg|zo)|IC[cde])$"
def _tier(r):
    if r in _CX or r in set(CORTEX): return "cortex"
    if r in _TH: return "thalamus"
    import re as _re
    if r in _BS or _re.match(_SUBDIV, str(r)): return "brainstem"
    return "other"
L["tier"] = L.reg.map(_tier)
print(f"wake evoked as % of ceiling:  MAX {WAKE_MAX_EVK:.0f}%   MEAN {WAKE_MEAN_EVK:.0f}%")
print("  typed neurons per tier:", L[L.ei.notna()].tier.value_counts().to_dict())
print(f"ladder: {len(L):,} neurons | median occupancy  W {L.W.median():.1f}%  "
      f"N {L['N'].median():.1f}%  R {L.R.median():.1f}%")

# panel labels are placed from the axes' own bbox, so a title can never land on a plot
def _panel_label(axes, txt, color, dy=0.010, size=13):
    """big letter + short label; long sentences belong in the caption, not the figure"""
    ytop = max(a.get_position().y1 for a in axes)
    xlft = min(a.get_position().x0 for a in axes)
    _let, _rest = (txt.split("·", 1) + [""])[:2]
    fig.text(xlft - 0.030, ytop + dy, _let.strip(), fontsize=40, fontweight="bold",
             color="#111", ha="left", va="bottom")
    if _rest.strip():
        fig.text(xlft + 0.014, ytop + dy + 0.004, _rest.strip(), fontsize=19,
                 fontweight="bold", color=color, ha="left", va="bottom")


# ============================================================================
# composite machinery (notebook cell 52)
# ============================================================================
# how far the big letter sits above its panel. per panel, because the panels differ in
# what is at their top edge — a gap that clears B's ridge block lands on C's colourbar.
# raised for C/D/E: at 0.020 the panel title landed on the subplot titles
# dy is a FIGURE FRACTION, so it is only meaningful against the page height it was tuned
# on. Those heights were the five-panel pages: 56 * sum(_HR for that page) / sum(_HR all).
# When panel C was cut (2026-11-22) page two went 17.7 -> 10.3 inches and every fraction
# here became a ~40% smaller gap, dropping the panel-D title onto its own subplot titles.
# Keep the numbers as tuned and convert them to inches at draw time instead, so a panel
# can be added or removed without re-tuning: _DY_IN is the gap each label had on the page
# it was set on, and _dy_frac() turns it back into a fraction of whatever page is current.
_DY = {"A": 0.007, "B": 0.006, "C": 0.030, "D": 0.034, "E": 0.034}
_DY_PAGE_IN = {"A": None, "B": None, "C": None, "D": None, "E": None}   # filled below


def _dy_frac(orig, dy_default, fig_h):
    """dy for panel `orig`, rescaled from the page it was tuned on to this page."""
    tuned = _DY.get(orig, dy_default)
    ref_h = _DY_PAGE_IN.get(orig)
    if not ref_h or not fig_h:
        return tuned
    return tuned * (ref_h / float(fig_h))
_label_at_axes = _panel_label
_REMAP = {}          # set per figure below; letters are renumbered, dy stays keyed to the
                     # ORIGINAL panel because it tracks what sits at that panel's top edge
def _panel_label(axes, txt, color, dy=0.010, size=13):
    _orig = txt.strip()[:1]
    _new  = _REMAP.get(_orig, _orig)
    if _new == "":                      # unlettered panel: keep the title, drop the letter
        _rest = (txt.split("·", 1) + [""])[1].strip()
        if _rest:
            ytop = max(a.get_position().y1 for a in axes)
            xlft = min(a.get_position().x0 for a in axes)
            _d = _dy_frac(_orig, dy, fig.get_figheight())
            fig.text(xlft, ytop + _d + 0.004, _rest, fontsize=19,
                     fontweight="bold", color=color, ha="left", va="bottom")
        return
    _label_at_axes(axes, _new + txt.strip()[1:], color,
                   dy=_dy_frac(_orig, dy, fig.get_figheight()), size=size)

class _Row:
    """the real figure in everything except add_gridspec, which the panel calls with its
    own page margins and which here becomes a sub-gridspec of this panel's row."""
    _DROP = ("left", "right", "top", "bottom")
    def __init__(self, f, spec):
        object.__setattr__(self, "_f", f); object.__setattr__(self, "_s", spec)
    def add_gridspec(self, *a, **k):
        return GridSpecFromSubplotSpec(
            *a, subplot_spec=object.__getattribute__(self, "_s"),
            **{x: y for x, y in k.items() if x not in _Row._DROP})
    def __getattr__(self, n):
        return getattr(object.__getattribute__(self, "_f"), n)

# Split into two figures: A-B, then C-E renumbered A-C. The panel cells above remain the
# source of truth; only the grouping and the letters change here.
_HR = {"A": 0.78, "B": 6.20, "C": 1.35, "D": 0.78, "E": 1.10}
# Page two continues the paper's lettering rather than restarting it at A.
#
# PANEL C CUT 2026-11-22. It drew the wake/NREM/REM heatmaps of wake responders sorted by
# REM crowding and coloured by fraction of own absolute wake peak -- which is Fig. 5A.
# Both are built from the same ensure_perneuron() matrices with the same normalisation,
# the same crowding sort and the same colour meaning; fig 5 promoted it and restricted it
# to puff (13,024 neurons against this panel's 18,532 across stimuli). It was superseded
# there and never removed here, which is why the manuscript legend jumps (A),(B) to
# (D),(E) and nothing in the text ever cites S25C: the caption had already been written
# as though the panel were gone.
#
# The `_PANEL_SRC["C"]` block is LEFT IN PLACE, not deleted -- it is the all-stimulus
# version of a puff-only main-figure panel, so it is the thing to re-enable if the
# breadth is ever wanted. Re-adding "C" to the list below and restoring the identity
# remap is the whole change.
#
# D and E shift up one letter via _remap, so the figure has no missing letter. The two
# manuscript edits that go with this: MS P65 "fig. S25E" -> "fig. S25D", and the P311
# legend (D) -> (C), (E) -> (D).
_FIGS = [(["A", "B"],           {}),
         (["D", "E"],           {"D": "C", "E": "D"})]
_H_PER = 56 / sum(_HR.values())          # keep each panel the height it had in the old figure

# Page height each _DY value was tuned on: page one was A+B, page two was C+D+E, before
# the cut. Recorded here so _dy_frac() can rescale, rather than by re-tuning the numbers.
_DY_PAGE_IN.update({p: _H_PER * (_HR["A"] + _HR["B"]) for p in ("A", "B")})
_DY_PAGE_IN.update({p: _H_PER * (_HR["C"] + _HR["D"] + _HR["E"]) for p in ("C", "D", "E")})


# ── panel E statistics come from the R mixed models ──────────────────────────
# Until 2026-11-02 panel E showed medians and bootstrap CIs and nothing inferential,
# although it carries the paper's crowding claim. The fits live in
# code/analysis/15_crowding_lmm.R: a paired wake-vs-REM contrast per tier for Ei/Eii,
# and REM discriminability on the continuous crowding index, adjusted for wake
# discriminability, latency and tier, for Eiii/Eiv.
_S24_STATS = _P(_cfg.R_STATS) / "crowding" / "crowding_contrasts.csv"
if not _S24_STATS.exists():
    raise SystemExit(f"missing {_S24_STATS}\n  fit it first:\n"
                     "    python code/preprocessing/stage_crowding_for_r.py\n"
                     "    Rscript code/analysis/15_crowding_lmm.R")
_S24 = pd.read_csv(_S24_STATS)


def s24_stat(outcome, term):
    # (q, beta) for one term, or (nan, nan) if the model has none
    r = _S24[(_S24.outcome == outcome) & (_S24.term == term)]
    if r.empty:
        return float("nan"), float("nan")
    return float(r.iloc[0].q_fdr), float(r.iloc[0].estimate)


def stars(q):
    # house convention, as in figS19/figS27/figS28: a marker, never a number
    if not np.isfinite(q):
        return ""
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "n.s."


_PANEL_SRC = {}

_PANEL_SRC["A"] = r"""
# ══ A · absolute ceiling ladder — EXCITATORY | INHIBITORY, own y-scale each, no clipping ══
A = fig.add_gridspec(1, 2, wspace=0.22, left=.062, right=.972, top=0.772, bottom=0.106)
_axA = []
for cj, (ei_lab, ei_name, ei_col) in enumerate([("exc","EXCITATORY",INH),
                                                ("inh","INHIBITORY","#2E8B8B")]):
    Ls = L[L.ei == ei_lab].sort_values("ceiling").reset_index(drop=True)
    x  = np.arange(len(Ls)); win = max(31, (len(Ls)//40)*2+1)
    ax = fig.add_subplot(A[0, cj]); _axA.append(ax)
    ax.fill_between(x, 0, Ls.ceiling, color="#e9edf1", lw=0, label="demonstrated ceiling")
    ax.plot(x, Ls.ceiling, color="#9aa7b4", lw=0.8)
    for st, c in [("W",WK),("N",EXC),("R",INH)]:
        ax.scatter(x, Ls.ceiling*Ls[st]/100, s=0.8, alpha=.10, color=c, edgecolors="none")
        ax.plot(x, _smooth((Ls.ceiling*Ls[st]/100).values, win),
                color=c, lw=3.0, ls="-", zorder=4 if st=="N" else 3,
                label={"W":"Wake","N":"NREM","R":"REM"}[st])
    # linear Hz, own scale, capped at p99: with ylim=MAX only 44% of the excitatory axis
    # carries 99% of the data (a handful of cells run to 171 Hz). The count above the axis
    # is printed on the panel, so this is declared rather than silent.
    _p99 = float(np.percentile(Ls.ceiling, 99))
    _nab = int((Ls.ceiling > _p99).sum())
    ax.set_ylim(0, _p99*1.02)
    ax.set_xlim(0, len(Ls))
    ax.set_ylabel("absolute ceiling FR (Hz)", fontsize=15)
    ax.set_xlabel(f"{ei_name.lower()} neuron, ranked by its own ceiling", fontsize=14)
    ax.legend(fontsize=14.5, loc="upper left", ncol=2, framealpha=.9)
    ax.grid(alpha=.13)
    ax.set_title(f"{'Ai' if cj==0 else 'Aii'} · {ei_name}   (n = {len(Ls):,};  median REM "
                 f"{Ls.R.median():.0f}% of its ceiling)",
                 loc="left", fontsize=13, fontweight="bold", color=ei_col, pad=8)
_panel_label(_axA, "A · pre-stimulus rate vs own ceiling", "#111", dy=0.012)


"""

_PANEL_SRC["B"] = r"""
# ══ B · ridgelines — one stacked block per family, each with its own x-axis ═════════
CMAP_EXC = LinearSegmentedColormap.from_list("occ_e",
    ["#fdf0ee","#EEB7B1","#D9705F","#C7382D","#6E1D16"])
CMAP_INH = LinearSegmentedColormap.from_list("occ_i",
    ["#f2fbfa","#b3e3de","#5FBDB4","#2E8B8B","#12504f"])
XMAX = 110; MIN_A = 40
def _satf_state(sub, st):
    # compared against the wake MEAN evoked response (wmn_pct), matching the per-area
    # ticks. It was wpk_pct (the wake PEAK): a stronger claim, but then the heatmap and
    # the ticks answered different questions. This also drives _satR, so the row order
    # and the ridge colour saturation move with it.
    v = sub[[st, "wmn_pct"]].dropna()
    return float((v[st].values >= v.wmn_pct.values).mean()*100.0) if len(v) else np.nan
_cnt = L.groupby("reg").size()
_keep = [r for r in _cnt[_cnt >= MIN_A].index if _tier(r) in ("cortex","thalamus","brainstem")]
_satR = {r: _satf_state(L[L.reg == r], "R") for r in _keep}
SLO, SHI = min(_satR.values()), max(_satR.values())
_snorm = lambda x: float(np.clip((x - SLO)/max(SHI - SLO, 1e-9), 0.14, 1.0))
BLOCKS = [("CORTEX","cortex"), ("THALAMUS","thalamus"), ("BRAINSTEM","brainstem")]
BROWS  = {tk: sorted([r for r in _keep if _tier(r)==tk], key=lambda r: -_satR[r])
          for _,tk in BLOCKS}
# cortex carries a second (inhibitory) belly per row, so it needs proportionally more room
_hr = [len(BROWS["cortex"])*1.9, len(BROWS["thalamus"])*1.25,
       len(BROWS["brainstem"])*1.25]
Bg = fig.add_gridspec(3, 2, width_ratios=[3.05, 1], height_ratios=_hr,
                      hspace=0.16, wspace=0.03, left=.062, right=.972,
                      top=0.906, bottom=0.024)
xs = np.linspace(0, XMAX, 340)
def _ridge(ax, y, v, cmap, sat, sgn=+1, h=0.85, tick=None):
    v = np.asarray(v, float); v = v[(v > 0) & (v <= XMAX)]
    if len(v) < 8: return
    d_ = gaussian_kde(v, bw_method=0.28)(xs); d_ /= d_.max()
    ax.fill_between(xs, y, y + sgn*d_*h, color=cmap(_snorm(sat)), alpha=.93, lw=0, zorder=3)
    ax.plot(xs, y + sgn*d_*h, color="white", lw=0.8, zorder=4)
    # the tick is that row's OWN wake MEAN evoked response. The pooled MAX/MEAN rules
    # that used to span the panel are gone: one line across every area implied a shared
    # reference the areas do not have, and the MAX rule is not plotted at all now.
    t_ = float(np.median(v)) if tick is None or not np.isfinite(tick) else float(tick)
    ax.plot([t_]*2, [y, y+sgn*0.3*h], color="#1a1a1a", lw=1.3, zorder=5)
_axB = []
for bi, (BN, tk) in enumerate(BLOCKS):
    rws = BROWS[tk]; nb_ = len(rws)
    axR = fig.add_subplot(Bg[bi,0]); axH = fig.add_subplot(Bg[bi,1]); _axB += [axR, axH]
    for k_, r in enumerate(rws):
        y = nb_ - 1 - k_; sub = L[L.reg == r]
        if tk == "cortex":
            _ridge(axR, y, sub.loc[sub.ei=="exc","R"].values, CMAP_EXC, _satR[r], +1, 1.55,
                   tick=sub.loc[sub.ei=="exc","wmn_pct"].median())
            _ridge(axR, y, sub.loc[sub.ei=="inh","R"].values, CMAP_INH, _satR[r], -1, 1.55,
                   tick=sub.loc[sub.ei=="inh","wmn_pct"].median())
        else:
            _ridge(axR, y, sub["R"].values, CMAP_EXC, _satR[r], +1, 1.75,
                   tick=sub.wmn_pct.median())
    axR.axvline(100, color="#8a9098", lw=1.5, ls="--", zorder=30)
    axR.set_yticks(range(nb_))
    axR.set_yticklabels([f"{r}  ({int(_cnt[r])})" for r in rws[::-1]], fontsize=11)
    axR.set_ylim(-2.0, nb_ + 1.3); axR.set_xlim(-2, XMAX + 3)
    axR.set_xticks([0,25,50,75,100]); axR.set_xticklabels(["0","25%","50%","75%","100%"],
                                                          fontsize=12.5)
    axR.set_xlabel("REM pre-stimulus rate,  % of the neuron's own 2 s ceiling", fontsize=14)
    axR.set_ylabel(BN, fontsize=17, fontweight="bold", color="#111", labelpad=10)
    axR.grid(axis="y", visible=False); axR.grid(alpha=.12, axis="x")
    if bi == 0:      # only cortex is E/I-typed at scale, so the split is drawn there
        axR.legend(handles=[
            Line2D([0],[0], color="#C7382D", lw=9, alpha=.9, label="excitatory  (upward)"),
            Line2D([0],[0], color="#2E8B8B", lw=9, alpha=.9, label="inhibitory  (downward)"),
            Line2D([0],[0], color="#1a1a1a", lw=1.3, label="wake MEAN evoked (per area)")],
            fontsize=12, frameon=True, framealpha=.95, borderpad=0.8, loc="lower right")
    H = np.array([[_satf_state(L[L.reg==r], st) for st in ["W","N","R"]] for r in rws[::-1]])
    im = axH.imshow(H, cmap=CMAP_EXC, vmin=SLO, vmax=SHI, aspect="auto", origin="lower",
                    extent=(-0.5, 2.5, -0.5, nb_-0.5))
    for a_ in range(nb_):
        for b_ in range(3):
            axH.text(b_, a_, f"{H[a_,b_]:.0f}", ha="center", va="center", fontsize=10.5,
                     color="white" if H[a_,b_] > SLO+0.6*(SHI-SLO) else "#4a4a4a")
    axH.set_xticks(range(3)); axH.set_xticklabels(["W","N","R"], fontsize=12.5,
                                                  fontweight="bold")
    for tkk, c_ in zip(axH.get_xticklabels(), [WK, EXC, INH]): tkk.set_color(c_)
    axH.set_yticks([]); axH.set_ylim(-2.0, nb_ + 1.3); axH.grid(False)
    axH.set_xlabel("% past own\nwake MEAN evoked", fontsize=11)
    if bi == 0:
        cb = fig.colorbar(im, ax=axH, fraction=.05, pad=.05)
        cb.set_label("% past own wake MEAN evoked", fontsize=11); cb.outline.set_visible(False)
    # pooled MAX/MEAN rules are gone; report the per-tier wake MEAN evoked, which
    # is what the per-area ticks now mark. (_mx higher up is a DataFrame, so the
    # old line failed in DataFrame.__format__ rather than raising NameError.)
    _tier_mn = float(L.loc[L.reg.isin(rws), "wmn_pct"].median())
    print(f"   {BN}: {nb_} areas | wake MEAN evoked {_tier_mn:.0f}% of ceiling")
_panel_label(_axB, "B · REM occupancy per area", "#111", dy=0.012)


"""

_PANEL_SRC["C"] = r"""
# ══ C · heatmaps ordered by INTRINSIC CROWDING, with the d′ and AUROC strips ══
_bW  = Wm.loc[:,pre].mean(axis=1)
_pk  = (Wm.sub(_bW,axis=0)).loc[:,band].max(axis=1)
_sel = _pk.groupby(level=["probe","cluster_ids"]).idxmax().values
_absPk = Wm.loc[:,band].max(axis=1)
_keepN = [k for k in _sel if k in set(RAWm["W"].index)]
RN   = {k: v.loc[_keepN] for k,v in RAWm.items()}
FRc  = {k: (RN[k].div(_absPk.reindex(RN[k].index),axis=0)).values for k in ["W","N","R"]}
_crowd = np.nanmean(FRc["R"][:, pre], axis=1)
_o   = np.argsort(-_crowd); NN = len(_o); CMAX = 1.15
_dsn = {k: pd.Series(np.asarray(v), index=idxord) for k,v in [("W",dWa),("R",dRa)]}
_ordn = RN["R"].index[_o]
DS = np.c_[_dsn["W"].reindex(_ordn).values, _dsn["R"].reindex(_ordn).values]
AU = None
try:
    _e = _cfg.select_cohort(pd.read_parquet(_art("empirical_dprime_full.parquet")), "probe")
    if "auroc" in _e.columns:
        AU = (_e[_e.state.isin(["W","N","R"])]
                .pivot_table(index=["probe","cluster_ids","stimulus"], columns="state",
                             values="auroc"))
        print(f"  AUROC available: {len(AU):,} neuron-stimuli")
    else: print("  AUROC not built yet -> d′ strip only")
except Exception as _ex: print("  AUROC unavailable:", _ex)
_wr = [1,1,1,0.024]        # d′/AUROC strips moved to row E
Cg = fig.add_gridspec(1, len(_wr), width_ratios=_wr, wspace=0.075, left=.062, right=.972, top=0.816, bottom=0.079)
a0 = None; _axC = []
for jx,(k,lab,c_) in enumerate([("W","WAKE",WK),("N","NREM",EXC),("R","REM",INH)]):
    ax = fig.add_subplot(Cg[0,jx], sharey=a0) if a0 is not None else fig.add_subplot(Cg[0,jx])
    if a0 is None: a0 = ax
    _axC.append(ax)
    im2 = ax.imshow(np.clip(uniform_filter1d(FRc[k][_o],5,axis=1,mode="nearest"),0,CMAX),
                    aspect="auto", cmap="magma",
                    extent=[times[0]*1000,times[-1]*1000,NN,0], vmin=0, vmax=CMAX)
    ax.axvline(0, color="w", ls=":", lw=1.0)
    ax.set_title(lab, fontsize=14, fontweight="bold", pad=5, color=c_)
    ax.set_xlabel("time from stimulus (ms)", fontsize=13.5)
    _mb = float(np.nanmedian(np.nanmean(FRc[k][:,pre],axis=1)))
    ax.text(.985,.985,f"median resting {_mb:.2f}",transform=ax.transAxes,ha="right",
            va="top",fontsize=14.5,color="w",fontweight="bold")
    if jx==0: ax.set_ylabel(f"neurons (n={NN:,}), most crowded in REM at top", fontsize=13.5)
    else: ax.tick_params(labelleft=False)
cb2 = fig.colorbar(im2, cax=fig.add_subplot(Cg[0,3]))
cb2.set_label("fraction of own absolute wake peak", fontsize=8.0)
_panel_label(_axC, "C · wake responders, ranked by REM crowding", "#111", dy=0.012)


"""

_PANEL_SRC["D"] = r"""
# ══ D · signal vs noise, responders | non-responders ══
_rr = (D[D.state=="R"].groupby(NK).is_responder.max().rename("rem_resp").reset_index())
_wr = (D[D.state=="W"].groupby(NK).is_responder.max().rename("wake_resp").reset_index())
S = L.merge(_rr, on=NK, how="left").merge(_wr, on=NK, how="left")
S["rem_resp"]=S.rem_resp.fillna(0).astype(int); S["wake_resp"]=S.wake_resp.fillna(0).astype(int)
S["noise"]  = S.ceiling*S.R/100
S["signal"] = (S.wpk - S.ceiling*S.W/100).clip(lower=0.01)
CT_EXC, CT_INH = "#C7382D", "#2E8B8B"      # same convention as panel B's bellies
Dg = fig.add_gridspec(1, 2, wspace=0.16, left=.062, right=.972, top=0.772, bottom=0.106)
lim=(0.05,200); BUR={}
for pi,(rr,ttl) in enumerate([(1,"REM responders"),(0,"REM non-responders")]):
    ax = fig.add_subplot(Dg[0,pi])
    ax.fill_between(lim, lim[0], lim, color=INH, alpha=.06, lw=0)
    ax.plot(lim, lim, ls="--", color="#3a3a3a", lw=1.3)
    for ei_lab,c in [("exc", CT_EXC), ("inh", CT_INH)]:
        s_=S[(S.ei==ei_lab)&(S.rem_resp==rr)]
        if len(s_)<5: continue
        ax.scatter(s_.noise.clip(*lim), s_.signal.clip(*lim), s=6, alpha=.20, color=c,
                   edgecolors="none")
        ax.scatter([s_.noise.median()],[s_.signal.median()], s=230, marker="D", color=c,
                   edgecolors="white", linewidth=1.8, zorder=6)
        BUR[(ei_lab,rr)] = 100*np.mean(s_.noise > s_.signal)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xlabel("REM pre-stimulus firing (Hz)", fontsize=14)
    ax.set_ylabel("wake-evoked firing (Hz)", fontsize=14)
    ax.text(55,0.10,"BURIED ZONE",fontsize=13.5,fontweight="bold",color=INH,ha="center")
    _s2 = S[S.rem_resp==rr]
    _nb = _s2[_s2.noise<=_s2.signal]
    _lh = []
    for _el, _c in [("exc", CT_EXC), ("inh", CT_INH)]:
        _n = len(S[(S.ei==_el) & (S.rem_resp==rr)])
        _lh.append(Line2D([0],[0], marker="o", color="none", markerfacecolor=_c,
                          markersize=7, label=f"excitatory  (n={_n:,})" if _el=="exc"
                          else f"inhibitory  (n={_n:,})"))
    _lh.append(Line2D([0],[0], marker="D", color="none", markerfacecolor="#555",
                      markeredgecolor="w", markersize=9, label="group median"))
    _lh.append(Line2D([0],[0], ls="--", color="#3a3a3a", lw=1.3, label="signal = noise"))
    _lh.append(Patch(facecolor=INH, alpha=.10, label="buried: noise > signal"))
    ax.legend(handles=_lh, fontsize=14.5, loc="upper left", framealpha=.93, borderpad=0.6)
    ax.set_title(f"{_REMAP.get('D','D')}{'i' if pi==0 else 'ii'} · {ttl}", loc="left",
                 fontsize=13, fontweight="bold", color="#111", pad=8)
    ax.grid(alpha=.13, which="both")



"""

_PANEL_SRC["E"] = r"""
# ══ E · discriminability, and its dose-response to crowding ════════════════════════
# Population defined ENTIRELY in wake (is_responder in W) and oriented to the wake
# preferred direction, so REM never sets the sign. Ei/Eii show every such neuron in wake
# vs REM; Eiii/Eiv show the same neurons against the CROWDING INDEX
#     C = (FR_pre^REM - FR_pre^Wake) / (FR_evk^Wake - FR_pre^Wake)
# i.e. REM's spontaneous firing expressed in units of that neuron's OWN sensory response:
# C=1 means resting activity has reached the level the stimulus normally produces.
# Restricted there to positive wake responders (>0.5 Hz) and C>=0, since the denominator
# is meaningless otherwise and C<0 is the opposite of crowding.
CT_CX, CT_BS = "#2E8B8B", "#7B4FA8"          # cortex teal, brainstem purple
Eg = fig.add_gridspec(1, 4, wspace=0.34, left=.062, right=.972, top=0.798, bottom=0.090)
axV1, axV2, axD1, axD2 = [fig.add_subplot(Eg[0, q]) for q in range(4)]
_MINTR, _MINRESP = 5, 0.5
_ed = _cfg.select_cohort(pd.read_parquet(_art("empirical_dprime_full.parquet")), "probe")
_ed = _ed[_ed.n >= _MINTR]
_KK = ["probe","cluster_ids","stimulus"]
_rr = pd.read_parquet(f"{DISx}/data/processed/df_responders.parquet",
        columns=["subject_expt_probe","cluster_ids","stimulus","state","is_responder"]
      ).rename(columns={"subject_expt_probe":"probe"})
_wr2 = _rr[_rr.state=="W"][_KK+["is_responder"]].drop_duplicates()
def _tierE(r):
    if r in _CX or r in set(CORTEX): return "cortex"
    if r in _BS or _re_.match(r"^(SC(dg|dw|ig|iw|op|sg|zo)|IC[cde])$", str(r)): return "brainstem"
    return None
import re as _re_

TI = [("CORTEX","cortex",CT_CX), ("BRAINSTEM","brainstem",CT_BS)]
_rs = np.random.RandomState(0)
for mi,(MET,CHc,MN) in enumerate([("emp_dp_pooled",0.0,"d′"), ("auroc",0.5,"AUROC")]):
    _w = _ed[_ed.state=="W"][_KK+[MET,"mu_pre","mu_evk","signal","region"]].rename(
            columns={MET:"vW","mu_pre":"preW","mu_evk":"evkW"})
    _r = _ed[_ed.state=="R"][_KK+[MET,"mu_pre"]].rename(columns={MET:"vR","mu_pre":"preR"})
    Z = _w.merge(_r, on=_KK).merge(_wr2, on=_KK)
    Z = Z[Z.is_responder == True].dropna(subset=["vW","vR"]).copy()
    _fl = (Z.signal < 0).values
    Z["vW"] = np.where(_fl, (1-Z.vW) if MET=="auroc" else -Z.vW, Z.vW)
    Z["vR"] = np.where(_fl, (1-Z.vR) if MET=="auroc" else -Z.vR, Z.vR)
    Z["tier"] = Z.region.map(_tierE); Z = Z[Z.tier.notna()]
    # ---- violins: every wake responder, wake vs REM ----
    axv = [axV1, axV2][mi]
    _allv = np.r_[Z.vW.values, Z.vR.values]
    _lo, _hi = np.nanpercentile(_allv, 0.5), np.nanpercentile(_allv, 99.5)
    _cl = lambda v: np.clip(v, _lo, _hi)
    for ti,(TN,tk,tc) in enumerate(TI):
        zz = Z[Z.tier==tk]
        for jj,(v,_sc,lab) in enumerate([(zz.vW.values,"#1a1a1a","WAKE"),
                                          (zz.vR.values,"#C7382D","REM")]):
            p = ti*2.5 + jj*0.95
            pc = axv.violinplot(_cl(v), positions=[p], widths=.82, showextrema=False)
            for b_ in pc["bodies"]:
                b_.set_facecolor(_sc); b_.set_alpha(.42); b_.set_edgecolor(_sc); b_.set_lw(1.8)
            h_,e_ = np.histogram(_cl(v), bins=70)
            k_ = np.clip(np.digitize(_cl(v), e_)-1, 0, len(h_)-1)
            axv.scatter(p + _rs.uniform(-1,1,len(v))*.33*np.sqrt(h_[k_]/max(h_.max(),1)),
                        _cl(v), s=1.2, c=_sc, alpha=.22, lw=0, rasterized=True, zorder=3)
            md = float(np.median(v))
            axv.plot([p-.40,p+.40],[md]*2, color="#111", lw=2.8, zorder=6, solid_capstyle="butt")
            axv.annotate(f"{md:.3f}", (p,md), textcoords="offset points", xytext=(0,8),
                         ha="center", fontsize=13, fontweight="bold", zorder=7)
        # paired wake-vs-REM contrast for this tier, from the LMM
        _q, _ = s24_stat("dprime" if mi == 0 else "AUROC",
                         f"state_REM_vs_wake:{tk}")
        _st = stars(_q)
        if _st:
            _yb = _hi - (_hi - _lo) * 0.05
            axv.plot([ti*2.5, ti*2.5 + 0.95], [_yb]*2, color="#111", lw=1.4, zorder=8)
            axv.text(ti*2.5 + 0.475, _yb, _st, ha="center", va="bottom",
                     fontsize=15, fontweight="bold", color="#111", zorder=8)
    axv.axhline(CHc, color="#555", ls="--", lw=1.7)
    axv.set_xticks([0,0.95,2.5,3.45])
    axv.set_xticklabels(["WAKE","REM","WAKE","REM"], fontsize=13, fontweight="bold")
    axv.set_ylim(_lo,_hi); axv.set_xlim(-.7,4.15)
    axv.set_ylabel(f"{MN}, oriented to wake", fontsize=14)
    axv.text(0.48,1.015,"CORTEX",transform=axv.get_xaxis_transform(),ha="center",
             fontsize=14,fontweight="bold",color=CT_CX)
    axv.text(2.98,1.015,"BRAINSTEM",transform=axv.get_xaxis_transform(),ha="center",
             fontsize=14,fontweight="bold",color=CT_BS)
    axv.set_title(f"{_REMAP.get('E','E')}{'i' if mi==0 else 'ii'} · {MN} — every wake responder",
                  loc="left", fontsize=15, fontweight="bold", color="#111", pad=20)
    axv.grid(alpha=.15, axis="y"); axv.spines[["top","right"]].set_visible(False)
    # ---- dose-response against crowding ----
    Z["Cidx"] = (Z.preR - Z.preW)/(Z.evkW - Z.preW)
    Zc = Z[(Z.signal > _MINRESP) & np.isfinite(Z.Cidx) & (Z.Cidx >= 0)].copy()
    axd = [axD1, axD2][mi]
    for TN,tk,tc in TI:
        zz = Zc[Zc.tier==tk]
        if len(zz) < 300: continue
        q = pd.qcut(zz.Cidx, 10, labels=False, duplicates="drop")
        xs_, ys_, lo_, hi_ = [], [], [], []
        for b_ in sorted(pd.unique(q)):
            g_ = zz[q==b_]; v = g_.vR.values
            bs = [np.median(np.random.RandomState(t_).choice(v,len(v),replace=True))
                  for t_ in range(200)]
            xs_.append(g_.Cidx.median()); ys_.append(np.median(v))
            lo_.append(np.percentile(bs,2.5)); hi_.append(np.percentile(bs,97.5))
        xi = np.arange(len(ys_))
        axd.errorbar(xi, ys_, yerr=[np.array(ys_)-lo_, np.array(hi_)-ys_], fmt="-o",
                     color=tc, lw=2.8, ms=8, capsize=3.5, label=f"{TN} (n={len(zz):,})")
        _xl = [f"{v:.2f}" for v in xs_]
    axd.axhline(CHc, color="#2b6cb0", ls="--", lw=1.8)
    axd.text(0.02, CHc, "  chance — no discriminability", transform=axd.get_yaxis_transform(),
             fontsize=12, color="#2b6cb0", va="bottom", ha="left", fontweight="bold")
    _c1 = float(np.interp(1.0, xs_, xi))
    axd.axvline(_c1, color="#555", ls=":", lw=1.8)
    axd.text(_c1, axd.get_ylim()[1], " C=1", fontsize=9, color="#555", va="top",
             fontweight="bold")
    axd.set_xticks(xi); axd.set_xticklabels(_xl, fontsize=14.5, rotation=45)
    axd.set_xlabel("CROWDING INDEX C", fontsize=17, fontweight="bold")
    axd.set_ylabel(f"REM {MN}", fontsize=14)
    axd.legend(fontsize=12.5, frameon=False, loc="upper right")
    # the crowding coefficient from the LMM, which is what makes this a claim rather
    # than a shape: per 1 SD of C, adjusted for wake discriminability, latency and tier
    _qc, _bc = s24_stat("dprime" if mi == 0 else "AUROC", "Cz")
    _sc = stars(_qc)
    # The LMM COEFFICIENT used to be printed on its own line under this title
    # ("LMM -0.051 per SD of C ***"). Dropped 2026-11-22: table S13 panel B carries the
    # same two numbers to more precision (dprime -0.050660, q = 1.3e-11; AUROC -0.007390,
    # q = 4.3e-09), so the figure was restating a table. The STAR stays -- without it the
    # panel shows a downward trend with no sign it was tested at all.
    # It goes IN the title, not in a text() at y=1.015: a separate element there has to be
    # positioned against a title whose height depends on `pad` and on the figure height,
    # and it collided with the title the moment either changed. In the string it cannot.
    _st = f"{_REMAP.get('E','E')}{'iii' if mi==0 else 'iv'} · REM {MN} vs crowding"
    if np.isfinite(_bc) and _sc:
        _st += f"   {_sc}"
    axd.set_title(_st, loc="left", fontsize=15, fontweight="bold", color="#111", pad=20)
    axd.grid(alpha=.15, axis="y"); axd.spines[["top","right"]].set_visible(False)
    print(f"  E [{MN}]: {len(Z):,} wake responders | dose-response on {len(Zc):,} "
          f"(C>=0, wake response > {_MINRESP} Hz)")
_panel_label([axV1,axV2,axD1,axD2],
             "E · discriminability and its dose-response to crowding", "#111", dy=0.012)


"""

print("  " + _cfg.describe().splitlines()[0])
for _k, _v in sorted(_PROV.items()):
    print(f"  [{_v:22s}] {_k}")

_AXES = {}
_STEMS = ["figS25_rem_headroom", "figS25_rem_headroom_cont"]
for _fi, (_panels, _remap) in enumerate(_FIGS):
    _REMAP = _remap
    _hr = [_HR[_p] for _p in _panels]
    _fig = plt.figure(figsize=(21, _H_PER * sum(_hr))); _fig.patch.set_facecolor("white")
    G = _fig.add_gridspec(len(_panels), 1, height_ratios=_hr, hspace=0.52,
                          left=0.062, right=0.972, top=0.955, bottom=0.028)
    for _i, _p in enumerate(_panels):
        _n0 = len(_fig.axes)
        fig = _Row(_fig, G[_i])               # the name the panel code draws into
        exec(_PANEL_SRC[_p], globals())
        _AXES[_p] = _fig.axes[_n0:]
        print(f"  {_REMAP.get(_p, _p)} (was {_p}): {len(_AXES[_p])} axes")
    if "D" in _panels:
        _panel_label([a for a in _AXES["D"]], f"{_remap.get('D','D')} · signal vs noise", "#111")
    _png = FIG_DIR / f"{_STEMS[_fi]}.png"
    _pdf = FIG_DIR / f"{_STEMS[_fi]}.pdf"
    _fig.savefig(_png, dpi=200, bbox_inches="tight")
    _fig.savefig(_pdf, bbox_inches="tight")
    print(f"Saved: {_png}\nSaved: {_pdf}")
