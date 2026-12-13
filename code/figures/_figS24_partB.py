"""fig. S24 part B -- harvested 2026-11-26 from prestim_off_arousal_v3.ipynb.

EXEC'D, NOT IMPORTED: the composer reads the module-level 'fig' this leaves behind, the
same way the notebook cell above it does. Everything below the figure in the notebook --
plt.show(), the printed Wilcoxon, the drafted caption -- is cut here, because a producer
draws and the caption belongs in the manuscript.

Sized for a 9.6 in wide canvas. figS24_cortex_arousal.py re-renders it at the dpi
that makes its pixel width equal part A's, so the two stack without resampling.
"""
# %% fig. S24 PART B — fig. R4 of the response letter, moved into the manuscript ══════════
# "The data in R4 are important but not shown in the ms; you have a new figure for
#  REM/arousal trials, but not for NREM. Suggested: R4 becomes part B of S24."
#
# WHAT CHANGES FROM FIG. R4, AND WHAT DOES NOT.
#   The analysis does not change at all. Same two caches, same cohort filter, same
#   quintiles, same regions, same bands. This cell is cell 4 of this notebook with the
#   presentation moved into fig. S24's frame, so a reader can check the two side by side.
#
#   1. LETTERS SHIFT BY ONE. fig. S24 part A (the existing plate, cortical firing + LFP
#      by state and trial outcome) carries no internal letters -- it is a 9-area x
#      3-modality grid -- so it becomes a single panel A, and R4's A-E become B-F:
#          B  pre-stimulus delta -> P(arousal)      was R4A
#          C  the three family means                was R4B
#          D E F  cortex / thalamus / brainstem     was R4C-E
#   2. A DRAFT MARKER is printed top-left so this reads as part B while you look at it.
#      It is a draft marker only and does not belong in the producer -- the real figure
#      gets its part letter from the caption, not from ink on the plate.
#   3. THE CACHE BUILDS ARE DISARMED. Cell 4 falls back to subprocess.run() and rebuilds
#      arousal_psth_regions.parquet (~15 min) if it is missing. Here a missing cache
#      raises instead, so running this cell can never start a job.
#
# STATE COVERAGE -- the one honest mismatch between the two parts. Part A draws wake,
# NREM and arousal-from-NREM across flash, click and puff. Part B draws NREM against
# arousal-from-NREM, flash only (C-F). SHOW_WAKE below adds wake to B's traces if the
# cache carries it, so the two parts can be made to agree; it is OFF by default because
# that is what fig. R4 showed and what the response letter's text describes.
import os, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from scipy.stats import wilcoxon

if "REPO" not in globals():   # set already when this file is vendored into fig5_mechanism.py
    import os as _o
    from pathlib import Path as _P

    def _find_repo():
        """Repo root = the directory holding code/config.py. The checkout's name is irrelevant."""
        env = _o.environ.get("DISCO_REPO")
        if env:
            return _P(env).resolve()
        seeds = []
        _f = globals().get("__file__")
        if _f:
            seeds.append(_P(_f).resolve())
        seeds.append(_P.cwd().resolve())
        for seed in seeds:
            for cand in [seed, *seed.parents]:
                if (cand / "code" / "config.py").is_file():
                    return cand
        raise RuntimeError("Cannot locate the repo root: no code/config.py above this file or "
                           "the working directory. Set DISCO_REPO to your checkout.")

    REPO = str(_find_repo())
    MAN = str(_P(REPO).parent)      # manuscript/ -- holds the untracked revision/ tree
_DIS = REPO
if f"{_DIS}/code" not in sys.path: sys.path.insert(0, f"{_DIS}/code")
import cohort as _coh                                                   # noqa: E402
import config as _cfg                                                   # noqa: E402

DRAFT_MARKER = False     # the "fig. S24 · part B" header; it collided with the B
                         # letter, so it is off. True restores it.
SHOW_WAKE    = False     # True adds wake to C-F, matching part A's three states

# ── COHORT ───────────────────────────────────────────────────────────────────────────────
if _coh.COHORT == "published":
    raise RuntimeError("DISCO_COHORT=published needs session-level keys; these caches "
                       "carry `subject` only. Re-run with standard or extended.")
_KEEP = set(_coh.SUBJECTS) - set(_coh.EXCLUDED)

def _cohort_filter(df, col, tag):
    n0, a0 = len(df), df[col].nunique()
    out = df[df[col].astype(str).isin(_KEEP)].copy()
    drop = sorted(set(df[col].astype(str)) - _KEEP)
    print(f"  [cohort] {tag:<24} {a0:2} -> {out[col].nunique():2} animals, "
          f"{n0:,} -> {len(out):,} rows" + (f"   dropped {drop}" if drop else ""))
    return out

# ── ARTIFACT ─────────────────────────────────────────────────────────────────────────────
# RAW tree on purpose: the mask edits only ARTIFACT_WIN_S, which is post-stimulus. B is a
# pre-stimulus quantity; C-F are flash, and the 200-220 ms step is the click/puff driver
# turning off, which flash never has.
_AW = _cfg.ARTIFACT_WIN_S
assert _AW[0] > 0, f"artifact window {_AW} is not post-stimulus; the premise below fails"
DELTA = f"{MAN}/revision/outputs/rebuttal_cache/prestim_delta_windows.parquet"
PSTH  = f"{MAN}/revision/outputs/rebuttal_cache/arousal_psth_regions.parquet"
for _p in (DELTA, PSTH):
    if not os.path.exists(_p):
        raise FileNotFoundError(
            f"{_p} is missing. Cell 4 would rebuild it (~15 min); this cell will not "
            f"start a job. Build it deliberately, then re-run.")

DCOL = "abs_w4"          # ABSOLUTE delta, -4.0..-0.05 s (the 0.95 s window could not
                         # resolve the 0.5-1 Hz SO at a 100 Hz LFP and flipped sign).
PS_N, PS_A, PS_W = "#1f77b4", "#E67E22", "#444444"   # matches fig3_psth_arousal / part A
C_N, INK, GREY = "#3B6FA8", "#1a1a1a", "#c9ced4"
MINC, NQ, NREG = 12, 5, 6
SHARE_Y_IN_ROW = False

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom",
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.linewidth": .6, "figure.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False})

print(f"[cohort] DISCO_COHORT={_coh.COHORT} -> {len(_KEEP)} animals eligible")

# ── B: pre-stimulus delta -> arousal ─────────────────────────────────────────────────────
dl = _cohort_filter(pd.read_parquet(DELTA), "subject", "prestim_delta")
dl["dq"] = dl.groupby("subject")[DCOL].transform(
    lambda s: pd.qcut(s, NQ, labels=range(1, NQ + 1), duplicates="drop"))
A = dl.groupby(["subject", "dq"], observed=True).arousal.agg(["mean", "size"]).reset_index()
A = A[A["size"] >= MINC]

# ── D-F: evoked response by region ───────────────────────────────────────────────────────
P = pd.read_parquet(PSTH)
print(f"  [states] cache carries: {sorted(P.state.astype(str).unique())}")
P = P[P.stimulus == "flash"]
P = _cohort_filter(P, "animal", "arousal_psth_regions")
COARSE = {"MB", "P", "MY", "HB", "BS", "TH", "HPF", "CB", "PAL", "CP", "SF"}
P = P[~P.region_base.isin(COARSE)].copy()
P["reg"] = np.where(P.region_base.str.startswith("SC"), "SC", P.region_base)
P["_w"] = P.fr_bs * P.n_neurons
P = (P.groupby(["family", "reg", "animal", "stimulus", "state", "bin_time"], observed=True)
       .agg(_w=("_w", "sum"), n_neurons=("n_neurons", "sum")).reset_index())
P["fr_bs"] = P._w / P.n_neurons
cov = P.groupby(["family", "reg"]).agg(na=("animal", "nunique"),
                                       nn=("n_neurons", "max")).reset_index()
PICK = {f: (cov[cov.family == f].sort_values(["na", "nn"], ascending=False)
              .reg.head(NREG).tolist()) for f in ["cortex", "thalamus"]}
PICK["brainstem"] = ["SC", "MRN", "PAG", "APN", "SNr", "VTA"]
FAMLAB = {"cortex": "CORTEX", "thalamus": "THALAMUS", "brainstem": "BRAINSTEM"}

_WSTATES = [s for s in ("W", "Wake") if s in set(P.state.astype(str))]
TRACES = [("N", PS_N), ("Arousal from N", PS_A)]
if SHOW_WAKE and _WSTATES: TRACES = [(_WSTATES[0], PS_W)] + TRACES
elif SHOW_WAKE: print("  [wake] SHOW_WAKE=True but the cache carries no wake rows -- skipped")

def _band(q, state):
    w = q[q.state == state].pivot_table(index="bin_time", columns="animal", values="fr_bs")
    w = w.loc[(w.index >= -.1) & (w.index <= .5)]
    return (None if w.empty else (w.index.values*1e3, w.mean(1).values, w.sem(1).values))

def _draw(ax, q, lw=1.6):
    vals = []
    for st, col in TRACES:
        b = _band(q, st)
        if b is None: continue
        x, mu, se = b
        ax.fill_between(x, mu-se, mu+se, color=col, alpha=.25, lw=0, zorder=2)
        ax.plot(x, mu, color=col, lw=lw, zorder=4)
        vals.append(np.concatenate([mu-se, mu+se]))
    ax.axvline(0, color=INK, lw=.55, ls=(0, (3, 2)), zorder=1)
    ax.axhline(0, color="#d8dce0", lw=.55, zorder=1)
    ax.set_xlim(-100, 500); ax.set_xticks([0, 250, 500]); ax.tick_params(labelsize=6)
    v = np.concatenate(vals) if vals else np.array([0., 1.])
    return v[np.isfinite(v)]

def _pad(ax, v, f=.14):
    lo, hi = float(v.min()), float(v.max()); p = f*(hi-lo) + 1e-9
    ax.set_ylim(lo-p, hi+p)

# ── figure ───────────────────────────────────────────────────────────────────────────────
_TOP = .905 if DRAFT_MARKER else .940
# CORTEX IS NOT A ROW (JS, 2026-11-26): part A already resolves nine cortical areas
# across three stimuli, so a six-area cortex row here showed the same evidence twice.
# Cortex keeps its place in the family MEANS above, where it is the comparison rather
# than the detail -- that row exists to put cortex, thalamus and brainstem on one y.
ROW_FAMS = ["thalamus", "brainstem"]
fig = plt.figure(figsize=(9.6, 6.40), dpi=200)
OUT = fig.add_gridspec(1 + len(ROW_FAMS), 1,
                       height_ratios=[1.95] + [1]*len(ROW_FAMS), hspace=.86,
                       left=.120, right=.988, top=_TOP, bottom=.082)
rng = np.random.default_rng(0)

if DRAFT_MARKER:
    fig.text(.024, .975, "fig. S24  ·  part B", fontsize=10, fontweight="bold",
             color=INK, va="top", ha="left")
    fig.text(.024, .944, "draft marker — not drawn by the producer; the part letter "
             "belongs in the caption", fontsize=6.2, color="#8c949c", va="top", ha="left")

ROW0 = OUT[0].subgridspec(1, 4, width_ratios=[1.42, 1, 1, 1], wspace=.34)
axA = fig.add_subplot(ROW0[0, 0])
piv = A.pivot(index="subject", columns="dq", values="mean").reindex(columns=range(1, NQ+1))
cen = piv.sub(piv.mean(axis=1), axis=0)
GM = float(piv.mean(axis=1).mean())
for _, r in cen.iterrows():
    axA.plot(range(NQ), r.values, color=GREY, lw=.55, alpha=.55, zorder=1)
for i in range(NQ):
    v = cen[i+1].dropna().values
    axA.scatter(i + rng.uniform(-.09, .09, len(v)), v, s=11, color=C_N,
                alpha=.42, ec="white", lw=.3, zorder=3)
mu, se = cen.mean(), cen.sem()
axA.fill_between(range(NQ), (mu-se).values, (mu+se).values, color=INK, alpha=.16,
                 lw=0, zorder=4)
axA.plot(range(NQ), mu.values, color=INK, lw=3.0, zorder=5, solid_capstyle="round")
axA.scatter(range(NQ), mu.values, s=46, color=INK, ec="white", lw=1.3, zorder=6)
_d15 = float(mu.values[0] - mu.values[-1])
axA.annotate("", xy=(NQ-1, mu.values[-1]), xytext=(NQ-1, mu.values[0]),
             arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0,
                             shrinkA=1.5, shrinkB=1.5))
axA.text(NQ-1-.12, (mu.values[0]+mu.values[-1])/2, f"−{_d15:.2f}", ha="right",
         va="center", fontsize=8.5, fontweight="bold", color=INK)
axA.axhline(0, color="#b9c0c7", lw=.6, ls=(0, (3, 2)), zorder=0)
axA.set_xticks(range(NQ)); axA.set_xticklabels([str(i) for i in range(1, NQ+1)])
axA.set_xlim(-.42, NQ-.58)
axA.set_xlabel("pre-stimulus cortical delta (within-animal quintile)", fontsize=7.0)
axA.set_ylabel("Δ P(arousal)\n(within animal)")
# The grey "each line is one animal · grand mean P(arousal) = ..." strip that used to
# sit here is GONE (JS, 2026-11-26). It was the third piece of type stacked above one
# panel, and the grand mean is a caption fact, not a plate fact -- it is printed with
# the drafted caption below.

FIRST, REGAX = {}, {}
for mi, fam in enumerate(["cortex", "thalamus", "brainstem"]):
    axM = fig.add_subplot(ROW0[0, mi + 1])
    vM = _draw(axM, P[P.reg.isin(PICK[fam])], lw=2.4)
    axM.set_title(FAMLAB[fam], fontsize=9.0, fontweight="bold", color=INK, pad=10)
    if mi == 0: axM.set_ylabel("evoked rate (Hz)")
    else: axM.tick_params(labelleft=False)
    _nu = int(P[P.reg.isin(PICK[fam])].groupby(["reg", "animal"]).n_neurons.max().sum())
    axM.text(.5, 1.012, f"{_nu:,} units · {len(PICK[fam])} areas", transform=axM.transAxes,
             ha="center", va="bottom", fontsize=6.9, color="#8c949c")
    axM.set_xlabel("time from stimulus (ms)", fontsize=7.0)
    if mi == 0:
        _key = [("woke up", PS_A), ("stayed in NREM", PS_N)]
        if SHOW_WAKE and _WSTATES: _key = [("wake", PS_W)] + _key
        for i, (lab, col) in enumerate(_key):
            _y = .96 - .125*i
            axM.plot([.045, .140], [_y]*2, color=col, lw=3.2, transform=axM.transAxes,
                     clip_on=False, solid_capstyle="round", zorder=9)
            axM.text(.162, _y, lab, transform=axM.transAxes, color=col,
                     fontsize=9.2, fontweight="bold", va="center", zorder=9)
    FIRST[fam] = (axM, vM)

for row, fam in enumerate(ROW_FAMS, start=1):
    SUB = OUT[row].subgridspec(1, NREG, wspace=.30 if SHARE_Y_IN_ROW else .62)
    REGAX.setdefault(fam, [])
    axs, vs = [], []
    for k, rg in enumerate(PICK[fam]):
        ax = fig.add_subplot(SUB[0, k]); axs.append(ax)
        REGAX[fam].append(ax)
        v = _draw(ax, P[P.reg == rg]); vs.append(v)
        _q = P[P.reg == rg]
        _nn = int(_q.groupby("animal").n_neurons.max().sum())
        ax.text(.5, 1.165, rg, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.5, fontweight="bold", color=INK)
        ax.text(.5, 1.015, f"{_nn:,} units · {_q.animal.nunique()} mice",
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=6.3, color="#8c949c")
        if k: ax.tick_params(labelleft=False)
    axs[0].set_ylabel("evoked rate (Hz)")
    if SHARE_Y_IN_ROW:
        allv = np.concatenate(vs)
        for ax in axs: _pad(ax, allv)
    else:
        for ax, v in zip(axs, vs): _pad(ax, v); ax.tick_params(labelleft=True)
    for ax in axs:
        if row < len(ROW_FAMS): ax.tick_params(labelbottom=False)
    if row == len(ROW_FAMS): axs[0].set_xlabel("time from stimulus (ms)")

_vm = np.concatenate([v for _, v in FIRST.values()])
# HEADROOM FOR THE KEY. It sits top-left inside the cortex mean, and the orange peak
# rises into it. _pad's symmetric 14% is right for the region panels, which carry no
# key; the three means get extra air at the top instead of the key being moved to a
# corner the traces also occupy.
for axM, _ in FIRST.values():
    _pad(axM, _vm)
    _lo, _hi = axM.get_ylim()
    axM.set_ylim(_lo, _hi + .20*(_hi - _lo))

for fam in ROW_FAMS:
    p = REGAX[fam][0].get_position()
    fig.text(.024, (p.y0 + p.y1)/2, FAMLAB[fam], rotation=90, ha="left", va="center",
             fontsize=8.0, fontweight="bold", color=INK)
# LETTERS SHIFT BY ONE -- part A is the existing S24 plate, so this part starts at B.
for a, L in zip([axA, FIRST["cortex"][0]] + [REGAX[f][0] for f in ROW_FAMS],
                "BCDEF"):
    p = a.get_position()
    fig.text(p.x0 - .072, p.y1 + .026, L, fontsize=11, fontweight="bold",
             va="bottom", ha="left", color=INK)
fig.canvas.draw()
# OVERLAP CHECK. The row-0 / row-D collision JS caught was invisible to every ratio in
# this cell -- it only exists once the text is rendered. So measure it: the lowest ink of
# row 0 against the highest ink of row D, in figure fractions.
_r = fig.canvas.get_renderer()
def _ink(objs):
    bb = [o.get_window_extent(renderer=_r) for o in objs]
    return [fig.transFigure.inverted().transform(b) for b in bb]
_top_lo = min(b[0][1] for b in _ink(
    [a for a, _ in FIRST.values()] + [axA]
    + [t for a, _ in FIRST.values() for t in ([a.xaxis.label] + a.get_xticklabels())]
    + [axA.xaxis.label] + list(axA.get_xticklabels())))
_R1 = ROW_FAMS[0]
_dn_hi = max(b[1][1] for b in _ink(
    [REGAX[_R1][0]] + [t for a in REGAX[_R1] for t in a.texts]))
_gap = _top_lo - _dn_hi
print(f"\n[overlap] row 0 bottom ink {_top_lo:.4f} vs row D ({_R1}) top ink {_dn_hi:.4f} "
      f"-> gap {_gap:+.4f} fig-fraction  {'OK' if _gap > 0 else 'COLLISION'}")
assert _gap > 0, "row 0 and the first region row overlap -- raise hspace or height"
