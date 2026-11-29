#!/usr/bin/env python
"""Fig S23a / S23b -- fig 5's full layout, rebuilt for the two modalities fig 5 omits.

Main fig 5 makes its case on PUFF. S23a is the same figure for FLASH and S23b for CLICK:
panel A's heatmaps and ridges, the NREM film with its three summary panels, the REM film
with its three. Each is fig 5's own 3-row grid at fig 5's own page size, so every spacing
and lettering constant transfers unchanged.

TWO FIGURES, NOT ONE PLATE (JS, 2026-11-26). An earlier version stacked both stimuli on
one 65 cm page. Nothing about fig 5's layout survives that -- letters, gutters and row
gaps all had to be re-tuned, and each attempt was wrong in a new way. Split into two
fig-5-sized figures, every constant is fig 5's again and the letters restart at A.

WHY IT REPLACED THE OLD S23. The previous version drew only panel A and ONE combined film
per modality. The quantitative half -- where fig. R3's content lives -- had never been
shown split by modality in any figure, which is what Chiara asked for. The previous
version is in git history: git log --follow code/figures/figS23_modality_mechanism.py

HOW IT GETS FIG 5'S MACHINERY, AND WHY NOT BY VENDORING. The old producer kept its own
copy of fig 5's sections, and that copy DRIFTED: its `load_C` was still the five-bin
OFF_BINS version while fig 5 had rebound to the film's three strata, and its per-animal
REM gate sat there as dead code that never ran. So this file EXECS fig5_mechanism.py,
sliced short of its panel-A build, and calls fig 5's own fig5_panelA_pub, _film_block,
traj_panel, dose_measure and dose_measure_rem. FILM_COLS, SIDE_COL0 and the row ratios are
READ from that module. If fig 5 moves, this moves with it, or it fails on the slice marker.

PER-STIMULUS IS A FILTER, NOT A REBUILD, and the trap -- hit four times in development --
is that anything MEMOISED must be built with the filter OFF: the per-neuron matrices, the
_ACTM table, and any cache read that is not itself per-stimulus. The assert after
ensure_perneuron is what catches it.

THREE FIG 5 BEHAVIOURS SURFACED BY DRAWING IT TWICE, none wrong in fig 5 itself:
  * the per-animal REM gate, now MIN_TR_R_COSINE = 10 in fig5_mechanism.py, matching
    MIN_TR_R, which fig 5 already applied to its REM film rows;
  * _film_block's `if letter:` branch captions the film with PANEL_AB_STIM, the
    FIGURE-level constant -- correct in fig 5, which only draws puff, so it is pointed at
    the block's own stimulus here;
  * letter offsets: fig 5's .055/.022 are used verbatim, after a long detour inventing
    others. A measuring resolver runs afterwards and reports anything it has to move.

RUN
    DISCO_ARTIFACT=masked DISCO_COHORT=standard \
        python code/figures/figS23_modality_mechanism.py

  Cold, ~4 min: the responder set builds per stimulus and each film once.

Outputs: figures/<artifact>/figS23a_modality_mechanism.{png,pdf}   FLASH
         figures/<artifact>/figS23b_modality_mechanism.{png,pdf}   CLICK
Inputs:  everything fig5_mechanism.py reads (see its docstring).
"""
import os as _os_h, sys as _sys_h
from pathlib import Path as _Path_h

_REPO = _Path_h(__file__).resolve().parents[2]
_sys_h.path.insert(0, str(_REPO / "code"))
import config as _cfg

FIG_DIR = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)
F5_SRC = _Path_h(__file__).resolve().parent / "fig5_mechanism.py"

# Imports and path names used by the harvested blocks below. They are here because those
# blocks were sliced from notebook cells BELOW the cell that supplied them.
import os, time, io, json, contextlib, warnings                        # noqa: E402
warnings.filterwarnings("ignore")
import numpy as np                                                     # noqa: E402
import pandas as pd                                                    # noqa: E402
import matplotlib                                                      # noqa: E402
matplotlib.use("Agg")
import matplotlib as mpl                                               # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402
MAN, _DIS, F5 = str(_REPO.parent), str(_REPO), str(F5_SRC)

# ── bootstrap: fig 5's own machinery, sliced short of the panel-A build ──────────────────
# fig5_mechanism.py is the FLATTENED harvest of the mechanism notebook, so everything the
# six panels need -- loaders, traj_panel, dose_measure, the brainstem tier swap, the
# colours, the gates -- is defined in it. The slice stops at `ensure_perneuron()`, which is
# where panel A's psth_cache assembly starts and where the minutes are. ~30 s cold.
if "_S23_NS" not in globals():
    _src = F5_SRC.read_text()
    _MARK = "ensure_perneuron(); ensure_raw()"
    assert _MARK in _src, "fig5_mechanism.py no longer has the panel-A marker; re-slice"
    _t0 = time.time()
    _S23_NS = {"__name__": "_fig5_boot", "__file__": F5}
    exec(compile(_src[:_src.index(_MARK)], F5, "exec"), _S23_NS)
    print(f"[boot] fig 5 machinery ready in {time.time()-_t0:.0f}s")
N = _S23_NS

# ── the per-stimulus filter ──────────────────────────────────────────────────────────────
# Wrapped at the TABLE level, not inside the loaders: _cos_table and _off_onset are the
# only two readers the cosine/OFF panels go through, and the two per-trial parquets are the
# only readers the dose panels go through. Nothing in load_C/load_G/dose_measure is edited,
# so they cannot drift from fig 5.
#
# _cos_table's result is CACHED because the cosine CSV is 282 MB and the six panels would
# otherwise read it eight times. The cache key carries SRC[which], because the brainstem
# tier swap changes the path behind the same `which`. _cos_table also REASSIGNS the module
# globals COSCOLS/COSTIME on every call, so they are cached and restored with it -- missing
# that is what the brainstem swap's own docstring warns about.
if "_S23_PATCHED" not in N:
    N["_real_cos_table"], N["_real_off_onset"] = N["_cos_table"], N["_off_onset"]
    N["_real_read_parquet"] = pd.read_parquet
    N["_COS_CACHE"], N["STIM"] = {}, None

    def _filt(df, tag):
        stim = N["STIM"]
        if df is None or not stim or "stimulus" not in df.columns:
            return df
        out = df[df["stimulus"].astype(str) == stim]
        N["_NROWS"][tag] = (len(df), len(out))
        return out.copy()

    def _cos_table(which, curve=False):
        key = (which, curve, N["SRC"][which])
        if key not in N["_COS_CACHE"]:
            t, e = N["_real_cos_table"](which, curve)
            N["_COS_CACHE"][key] = (t, e, N["COSCOLS"], N["COSTIME"])
        t, e, cc, ct = N["_COS_CACHE"][key]
        N["COSCOLS"], N["COSTIME"] = cc, ct          # restore what a real call would set
        return _filt(t, f"cos[{which}]"), e

    def _off_onset(with_noff=False, states=("N",)):
        g, e = N["_real_off_onset"](with_noff, states)
        return _filt(g, "off"), e

    def _read_parquet(path, *a, **k):
        return _filt(N["_real_read_parquet"](path, *a, **k), os.path.basename(str(path)))

    # _active_measures() MEMOISES into globals()["_ACTM"] on its first call. Left alone
    # that cache is built under whichever stimulus ran first, and every later stimulus
    # reads the first one's table -- which is exactly how click's two dose panels came
    # back as "IndexError" and {'n': 0} while its four cosine panels were fine. So the
    # table is built ONCE POOLED, with the filter switched off, and filtered per call.
    # It is the only data cache in fig 5 that these six panels touch; _STRAT_G and
    # _FILM_* belong to the film, which this figure does not draw.
    N["_real_active_measures"] = N["_active_measures"]

    def _active_measures():
        if "_ACTM_ALL" not in N:
            _keep = N["STIM"]
            N["STIM"] = None
            try:
                N.pop("_ACTM", None)
                N["_ACTM_ALL"] = N["_real_active_measures"]()
            finally:
                N["STIM"] = _keep
                N.pop("_ACTM", None)      # force every later call through this wrapper
            print(f"[active] pooled table built once: {len(N['_ACTM_ALL']):,} rows, "
                  f"stimuli {sorted(N['_ACTM_ALL'].stimulus.unique())}")
        return _filt(N["_ACTM_ALL"], "active_measures")

    N["_cos_table"], N["_off_onset"] = _cos_table, _off_onset
    N["_active_measures"] = _active_measures
    N["pd"].read_parquet = _read_parquet
    N["_S23_PATCHED"] = True
    print("[patch] _cos_table / _off_onset / read_parquet now filter on STIM")



CM = 1 / 2.54
BLOCKS = [("a", "flash", "FLASH", "active_timecourse.parquet"),
          ("b", "click", "CLICK", "active_timecourse_click-puff.parquet")]
FILM_COLS, SIDE_COL0 = N["FILM_COLS"], N["SIDE_COL0"]
NRC, REC, KEY = N["NRC"], N["REC"], N["KEY"]
INK = "#1a1a1a"
_H = [4.90, 4.67, 3.73]     # fig 5's own height_ratios
SIDE_HSPACE = 0.70          # fig 5's value, restored -- see the letter note below

# ── TWO OUTPUTS, NOT ONE TALL PLATE (JS, 2026-11-26) ────────────────────────────────────
# S23a = flash, S23b = click. Each is fig 5's own 3-row grid at fig 5's own page size, so
# every spacing constant transfers unchanged instead of being re-tuned for a 65 cm plate.
# Letters restart at A in each, which is now unambiguous because they are separate figures.
LETTERS = list("ABCDEFGHI")

# ── LETTER PLACEMENT IS FIG 5'S, VERBATIM ───────────────────────────────────────────────
# fig5_mechanism.py:3832 draws every letter at
#     fig.text(p.x0 - .055, p.y1 + .022, lab, fontsize=15, fontweight="bold", va="top")
# and fig 5 has NO collisions at those values -- checked on its own render, where C, D and
# E sit in clear gutter space left of their y-axis labels.
#
# Earlier versions of this cell used .030 for the side panels, on the assumption that this
# column was too narrow for .055. That assumption was wrong and is what put the letters on
# the tick labels; every subsequent fix (moving them above the panels, widening the side
# gridspec to 1.05, the inside-the-panel fallback) was treating a symptom. With the figure
# now at fig 5's own page size, fig 5's own offsets apply unchanged.
LETTER_FS, LETTER_DX, LETTER_DY = 15, .055, .022
LETTER_NUDGE = {}

mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})

FIGS, RES, NOTES, GATES = {}, {}, {}, {}
# BUILD THE MEMOISED MATRICES WITH THE FILTER OFF. ensure_perneuron/ensure_raw cache
# Wm/Nm/RAWm, and build_panelC(stimulus=...) selects its stimulus out of that index
# itself. The bootstrap cell leaves N["STIM"] set to whichever stimulus it drew last,
# so without this the matrices contain only that one and the first block dies with
#     ValueError: stimulus='flash' matched no rows; have ['click']
# The assert below is what catches it; it has now fired twice.
N["STIM"] = None
N["ensure_perneuron"](); N["ensure_raw"]()
_wm = sorted(set(N["Wm"].index.get_level_values("stimulus")))
assert len(_wm) > 1, f"per-neuron matrices built under a filter: {_wm}"
print(f"[pooled] per-neuron matrices carry stimuli {_wm}")
print(f"[gate] REM per-animal minimum inherited from fig 5: "
      f"{N.get('MIN_TR_R_COSINE', 3*N['MINCELL'])}")

for _sfx, stim, lab, act in BLOCKS:
    t0 = time.time()
    N["STIM"], N["_NROWS"] = stim, {}
    N["_STIM3"] = stim
    N["_FILM_PUFF"] = N["_film_build"](stim, f'{N["ACT_DIR"]}/{act}')
    N["ensure_panelC"](stimulus=stim)

    fig = plt.figure(figsize=(17.8 * CM, 31.6 * CM), dpi=400)
    gs = fig.add_gridspec(3, 12, height_ratios=_H, hspace=.35, wspace=3.3,
                          left=.165, right=.988, top=.962, bottom=.030)
    _LETTERS_DRAWN, _LETTER_BOXES = [], []

    def _letter(ax, lab_, bbox=None):
        """fig 5's placement, verbatim: left of the panel, slightly above its top."""
        p = bbox if bbox is not None else ax.get_position()
        dx, dy = LETTER_NUDGE.get(lab_, (0.0, 0.0))
        _LETTER_BOXES.append((p, lab_))
        _LETTERS_DRAWN.append(fig.text(p.x0 - LETTER_DX + dx, p.y1 + LETTER_DY + dy, lab_,
                                       fontsize=LETTER_FS, fontweight="bold",
                                       va="top", ha="left", color=INK))

    # ── row 0 · panel A ─────────────────────────────────────────────────────────────────
    _pa_fig, _pa = N["fig5_panelA_pub"](
        fig=fig, subplot_spec=gs[0, 0:11], order="crowding", stimulus=stim,
        norm="wake_peak", CMAX=0.85, xmax_ms=400, seed=0,
        letter=None, tier_counts=False, heat_xlabels=False)
    N["_redraw_ridges"](fig, _pa, xmax=400)
    N["_shrink_cbar"](fig, _pa)          # one bar per figure now, so never dropped
    N["_tighten_ridges"](fig, _pa)
    _letter(_pa["heat"], LETTERS[0])

    # ── rows 1-2 · the two films ────────────────────────────────────────────────────────
    # letter=None on purpose: that branch of _film_block also prints PANEL_AB_STIM, the
    # FIGURE-level constant, which captioned the flash block "PUFF".
    # _film_block draws the film's own letter AND a stimulus caption, both from fig 5's
    # `if letter:` branch. The caption prints PANEL_AB_STIM, the FIGURE-level constant, so
    # it must be pointed at this block or the flash figure is captioned "PUFF".
    _keep_stim = N["PANEL_AB_STIM"]
    N["PANEL_AB_STIM"] = stim
    for _row, _state, _let in ((1, "NREM", LETTERS[1]), (2, "REM", LETTERS[5])):
        try:
            RES[(stim, _state)] = N["_film_block"](fig, gs[_row, 0:FILM_COLS], _state,
                                                   letter=_let)
        except Exception as e:
            RES[(stim, _state)] = f"FAILED {type(e).__name__}: {e}"
            print(f"  !! {stim} {_state} film: {type(e).__name__}: {e}")
    N["PANEL_AB_STIM"] = _keep_stim

    # ── rows 1-2 · the six summary panels ───────────────────────────────────────────────
    _sideN = gs[1, SIDE_COL0:12].subgridspec(3, 1, hspace=SIDE_HSPACE)
    _sideR = gs[2, SIDE_COL0:12].subgridspec(3, 1, hspace=SIDE_HSPACE)
    B  = fig.add_subplot(_sideN[0])
    A  = fig.add_subplot(_sideN[1]);  A2 = fig.add_subplot(_sideN[2])
    H  = fig.add_subplot(_sideR[0])
    F  = fig.add_subplot(_sideR[1]);  G  = fig.add_subplot(_sideR[2])

    def _try(ax, what, fn, col, title=None):
        try:
            NOTES[(stim, what)] = fn(ax)
            N["_tidy"](ax); N["_strip_notes"](ax)
            if ax.get_legend() is not None:
                N["_simplify_legend"](ax, loc="upper right")
            if title:
                ax.set_title(title, fontsize=6.6, fontweight="bold", color=col, pad=3)
        except Exception as e:
            N["_placeholder"](ax, what, f"{type(e).__name__}: {e}"[:80], col)
            NOTES[(stim, what)] = f"FAILED {type(e).__name__}: {e}"

    _try(B, "%active ~ OFF onset", lambda ax: N["dose_measure"](ax, KEY, col=NRC), NRC)
    _letter(B, LETTERS[2])
    for ax, _lt, (tlab, path) in zip((A, A2), (LETTERS[3], LETTERS[4]),
                                     (("CORTEX", None), ("BRAINSTEM", N["BS_COS"]))):
        def _f(ax, path=path):
            g, note = (N["load_C"]() if path is None else N["_load_C_tier"](path))
            assert g is not None, note
            N["traj_panel"](ax, g, note, NRC, N["_cos_label"]()); return note
        _try(ax, f"cosine ~ OFF onset {tlab.lower()}", _f, NRC, title=tlab)
        _letter(ax, _lt)

    _try(H, "%active ~ crowding", lambda ax: N["dose_measure_rem"](ax, KEY, col=REC), REC)
    _letter(H, LETTERS[6])
    for ax, _lt, (tlab, path) in zip((F, G), (LETTERS[7], LETTERS[8]),
                                     (("CORTEX", None), ("BRAINSTEM", N["BS_COS"]))):
        def _f(ax, path=path):
            g, note = (N["load_G"]() if path is None else N["_load_G_tier"](path))
            assert g is not None, note
            N["traj_panel"](ax, g, note, REC, N["_cos_label"]()); return note
        _try(ax, f"cosine ~ crowding {tlab.lower()}", _f, REC, title=tlab)
        _letter(ax, _lt)
        GATES.setdefault(stim, {})[f"REM {tlab.lower()}"] = (
            {k: len(v) for k, v in (N["load_G"]() if path is None
                                    else N["_load_G_tier"](path))[0].items()})

    # the stimulus name, top left, where the old block letter used to sit
    _p = _pa["heat"].get_position()
    fig.text(_p.x0, _p.y1 + LETTER_DY, lab, fontsize=12, fontweight="bold", va="top",
             ha="left", color="#333")

    # ── letters: measure, and move only what collides ───────────────────────────────────
    _CANDIDATES = [(0, 0), (0, .016), (-.018, 0), (-.018, .016), (0, .032)]
    fig.canvas.draw(); _r = fig.canvas.get_renderer()
    _others = [t for t in fig.texts if t not in _LETTERS_DRAWN]
    for _ax in fig.axes:
        _others += list(_ax.texts) + [_ax.xaxis.label, _ax.yaxis.label, _ax.title]
        _others += _ax.get_xticklabels() + _ax.get_yticklabels()

    def _clash(a):
        bb = a.get_window_extent(renderer=_r)
        for o in _others:
            try:
                if not o.get_text().strip(): continue
                if bb.overlaps(o.get_window_extent(renderer=_r)):
                    return o.get_text()[:30]
            except Exception:
                continue
        return None

    for _lt, (_p0, _lab) in zip(_LETTERS_DRAWN, _LETTER_BOXES):
        _hit = _clash(_lt)
        if _hit is None: continue
        _nx, _ny = LETTER_NUDGE.get(_lab, (0.0, 0.0))
        for _i, (_dx, _dy) in enumerate(_CANDIDATES[1:], start=2):
            _lt.set_position((_p0.x0 - LETTER_DX + _nx + _dx, _p0.y1 + LETTER_DY + _ny + _dy))
            fig.canvas.draw()
            if _clash(_lt) is None:
                print(f"  letter {_lab!r}: nudged to candidate {_i} (was on {_hit!r})")
                break
        else:
            print(f"  !! letter {_lab!r} still overlaps {_clash(_lt)!r}")

    FIGS[_sfx] = fig
    print(f"[{stim}] S23{_sfx} built in {time.time()-t0:.0f}s")



# ── overlap check, then save ────────────────────────────────────────────────────────────
# check_text_overlaps ships in _fig5/_panelC_orderings.py; fig5_mechanism.py's harvest
# dropped it. It REPORTS only.
def _overlap_check(f, tag):
    fn = _S23_NS.get("check_text_overlaps")
    if fn is None:
        src = (_Path_h(__file__).resolve().parent / "_fig5" / "_panelC_orderings.py").read_text()
        i = src.index("def check_text_overlaps"); j = src.find("\ndef ", i + 1)
        try:
            exec(compile(src[i:j if j > 0 else len(src)], "<overlap>", "exec"), _S23_NS)
            fn = _S23_NS.get("check_text_overlaps")
        except Exception as e:
            print(f"{tag}: overlap check unavailable ({type(e).__name__})"); return
    f.canvas.draw()
    try:
        ov = fn(f, pad=1.0, verbose=False)
        print(f"{tag}: overlap check {'clean' if not ov else str(len(ov)) + ' pair(s)'}")
        for o in (ov or [])[:15]:
            print("   ", o)
    except Exception as e:
        print(f"{tag}: overlap check FAILED {type(e).__name__}: {e}")

# Output names are LITERALS. code/qc/audit_figure_outputs.py discovers a producer's
# outputs by matching FIG_DIR / "<name>.png"; an interpolated path drops the figure out of
# the staleness audit entirely (see the note at the end of fig5_mechanism.py).
_PNG_A = FIG_DIR / "figS23a_modality_mechanism.png"
_PDF_A = FIG_DIR / "figS23a_modality_mechanism.pdf"
_PNG_B = FIG_DIR / "figS23b_modality_mechanism.png"
_PDF_B = FIG_DIR / "figS23b_modality_mechanism.pdf"
for _sfx, _png, _pdf in (("a", _PNG_A, _PDF_A), ("b", _PNG_B, _PDF_B)):
    _f = FIGS[_sfx]
    _overlap_check(_f, f"S23{_sfx}")
    for _p in (_png, _pdf):
        _f.savefig(_p, dpi=400, bbox_inches="tight", facecolor="white")
        print(f"wrote {_p}")
    plt.close(_f)
