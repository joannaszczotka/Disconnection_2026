"""
Fig 3 (main): one collated figure over eight representative regions, grouped by division.

fig3_psth.py renders ONE FIGURE PER DIVISION -- cortex in one, then a figure for each
subcortical family. That is the right shape for the supplement, where the question is
"what did every region do", but it cannot be the main figure: the main figure has to put
a cortical, a thalamic and a brainstem example side by side so the reader can compare
them without turning pages.

This script draws that collated version. Same panels, same data, same drawing code --
only the layout differs:

    A  Cortex      SSp    VISpm  RSP
    B  Thalamus    VPM    CL     PO
    C  Brainstem   SC     MRN

Each region block is identical to fig3_psth's: for every stimulus, a baseline-FR column
(responders vs non-responders, three states), then a PSTH panel per state with the
responder percentage above it, and the evoked LFP underneath.

WHAT IS SHARED AND WHAT IS NOT. Every panel drawer, loader and y-limit rule is IMPORTED
from fig3_psth -- draw_baseline_panel, draw_psth_panel, draw_lfp_panel, summarize_psth,
the responder-key logic, the style constants. Nothing about what a panel contains is
re-implemented here, so the two figures cannot disagree about the data.

What IS re-implemented is the grid: fig3_psth builds its row list inline inside
render_figure and has a single `tier` for the whole figure, neither of which survives
regions drawn from two different tiers in one frame with labelled gaps between the
groups. The per-region content loop below therefore mirrors the one in render_figure.
If the panel content ever changes there, it must change here too -- that is the cost of
not refactoring render_figure, which was left untouched so the published supplement
figures stay byte-identical.

Inputs:
    data/processed/psth_cache/{cortex,subcort}/group_<REGION>.parquet
    data/processed/evoked_lfps.parquet
    data/processed/df_responders.parquet

Outputs:
    figures/<artifact>/fig3_main_regions.{png,pdf}

Run:
    DISCO_ARTIFACT=masked DISCO_COHORT=standard python code/figures/fig3_main_regions.py
"""

import sys as _sys
from pathlib import Path as _P

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

_sys.path.insert(0, str(_P(__file__).resolve().parent))
import fig3_psth as F3

STATES = F3.STATES
STIMS = F3.STIMS
FIG_DIR = F3.FIG_DIR


# ─── What the main figure shows ─────────────────────────────────────────────
# One example per division, chosen for coverage rather than for effect size: SSp/VISpm
# are the two primary sensory cortices the paradigm drives directly and RSP is the
# best-covered cortical region in the dataset; VPM and PO are the first- and
# higher-order somatosensory relays, CL the intralaminar nucleus the arousal analyses
# turn on; SC and MRN are the two best-covered midbrain structures.
#
# The tier is the subdirectory of the PSTH cache a region's group file lives in, NOT a
# claim about anatomy -- fig3_psth splits the cache that way and `load_group` needs it.
DIVISIONS = [
    ("A", "Cortex",    "cortex",  ["SSp", "VISpm", "RSP"]),
    ("B", "Thalamus",  "subcort", ["VPM", "CL", "PO"]),
    ("C", "Brainstem", "subcort", ["SC", "MRN"]),
]

# Gap between two regions inside a division, and between divisions. The division gap
# has to clear the next region's header as well as carry the eye across the break.
_RGAP_H = F3._RGAP_H
_DGAP_H = 0.46

# Left margin: the rotated division labels and their boxes live here, outside the grid.
_LEFT = 0.105
_LAB_X = 0.055          # centre of the rotated division label
_BOX_W = 0.030          # width of the box drawn behind it
_LETTER_X = 0.012       # division letter (A/B/C)

OUT_STEM = "fig3_main_regions"


def _row_plan():
    """Height ratios plus, for each region, the four row indices of its block.

    Returns (heights, blocks) where blocks is a list of
    (division_index, region, tier, (rHeader, rPct, rUnit, rLfp)).
    """
    hr, blocks = [], []
    for di, (_letter, _label, tier, regions) in enumerate(DIVISIONS):
        for ri, region in enumerate(regions):
            if hr:                                   # not the very first block
                hr.append(_DGAP_H if ri == 0 else _RGAP_H)
            r0 = len(hr)
            hr.extend([F3._HDR_H, F3._PCT_H, F3._UNIT_H, F3._LFP_H])
            blocks.append((di, region, tier, (r0, r0 + 1, r0 + 2, r0 + 3)))
    return hr, blocks


def _col_plan():
    """Column widths and the (stim, key) -> column index map, exactly as fig3_psth."""
    wr, cm, c = [], {}, 0
    for si, stim in enumerate(STIMS):
        wr.append(F3._BASE_W); cm[(stim, "base")] = c; c += 1
        wr.append(F3._GAP_W);  cm[(stim, "gap")] = c; c += 1
        for st in STATES:
            wr.append(F3._STATE_W); cm[(stim, st)] = c; c += 1
        if si < len(STIMS) - 1:
            wr.append(F3._MOD_W); cm[(stim, "mg")] = c; c += 1
    return wr, cm


def _blank(fig, gs, rows, cols):
    for r in rows:
        for c in cols:
            fig.add_subplot(gs[r, c]).axis("off")


def _empty_block(fig, gs, cm, rows, xmn, xmx):
    """A region with no usable data still has to occupy its slot, with axes that read
    as empty rather than as a flat response."""
    _rH, rP, rU, rL = rows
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
                F3._xtk(ax, rr == rL)
                for sp in ax.spines.values():
                    sp.set_visible(False)


def _draw_region(fig, gs, cm, rows, region, tier, lfp_agg, schema, resp_keys):
    """One region block: header, then per stimulus the baseline column, the three PSTHs
    with their responder percentages, and the three evoked-LFP panels.

    Mirrors the per-region body of fig3_psth.render_figure; see the module docstring on
    why it is a mirror rather than a call.
    """
    sc, cc = schema["subj_col"], schema["clust_col"]
    rH, rP, rU, rL = rows
    xmn, xmx = F3.XLIM

    # Header. fig3_psth repeats the region name over all three stimulus blocks, which
    # works there because each block is read on its own; collated, the same name three
    # times across one row is noise. Draw it once, over the leftmost baseline column.
    for stim in STIMS:
        axH = fig.add_subplot(gs[rH, cm[(stim, "base")]])
        axH.axis("off")
        if stim == STIMS[0]:
            axH.text(0.0, 0.5, region, transform=axH.transAxes, ha="left", va="center",
                     fontsize=F3._TK + 2.0, fontweight="bold", color="#222")
        fig.add_subplot(gs[rH, cm[(stim, "gap")]]).axis("off")
        for st in STATES:
            fig.add_subplot(gs[rH, cm[(stim, st)]]).axis("off")
    for stim in STIMS[:-1]:
        fig.add_subplot(gs[rH, cm[(stim, "mg")]]).axis("off")

    df0 = F3.load_group(tier, region)
    if df0 is None or df0.empty:
        _empty_block(fig, gs, cm, rows, xmn, xmx)
        return False

    for stim in STIMS:
        axB = fig.add_subplot(gs[rP:rL + 1, cm[(stim, "base")]])
        fig.add_subplot(gs[rP:rL + 1, cm[(stim, "gap")]]).axis("off")
        if (stim, "mg") in cm:
            fig.add_subplot(gs[rP:rL + 1, cm[(stim, "mg")]]).axis("off")

        df = df0.copy()
        df["state"] = F3._nst(df["state"])
        df["stimulus"] = F3._ns(df["stimulus"])
        df = df[(df["stimulus"] == stim) & (df["state"].isin(STATES))].copy()
        if df.empty:
            axB.axis("off")
            for st in STATES:
                fig.add_subplot(gs[rP, cm[(stim, st)]]).axis("off")
                for rr in (rU, rL):
                    ax = fig.add_subplot(gs[rr, cm[(stim, st)]])
                    ax.set_facecolor("white")
                    ax.set_xlim(xmn, xmx); ax.set_yticks([])
                    F3._xtk(ax, rr == rL)
                    for sp in ax.spines.values():
                        sp.set_visible(False)
            continue

        df["_k"] = (df[sc].astype(str) + "|" + df[cc].astype(str) + "|"
                    + df["state"] + "|" + df["stimulus"])
        keys = resp_keys[stim]
        dr = df[df["_k"].isin(keys["exc"])].copy()      # excitatory responders
        dn = df[~df["_k"].isin(keys["any"])].copy()     # neither exc nor inh

        sr = F3.summarize_psth(dr, sc, cc)
        sn = F3.summarize_psth(dn, sc, cc)
        ylu, yhu = F3.ylim_units(sn, sr)

        npop = df.drop_duplicates(["state", sc, cc]).groupby("state").size().to_dict()
        d_any = df[df["_k"].isin(keys["any"])]
        nresp = d_any.drop_duplicates(["state", sc, cc]).groupby("state").size().to_dict()
        pct = {st: (100 * nresp.get(st, 0) / npop[st]) if npop.get(st, 0) else None
               for st in STATES}

        F3.draw_baseline_panel(axB,
                               F3.baseline_arrays_by_state(dr, sc, cc),
                               F3.baseline_arrays_by_state(dn, sc, cc))

        lbs = {st: None for st in STATES}
        if lfp_agg is not None and not lfp_agg.empty:
            lr = lfp_agg[(lfp_agg["stimulus"] == stim)
                         & (lfp_agg["region_group"] == region)]
            for st in STATES:
                ds = lr[lr["state"] == st]
                lbs[st] = None if ds.empty else (
                    ds.groupby("time", as_index=False)[["mean", "sem"]]
                      .mean().sort_values("time"))
        yll, yhl = F3.ylim_lfp([lbs[s] for s in STATES])

        for st in STATES:
            col = F3.STATE_COLORS[st]
            nP = int(npop.get(st, 0))
            pc = pct.get(st)

            axP = fig.add_subplot(gs[rP, cm[(stim, st)]])
            axP.axis("off")
            if pc is not None:
                axP.text(0.50, 0.3, f"{pc:.0f}%", transform=axP.transAxes,
                         ha="right", va="center", fontsize=F3._INSET - 0.5,
                         color=col, fontweight="bold", clip_on=False)
                axP.text(0.52, 0.3, f"({nP})", transform=axP.transAxes,
                         ha="left", va="center", fontsize=F3._INSET - 1.0,
                         color="black", clip_on=False)

            axU = fig.add_subplot(gs[rU, cm[(stim, st)]])
            F3.draw_psth_panel(axU, sr, sn, st, ylu, yhu, xmn, xmx)
            if st != "W":
                axU.set_yticklabels([])

            axL = fig.add_subplot(gs[rL, cm[(stim, st)]])
            F3.draw_lfp_panel(axL, lbs.get(st), st, yll, yhl, xmn, xmx)
            if st != "W":
                axL.set_yticklabels([])
    return True


def _division_labels(fig, gs, cm, blocks):
    """The rotated division names and their letters, in the left margin.

    The extent of each division is read off its own SubplotSpecs rather than off drawn
    axes: a spec knows its position without anything being plotted in it, so this needs
    no placeholder axes and stays correct for a division whose regions are missing.
    Call it after subplots_adjust, since that is what fixes the positions.
    """
    col = cm[(STIMS[0], "base")]
    for di, (letter, label, _tier, _regions) in enumerate(DIVISIONS):
        rows = [r for d, _rg, _t, r in blocks if d == di]
        if not rows:
            continue
        tops = [gs[r[0], col].get_position(fig).y1 for r in rows]
        bots = [gs[r[3], col].get_position(fig).y0 for r in rows]
        y0, y1 = min(bots), max(tops)
        fig.patches.append(FancyBboxPatch(
            (_LAB_X - _BOX_W / 2, y0), _BOX_W, y1 - y0,
            boxstyle="round,pad=0.002,rounding_size=0.004",
            transform=fig.transFigure, facecolor="#f2f3f5",
            edgecolor="#c9ced4", linewidth=0.8, zorder=0, clip_on=False))
        fig.text(_LAB_X, (y0 + y1) / 2, label, rotation=90, ha="center", va="center",
                 fontsize=F3._TITLE, fontweight="bold", color="#333", zorder=1)
        fig.text(_LETTER_X, y1, letter, ha="left", va="top",
                 fontsize=F3._TITLE + 8, fontweight="bold", color="#111")


def render():
    print("Loading PSTH cache metadata...")
    schema = F3.load_meta()["schema"]
    print("Loading responder lookup...")
    resp_keys = {stim: F3.load_responder_keys({stim}) for stim in STIMS}
    print(f"Loading evoked LFP parquet (readout='{F3.LFP_READOUT}')...")
    lfp_agg = F3.load_lfp_aggregated()
    print(f"  {len(lfp_agg):,} aggregated rows, "
          f"{lfp_agg['region_group'].nunique() if not lfp_agg.empty else 0} regions")

    wr, cm = _col_plan()
    hr, blocks = _row_plan()

    fig = plt.figure(figsize=(sum(wr) * 1.02, sum(hr) * 0.92), dpi=F3._DPI)
    gs = GridSpec(nrows=len(hr), ncols=len(wr), width_ratios=wr, height_ratios=hr,
                  wspace=0, hspace=0.06)
    fig.subplots_adjust(left=_LEFT, right=0.995, top=0.915, bottom=0.045)

    fig.legend(handles=[
        Line2D([0], [0], color=F3.STATE_COLORS["W"], lw=2, label="Wake responders"),
        Line2D([0], [0], color=F3.STATE_COLORS["N"], lw=2, label="NREM responders"),
        Line2D([0], [0], color=F3.STATE_COLORS["R"], lw=2, label="REM responders"),
        Line2D([0], [0], color=F3._COL_NON, lw=F3._LW_NON, ls="--",
               label="Non-responders"),
    ], loc="upper center", bbox_to_anchor=(0.55, 0.995), ncol=4, frameon=False,
       fontsize=F3._TK)

    # Stimulus headers, centred on each stimulus block's own three state columns.
    for stim in STIMS:
        a = fig.add_subplot(gs[0, cm[(stim, "base")]]); pa = a.get_position()
        b = fig.add_subplot(gs[0, cm[(stim, "R")]]);    pb = b.get_position()
        plt.delaxes(a); plt.delaxes(b)
        x0, x1 = pa.x0, pb.x1
        fig.patches.append(FancyBboxPatch(
            (x0, 0.938), x1 - x0, 0.026,
            boxstyle="round,pad=0.002,rounding_size=0.004",
            transform=fig.transFigure, facecolor="white",
            edgecolor="#8a9098", linewidth=0.9, zorder=0, clip_on=False))
        fig.text((x0 + x1) / 2, 0.951, stim.upper(), ha="center", va="center",
                 fontsize=F3._TITLE, fontweight="bold", color="#222")

    kept = []
    for di, region, tier, rows in blocks:
        ok = _draw_region(fig, gs, cm, rows, region, tier, lfp_agg, schema, resp_keys)
        print(f"  {'OK  ' if ok else 'MISS'} {DIVISIONS[di][1]:10s} {region}")
        if ok:
            kept.append(region)

    _division_labels(fig, gs, cm, blocks)

    # Both names are LITERALS on purpose. code/qc/audit_figure_outputs.py finds a
    # producer's outputs by matching FIG_DIR / "<name>.png"; a path built by
    # interpolating the extension does not match, and the figure then reports as having
    # no declared output -- which drops it out of the staleness audit entirely. That is
    # why fig3_psth.py reads as NO OUTPUT DECLARED, and this one should not join it.
    png = FIG_DIR / "fig3_main_regions.png"
    pdf = FIG_DIR / "fig3_main_regions.pdf"
    for p in (png, pdf):
        fig.savefig(p, dpi=F3._DPI, bbox_inches="tight")
        print(f"wrote {p}")
    plt.close(fig)
    print(f"\n{len(kept)}/{len(blocks)} region blocks drawn: {', '.join(kept)}")


if __name__ == "__main__":
    render()
