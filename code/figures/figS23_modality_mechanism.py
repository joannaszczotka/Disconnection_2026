#!/usr/bin/env python
"""Fig S23 -- the mechanism figure for the two modalities main fig 5 does not show.

Main fig 5 makes its case on PUFF. This is the same evidence for FLASH and CLICK, so a
reader can see that the mechanism is not a property of one stimulus:

  A  FLASH   heatmaps + population ridges (wake / NREM / REM), and underneath, the Allen
             dorsal-cortex film of cortical recruitment, 30-160 ms
  B  CLICK   the same

The film shows the three OFF strata and the three REM crowding bins. The "no OFF" row is
DROPPED FROM THE DRAWING (not from the build -- it is what every NREM row is baselined on),
and the early- and late-OFF rows carry a dashed vertical line at that stratum's median OFF
onset, so a reader can see where inside the binning window the OFF actually arrived. Both
match fig 5.

STIMULUS SPLIT CHANGED 2026-11-06. Main fig 5 was click and this figure was flash+puff;
fig 5 moved to puff, so this moved to flash+click. The rule is unchanged -- this figure
shows the two modalities the main figure does not -- and nothing else about the build
differs, so the two versions are directly comparable panel for panel.

Each block is fig 5's panels A and B rebuilt for that stimulus. Everything that draws is
shared with code/figures/fig5_mechanism.py -- same heatmap normalisation, same row
ordering, same film rows, same colour map -- so the three modalities are directly
comparable and cannot drift apart.

TWO THINGS ARE DELIBERATELY SHARED ACROSS THE TWO BLOCKS, and they are what make the
comparison honest:

  * the heatmap colour scale (norm="wake_peak", CMAX fixed), so a dark band in B means
    the same thing it means in A;
  * the FILM colour cap, computed ONCE across both stimuli per row group rather than per
    stimulus. fig 5 caps within its single stimulus, which is right there and wrong here:
    capping each modality on its own would make a weak stimulus look as bright as a
    strong one. The old S22 shared its cap across all three stimuli for the same reason.

POPULATIONS DO NOT NEST. build_panelC(stimulus=...) keeps every wake-responder row for
that stimulus, so a neuron responding to several appears in several blocks. The two n's
here and the n in fig 5 do not sum to the pooled figure, and should not.

RUN
    DISCO_ARTIFACT=masked DISCO_COHORT=standard python code/figures/figS23_modality_mechanism.py

  Cold, the two panel-A builds cost a few minutes each (psth_cache), and each film ~30 s.

PROVENANCE. Generated from the same section assembly as fig5_mechanism.py (harvested
2026-11-03 from the gitignored mechanism_figure.ipynb); only the final assembly differs.
See fig5_mechanism.py's docstring for what each section is and for the three defects
fixed on the way in.

SUPERSEDES the previous fig S23 (cortical spread across OFF strata),
code/figures/figS23_cortical_spread_off_strata.py, which is left in place.
"""
import os as _os_h, sys as _sys_h
from pathlib import Path as _Path_h

_REPO = _Path_h(__file__).resolve().parents[2]
_sys_h.path.insert(0, str(_REPO / "code"))
import config as _cfg

FIG_DIR = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Block A and block B. Puff is main fig 5 and is deliberately absent here.
# Click and puff share one parquet (active_timecourse_click-puff.parquet) and are split
# out of it by _film_build's `stim` filter, so swapping which of the two appears here is
# a change of two strings and nothing else -- no staging is rebuilt.
BLOCKS = [("A", "flash", "FLASH", "active_timecourse.parquet"),
          ("B", "click", "CLICK", "active_timecourse_click-puff.parquet")]

PANEL_A_STIM = None   # set per block by the assembly; kept so the vendored code resolves
PANEL_B_STIM = None

_RES_LABEL = {}

# ═════════════════════════
# SECTION 1 · per-neuron matrices (vendored: 04_rem_crowding/_shared_builds.py)
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
"""Shared data builds for the REM d-prime / mechanisms analyses.

EXTRACTED 2026-10-03 from `11_newcomers/mechanisms.ipynb` cells 1 and 3, verbatim.

WHY A SIDECAR AND NOT A MODULE. These builders pass state through the caller's
globals(): `_SRC_RAW` opens with `RAWm = {}` and then references `Wm` / `Nm`, which
`_SRC_PERNEURON` defines. That only works in one shared namespace. Converting it to a
module with imports would mean rewriting that coupling into explicit returns, which is
exactly where a number changes quietly. So this file is `exec`'d into globals() the same
way the notebook cells were, and the semantics are unchanged by construction:

    if "ensure_perneuron" not in globals():
        exec(open(".../_shared_builds.py").read(), globals())

WHY IT MOVED. `mechanisms.ipynb` was a scratch notebook: 22 of its 25 code cells had no
outputs, its two figures were a layout mockup and an mpimg load of pre-made PNGs, one
cell is marked "NOT BUILDABLE YET", and its d-prime work (cells 33-39, an explicit
v1/v2/v3 iteration trail) had already been split out into `04_rem_crowding/rem_dprime.ipynb`.
Nothing downstream cited it; its only live function was hosting these builders.

PROVENANCE WARNING CARRIED OVER FROM cell 1. One input below is read from the PRE
stimulus-time-fix archive ON PURPOSE. It must NOT be repointed to the corrected tree --
see `notebooks/REPOINTING_STATUS.md`, which calls this out explicitly.
"""

# ==========================================================================
# mechanisms.ipynb cell 1 -- paths and constants
# ==========================================================================
import os, json, warnings
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
warnings.filterwarnings("ignore")

# Repo root, resolved rather than hardcoded: this module is tracked and gets exec'd by
# code/figures/figS25_rem_headroom.py, so it has to work on a clone. It is read with
# exec(..., globals()), which means __file__ here is the CALLER's path, not this file's
# -- so search upward from the caller AND from the working directory, and let DISCO_REPO
# override both. The old literal is gone; a wrong root used to fail as missing inputs.
from pathlib import Path as _Path
def _find_repo():
    env = os.environ.get("DISCO_REPO", "").strip()
    if env:
        return _Path(env).resolve()
    seeds = []
    _f = globals().get("__file__")
    if _f:
        seeds.append(_Path(_f).resolve())
    seeds.append(_Path.cwd().resolve())
    for seed in seeds:
        for cand in [seed, *seed.parents]:
            if cand.name == "Disconnection" and (cand / "code" / "config.py").is_file():
                return cand
    raise RuntimeError(
        "_shared_builds.py cannot locate the Disconnection repo root. Set DISCO_REPO, "
        "or run from inside the repo."
    )

REPO = str(_find_repo())
MAN  = str(_Path(REPO).parent)
REV  = f"{MAN}/revision/outputs"          # the RAW tree; see _art() below
import sys as _sys
if f"{REPO}/code" not in _sys.path:
    _sys.path.insert(0, f"{REPO}/code")
import config as _cfg
FIGS = f"{REPO}/notebooks/figs_mechanisms"; os.makedirs(FIGS, exist_ok=True)

# pre-fix input, read from the archive ON PURPOSE (see provenance warning)
OT = (f"{REPO}/data/archive/prefix_stale_2026-09-02/r_stats/off_lmm/inputs/"
      "off_truncation_aligned/per_trial.csv")

# ── ARTIFACT-AWARE INPUT RESOLUTION (2026-10-29) ────────────────────────────────
# Every input below used to be f"{REV}/..." -- an absolute path into the RAW tree.
# DISCO_ARTIFACT=masked therefore did NOTHING here, while config.describe() printed a
# masked banner, so every figure built on these matrices (the published REM composite
# included) was raw under a masked label.
#
# Not every product has a masked twin: at the time of writing only psth_cache.parquet
# and per_neuron_state.parquet do, and the rest exist raw only. A silent fallback is
# exactly what hid the problem, so each file records which tree it came from and the
# banner prints it. A figure drawn from a mixed set is still mixed -- the banner is
# there so that is visible rather than assumed.
_ART = str(_cfg.REVISION_OUT)          # == REV under DISCO_ARTIFACT=raw
_PROV = {}


def _art(rel):
    a, r = os.path.join(_ART, rel), os.path.join(REV, rel)
    use = a if os.path.exists(a) else r
    _PROV[rel] = "masked" if (use == a and _ART != REV) else "raw"
    return use


# dorsal_parcellation.npz is artifact-INVARIANT: it holds a 342x414 int16 Allen
# dorsal-surface label image plus its codes/res/bbox, and no neural data at all. There is
# nothing in it a PSTH mask could reach, so it reads the shared root and is excluded from
# the MIXED tally rather than counted as a silent fallback.
PARC = os.path.join(REV, "dorsal_parcellation.npz")
PER  = _art("all_animals_off_periods.parquet")
RT   = _art("all_animals_responder_tc.parquet")
WRT  = _art("all_animals_wake_resp_tc.parquet")
PSTH = _art("psth_cache.parquet")
PNS  = _art("rem_ceiling/per_neuron_state.parquet")
# empirical_dprime_full is artifact-INVARIANT, not a raw fallback. Its windows
# ([-0.15, 0) and [0.02, 0.15)) end 45 ms before the edited band [0.1975, 0.3425], and the
# raw and masked per-trial trees are identical inside them -- max|diff| exactly 0.0, not
# merely small (code/controls/dprime_artifact_invariance.py reproduces the check). So it
# reads the shared root under every DISCO_ARTIFACT setting and is excluded from the MIXED
# tally below, instead of being counted as a silent fallback.
#   This does NOT cover _SRC_DPR's recruitment metric, whose evk = [0, 0.2) takes one
#   edited bin, nor the heatmaps, which span to 0.4 s.
DPR  = os.path.join(REV, "empirical_dprime_full.parquet")

for p in [OT, PER, RT, WRT, PSTH, PNS, DPR]:
    assert os.path.exists(p), f"MISSING input: {p}"

print(_cfg.describe().splitlines()[0])
if _cfg.ARTIFACT != "raw":
    _stale = [k for k, v in _PROV.items() if v == "raw"]
    for k, v in _PROV.items():
        print(f"  [{v:6s}] {k}")
    if _stale:
        print(f"  !! {len(_stale)} of {len(_PROV)} inputs have no {_cfg.ARTIFACT} build "
              f"and fell back to RAW -- results are MIXED")

SC = {"W":"#3A3A3A","N":"#3B6EA5","R":"#C7382D"}
SN = {"W":"Wake","N":"NREM","R":"REM"}
STR_C = {"noOFF":"#1a1a1a","atOnset":"#7048e8","eG":"#C7382D","lG":"#E0855A"}
CORTEX = ["VISp","VISpm","VISa","VISam","SSp","MOp","MOs","ACA","RSP"]

mpl.rcParams.update({
    "figure.dpi":110,"savefig.dpi":190,"font.family":"sans-serif",
    "font.sans-serif":["Helvetica Neue","Helvetica","Arial","DejaVu Sans"],
    "font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,
    "figure.facecolor":"white","axes.facecolor":"white","axes.edgecolor":"#5a6066",
    "xtick.color":"#5a6066","ytick.color":"#5a6066","pdf.fonttype":42,
})
print("inputs OK ->", FIGS)

# ==========================================================================
# mechanisms.ipynb cell 3 -- shared data builds
# ==========================================================================
# ── SHARED DATA BUILDS · run this once; every panel cell calls into it ──
# The panel cells used to depend on each other's leftover variables, so running one on its
# own (or after a kernel restart) raised NameError — cell 24 wanted ZM/_rm from cell 8,
# cell 28 wanted RAWm/HZMAX from cell 10, and so on. The builds now live here, once, and
# each is idempotent: calling it again is free unless force=True.
#   ensure_perneuron()   -> times, pre, band, ctl, Wm/Nm/Rm, pk, keep, idxord,
#                           dWa/dNa/dRa, _rm, _rsem, ZM, RAWm, HZMAX, N_REM, NOISE, LAT
#   ensure_percolation() -> tg, BM, ORDER, VMAX_B, ONSET, NTR, MC, STRATA, ob, pb, R, Wk
#   ensure_remtrials()   -> REMt, REMp, BLAB, TH_ON
_SRC_PERNEURON   = r'''# COHORT (2026-10-30). Both products are 31-animal SUPERSETS and cohort is a read-time
# filter, so under DISCO_COHORT=standard everything built here -- and `wr`, which every
# downstream panel merges against -- was silently 31 animals, not 28. Measured drops:
# psth_cache 49,647,680 -> 48,719,840 (1.9%), per_neuron_state 277,984 -> 273,160 (1.7%).
# Filtering at the read is what makes the whole module cohort-correct, because `wr` is
# derived from `ps` and propagates to every consumer.
P  = _cfg.select_cohort(pd.read_parquet(PSTH), "probe")
ps = _cfg.select_cohort(pd.read_parquet(PNS))          # default key subject_expt_probe

wr = (ps[(ps.state=="W") & (ps.is_responder==1)]
      [["subject_expt_probe","cluster_ids","stimulus"]].drop_duplicates())
wr.columns = ["probe","cluster_ids","stimulus"]

Pw = P.merge(wr, on=["probe","cluster_ids","stimulus"])
Pw = Pw[(Pw.bin_time>=-0.2) & (Pw.bin_time<0.4)]
times = np.sort(Pw.bin_time.unique()); key=["probe","cluster_ids","stimulus"]

def mat(state):
    return (Pw[Pw.state==state]
            .pivot_table(index=key, columns="bin_time", values="fr_hz", aggfunc="mean")
            .reindex(columns=times))

Wm, Nm, Rm = mat("W"), mat("N"), mat("R")
common = Wm.index.intersection(Nm.index).intersection(Rm.index)
Wm, Nm, Rm = Wm.loc[common], Nm.loc[common], Rm.loc[common]

pre = times < 0
evk = (times>=0) & (times<0.15)
T_EVK = 0.15

def pois_d(M):
    b = M.loc[:,pre].mean(axis=1); e = M.loc[:,evk].mean(axis=1)
    return ((e-b).clip(lower=0)) * np.sqrt(T_EVK/b.clip(lower=0.1))

dW_all, dN_all, dR_all = pois_d(Wm), pois_d(Nm), pois_d(Rm)

# ALL states referenced to the same zero = that neuron's own WAKE baseline, so REM's
# elevated resting rate survives instead of being subtracted away.
bW  = Wm.loc[:,pre].mean(axis=1)
Ws  = Wm.sub(bW, axis=0)
Ns_ = Nm.sub(bW, axis=0)
Rs  = Rm.sub(bW, axis=0)
pk = Ws.loc[:,(times>=0)&(times<0.2)].max(axis=1).replace(0,np.nan)
Wn, Nn_, Rn = Ws.div(pk,axis=0), Ns_.div(pk,axis=0), Rs.div(pk,axis=0)
keep = pk.notna() & (pk>0.5); Wn, Nn_, Rn = Wn[keep], Nn_[keep], Rn[keep]

lat   = Wn.loc[:,(times>=0)&(times<0.25)].values.argmax(axis=1)
order = np.argsort(lat); idxord = Wn.index[order]
dWa = dW_all.reindex(idxord).values
dNa = dN_all.reindex(idxord).values
dRa = dR_all.reindex(idxord).values
Wv = uniform_filter1d(Wn.values[order], 5, axis=1, mode="nearest")
Nv_ = uniform_filter1d(Nn_.values[order], 5, axis=1, mode="nearest")
Rv = uniform_filter1d(Rn.values[order], 5, axis=1, mode="nearest")
N_REM = len(Wv)

# honest retention numbers for the caption
mW = np.nanmean(Wv, axis=0); mN_ = np.nanmean(Nv_, axis=0); mR = np.nanmean(Rv, axis=0)
# signed baseline elevation per neuron, in units of its own wake-evoked peak (for the strip)
bl = {k: (M.loc[:,pre].mean(axis=1) - bW).div(pk)[keep].reindex(idxord).values
      for k, M in [("W",Wm), ("N",Nm), ("R",Rm)]}
print("baseline - wake baseline (frac of wake peak):  " +
      "  ".join(f"{k} med {np.nanmedian(v):+.3f} / mean {np.nanmean(v):+.3f}" for k,v in bl.items()))
band = (times>=0)&(times<0.2)
# Retention must be measured on the RESPONSE alone. The heatmap is wake-referenced (so the
# raised REM baseline stays visible), but that means mR includes the baseline offset — using it
# here would report response+baseline and inflate retention. So subtract each state's OWN
# baseline for this one statistic.
_rm = {}
for _k, _M in [("W",Wm), ("N",Nm), ("R",Rm)]:
    _r = (_M.sub(_M.loc[:,pre].mean(axis=1), axis=0)
            .div(pk, axis=0)[keep].reindex(idxord))
    _rm[_k] = np.nanmean(uniform_filter1d(_r.values, 5, axis=1, mode="nearest"), axis=0)
ret  = np.nanmax(_rm["R"][band]) / np.nanmax(_rm["W"][band])
retN = np.nanmax(_rm["N"][band]) / np.nanmax(_rm["W"][band])
# ── NOISE CONTROL ─────────────────────────────────────────────────────────────
# An equal-length PRE-stimulus window, scored with exactly the same statistic as the evoked
# window. Any statistic that is bigger in the evoked window only because REM is noisier will
# show up here. REM's pre-stim max is ~3x Wake's, which is why a raw heatmap makes REM's
# fluctuation look like a response.
_nev = int(band.sum())
_ci  = np.where(pre)[0][-_nev:]
ctl  = np.zeros(len(times), bool); ctl[_ci] = True

# The ratio MUST be per-neuron. Computed on the population mean, noise averages away across
# 30k neurons and every state scores 10-80x, which would make REM look strongly responsive.
NOISE = {}
_RESPM = {}
for _k, _M in [("W",Wm), ("N",Nm), ("R",Rm)]:
    _z = (_M.sub(_M.loc[:,pre].mean(axis=1), axis=0).div(pk, axis=0)[keep].reindex(idxord))
    _v = uniform_filter1d(_z.values, 5, axis=1, mode="nearest")
    _RESPM[_k] = _v
    per_a = np.nanmax(_v[:,band], axis=1); per_b = np.nanmax(_v[:,ctl], axis=1)
    NOISE[_k] = dict(evk=float(np.nanmedian(per_a)), ctl=float(np.nanmedian(per_b)),
                     ratio=float(np.nanmedian(per_a)/np.nanmedian(per_b)),
                     frac_beats=float(np.nanmean(per_a > per_b)), rowmax_ctl=per_b)
_rsem = {k: np.nanstd(v,axis=0)/np.sqrt(np.sum(~np.isnan(v[:,0]))) for k,v in _RESPM.items()}

# ── HEATMAP BRIGHTNESS = z-score (signal-to-noise), NOT raw rate ──────────────
# Dividing by each neuron's own WAKE peak (any variant) leaves REM bright for two reasons
# that have nothing to do with a stimulus: its baseline is +0.42 of the wake peak, and its
# ongoing fluctuation is ~3x Wake's. Measured that way REM's PRE-stimulus band already sits
# at 0.72 on a 0-1 scale, so entire rows render bright before the stimulus arrives and the
# eye completes a "cascade" that is not in the data.
# z = (rate - own baseline) / own pre-stimulus SD equalises the noise floor across states
# (all land at ~1.56), so brightness reflects evidence of stimulus locking.
ZM = {}
for _k, _M in [("W",Wm), ("N",Nm), ("R",Rm)]:
    _ob = _M.loc[:,pre].mean(axis=1)
    _sd = _M.loc[:,pre].std(axis=1).clip(lower=0.1)      # floor guards near-silent units
    _z  = _M.sub(_ob, axis=0).div(_sd, axis=0)[keep].reindex(idxord)
    ZM[_k] = uniform_filter1d(_z.values, 5, axis=1, mode="nearest")
print("=== heatmap brightness: z-score. noise floor is equalised by construction ===")
for _k in ["W","N","R"]:
    _p = np.nanmedian(np.nanmax(ZM[_k][:,ctl],axis=1)); _e = np.nanmedian(np.nanmax(ZM[_k][:,band],axis=1))
    print(f"  {_k}: pre-stim z {_p:5.2f} | evoked z {_e:5.2f} | evoked z>2 in "
          f"{100*np.nanmean(np.nanmax(ZM[_k][:,band],axis=1)>2):5.1f}% of neurons "
          f"(pre-stim {100*np.nanmean(np.nanmax(ZM[_k][:,ctl],axis=1)>2):5.1f}%)")
print("=== PER-NEURON evoked vs equal-length pre-stim window (median across neurons) ===")
for _k in ["W","N","R"]:
    d = NOISE[_k]
    print(f"  {_k}: evoked max {d['evk']:6.3f} | pre-stim max {d['ctl']:6.3f} "
          f"| ratio {d['ratio']:5.2f}x | neurons evoked>pre-stim {100*d['frac_beats']:5.1f}%")

# per-state responder peak latencies -> drives the fig5-style KDE intensity fill
_ei = np.where(band)[0]
RFLAG, LAT = {}, {}
for _st, _V in [("W",_RESPM["W"]), ("N",_RESPM["N"]), ("R",_RESPM["R"])]:
    _f = ps[ps.state==_st][["subject_expt_probe","cluster_ids","stimulus","is_responder"]].drop_duplicates()
    _f.columns = ["probe","cluster_ids","stimulus","flag"]
    RFLAG[_st] = (idxord.to_frame(index=False).merge(_f, on=["probe","cluster_ids","stimulus"],
                  how="left").fillna({"flag":0}).flag.values.astype(bool))
    _m = RFLAG[_st]
    LAT[_st] = (times[_ei[np.nanargmax(_V[_m][:,band], axis=1)]] if _m.sum() else np.array([]))
print("responder peak-latency pools (n, median ms): " + "  ".join(
    f"{k} n={len(v):,}" + (f" med {1000*np.median(v):.0f}ms" if len(v) else "") for k,v in LAT.items()))

# REM-responder flag on the same, ordered index — the visible REM band is NOT uniform
_rr = ps[ps.state=="R"][["subject_expt_probe","cluster_ids","stimulus","is_responder"]].drop_duplicates()
_rr.columns = ["probe","cluster_ids","stimulus","rem_resp"]
_ix = idxord.to_frame(index=False).merge(_rr, on=["probe","cluster_ids","stimulus"],
                                         how="left").fillna({"rem_resp":0})
isRemResp = _ix.rem_resp.values.astype(bool)
# Decomposition must use the RESPONSE (own baseline removed). Rv is wake-referenced, so both
# groups would otherwise be dominated by REM's baseline offset rather than by their response.
_Rresp = (Rm.sub(Rm.loc[:,pre].mean(axis=1), axis=0).div(pk, axis=0)[keep].reindex(idxord))
_Rr    = uniform_filter1d(_Rresp.values, 5, axis=1, mode="nearest")
mR_yes = np.nanmean(_Rr[isRemResp], axis=0)
mR_no  = np.nanmean(_Rr[~isRemResp], axis=0)
# NB both of these are max-window quantities and inherit REM's noise inflation; they are kept
# for reference but NOT drawn — the noise band below is the honest device.
_frac  = ps.merge(wr.rename(columns={"probe":"subject_expt_probe"}),
                  on=["subject_expt_probe","cluster_ids","stimulus"])
print("responder fraction among the SAME wake-responder set: " +
      "  ".join(f"{st} {100*_frac[_frac.state==st].is_responder.mean():.0f}%" for st in ["W","N","R"]))
print(f"REM band decomposition: responders {isRemResp.sum():,} ({100*isRemResp.mean():.1f}%) "
      f"peak {np.nanmax(mR_yes[band]):+.3f} | non-responders {(~isRemResp).sum():,} "
      f"peak {np.nanmax(mR_no[band]):+.3f}")
print(f"neurons {N_REM:,} | median d' W {np.nanmedian(dWa):.2f} -> N {np.nanmedian(dNa):.2f} -> R {np.nanmedian(dRa):.2f}")
print(f"RESPONSE peak retained (own-baseline removed): NREM {100*retN:.0f}%  REM {100*ret:.0f}%")'''
_SRC_PERCOLATION = r'''# ── responder cascade, Fig-12 style: rows = cortical AREAS, shared absolute Hz ──
ot = pd.read_csv(OT)
Nt = ot[ot.state=="N"].copy()
Nt["sess"] = Nt.subject_expt_probe.str.rsplit("_", n=1).str[0]
g = (Nt.groupby(["sess","stimulus","trial_time"])
       .agg(ns=("region","nunique"), koff=("has_truncating_off","sum"),
            onmed=("first_off_onset_ms","median")).reset_index())
g = g[g.ns>=3].copy(); g["cvg"] = g.koff/g.ns; g["tt"] = g.trial_time.round(2)
PERd = pd.read_parquet(PER)
f1 = PERd.groupby(["sess","stimulus","region","trial_time"]).onset_ms.min().reset_index()
prec = (f1[f1.onset_ms<50].groupby(["sess","stimulus","trial_time"])
        .region.nunique().rename("npre").reset_index())
prec["tt"] = prec.trial_time.round(2)
g = g.merge(prec[["sess","stimulus","tt","npre"]], on=["sess","stimulus","tt"],
            how="left").fillna({"npre":0})
g["pre_cov"] = g.npre/g.ns
def strat(pc, npre, cv, koff, on):          # modality_temporal_off Fig 12 rule
    if pc>=0.6 and npre>=3: return "atOnset"
    if cv==0: return "noOFF"
    if cv>=0.6 and koff>=3: return "eG" if on<130 else "lG"
    return "o"
g["st"] = [strat(*t) for t in zip(g.pre_cov, g.npre, g.cvg, g.koff, g.onmed)]

R = pd.read_parquet(RT); R["rate"] = R.s/R.n; R["tt"] = R.trial_time.round(2)
R = R.merge(g[["sess","stimulus","tt","st","onmed"]], on=["sess","stimulus","tt"], how="inner")
Wk = pd.read_parquet(WRT); Wk["rate"] = Wk.sr/Wk.nr

AREAS = ["VISpm","VISam","VISa","VISp","MOp","MOs","ACA","RSP","SSp"]
AREAS = [a for a in AREAS if a in R.region_base.unique()]
MC = {"VISp":"#C7382D","VISpm":"#C7382D","VISam":"#C7382D","VISa":"#C7382D","VISl":"#C7382D",
      "SSp":"#2E8B8B","SSs":"#2E8B8B","MOp":"#B8860B","MOs":"#B8860B","ACA":"#6C5CE0","RSP":"#6C5CE0"}
STRATA = ["W","noOFF","atOnset","eG","lG"]
SLAB = {"W":"WAKE","noOFF":"NREM · no OFF","atOnset":"global OFF at onset\\n(<50 ms)",
        "eG":"early global","lG":"late global"}
SCOL = {"W":"#3A3A3A","noOFF":"#3B6EA5","atOnset":"#7048e8","eG":"#C7382D","lG":"#E0855A"}
SNOTE = {"W":"the front marches across cortex","noOFF":"essentially Wake",
         "atOnset":"nothing gets through","eG":"cut short","lG":"runs further, then cut"}

tg = np.sort(R.bin_time.unique())
pb = (tg>=-0.2)&(tg<0); ob = (tg>=0)&(tg<=0.2)

# COMPOSITION MATCHING. Pooling every trial per stratum makes the columns incomparable: each
# stratum has a different session x stimulus mix, and pooling then reports mix differences as
# if they were OFF effects (it produced an early-global column ABOVE Wake). So restrict every
# column to the (session, stimulus) combinations that are present in ALL of them, and average
# per-session traces rather than pooling raw trials.
_ss = [set(map(tuple, R[R.st==s][["sess","stimulus"]].drop_duplicates().values))
       for s in STRATA[1:]]
_ss.append(set(map(tuple, Wk[["sess","stimulus"]].drop_duplicates().values)))
COMMON_SS = set.intersection(*_ss)
print(f"composition-matched (session x stimulus) cells: {len(COMMON_SS)}")

def _restrict(d):
    k = list(zip(d.sess, d.stimulus))
    return d[[x in COMMON_SS for x in k]]

def tcA(area, s):
    """mean baseline-subtracted responder rate (Hz): per-session traces, then averaged."""
    if s == "W":
        d = _restrict(Wk[Wk.region_base==area]); tcol = "trial_time"
    else:
        d = _restrict(R[(R.region_base==area) & (R.st==s)]); tcol = "tt"
    if d.empty: return None, 0
    nt = d[["sess",tcol]].drop_duplicates().shape[0]
    per = (d.groupby(["sess","stimulus","bin_time"]).rate.mean()
            .unstack("bin_time").reindex(columns=tg))
    per = per.sub(per.loc[:, pb].mean(axis=1), axis=0)      # baseline-subtract per session
    return per.mean(axis=0).values, nt

TC  = {(a,s): tcA(a,s) for a in AREAS for s in STRATA}
NTR = {s: max(TC[(a,s)][1] for a in AREAS) for s in STRATA}

# order areas by their no-OFF peak time; drop areas with no real response
lat, pkA = {}, {}
for a in AREAS:
    v,_ = TC[(a,"noOFF")]
    if v is not None and np.nanmax(v[ob])>0:
        lat[a] = tg[np.nanargmax(np.where(ob,v,-1e9))]*1000; pkA[a] = np.nanmax(v[ob])
    else: lat[a] = 1e9; pkA[a] = np.nan
mxp   = np.nanmax([pkA[a] for a in AREAS if np.isfinite(pkA[a])])
ORDER = sorted([a for a in AREAS if np.isfinite(pkA[a]) and pkA[a] > 0.12*mxp], key=lambda a: lat[a])

# SHARED absolute Hz scale, from the no-OFF peaks (as in Fig 12)
VMAX_B = float(np.nanpercentile([pkA[a] for a in ORDER], 90))
ONSET = {s: float(R[R.st==s].onmed.median()) for s in ["atOnset","eG","lG"]}

def Bmat(s):
    M = np.full((len(ORDER), len(tg)), np.nan)
    for i,a in enumerate(ORDER):
        v,_ = TC[(a,s)]
        if v is not None: M[i] = v
    return M
BM = {s: Bmat(s) for s in STRATA}
print(f"areas (by no-OFF peak time): {ORDER}")
print(f"shared VMAX = {VMAX_B:.2f} Hz | median OFF onset  eG {ONSET['eG']:.0f}ms  lG {ONSET['lG']:.0f}ms")
print("peak Hz vs Wake:  " + "  ".join(
    f"{s} {100*np.nanmax(np.nanmean(BM[s],0)[ob])/np.nanmax(np.nanmean(BM['W'],0)[ob]):.0f}%"
    for s in STRATA[1:]))'''
_SRC_REMTRIALS   = r'''# ── R2 + R3: REM trials stratified by widespread intrinsic activation ──
# TWO VINTAGES, deliberately, because they must each be internally consistent:
#   R3 (graded) is self-contained in per_trial.csv -> use the FRESH post-fix build
#   R2 (heatmap) must merge on trial_time with all_animals_responder_tc.parquet, which is a
#      PRE-fix August cache. Post-fix trial times no longer align with it (the merge returns 0
#      rows — correctly, since the stimulus-time correction moved them), so R2 uses the archived
#      pre-fix per_trial.csv. Panel B has exactly the same constraint and the same pairing.
#   The real fix for both is regenerating all_animals_responder_tc on post-fix data.
PT_FRESH = "/Volumes/npx_nfs/shared_s3/disco-per-cl/psths/population_classes_v14_200ms_per_trial_early100ms/per_trial.csv"
PT_PREFIX = ("/Volumes/npx_nfs/shared_s3/disco-per-cl/psths/psths_beforestimtimescorr/"
             "population_classes_v14_200ms_per_trial_early100ms/per_trial.csv")

def _load(p):
    x = pd.read_csv(p); x = x[x.threshold=="bs1sd"].copy()
    x["sess"] = x.subject_expt_probe.str.rsplit("_", n=1).str[0]
    return x
pt      = _load(PT_FRESH)     # R3
pt_pre  = _load(PT_PREFIX)    # R2, to match the pre-fix responder_tc

def _trials(x):
    th = x.ongoer.quantile(0.60)
    t = (x.groupby(["sess","stimulus","state","trial_time"])
           .agg(nreg=("region","nunique"), n_on=("ongoer", lambda v:(v>th).sum()),
                newcomer_m=("newcomer","mean"), persister_m=("persister","mean"),
                ongoer_m=("ongoer","mean")).reset_index())
    t = t[t.nreg>=3].copy(); t["wide"]=t.n_on/t.nreg; t["tt"]=t.trial_time.round(2)
    t["cb"] = pd.cut(t["wide"], [-.01,.001,.34,.67,1.01], labels=["none","low","mid","widespread"])
    return t, th
BLAB = ["none","low","mid","widespread"]
REMt,  TH_ON  = (lambda t,h:(t[t.state=="R"].copy(),h))(*_trials(pt))       # FRESH  -> R3
REMp,  TH_PRE = (lambda t,h:(t[t.state=="R"].copy(),h))(*_trials(pt_pre))   # PREFIX -> R2
print(f"R3 (post-fix): {len(REMt):,} REM trials | threshold p60 = {TH_ON:.3f}")
print(f"R2 (pre-fix) : {len(REMp):,} REM trials | threshold p60 = {TH_PRE:.3f}")
print(REMt.groupby("cb",observed=True).agg(n=("wide","size"), newcomer=("newcomer_m","mean")).to_string())
_unused = (pt.groupby(["sess","stimulus","state","trial_time"])
        .size().reset_index())

'''

_SRC_RAW = '# ── C1: RAW Hz. no normalisation, no baseline subtraction, no reference state ──\nRAWm = {}\nfor _k, _M in [("W",Wm), ("N",Nm), ("R",Rm)]:\n    RAWm[_k] = _M.reindex(idxord)\n_cm = RAWm["W"].dropna(how="all").index\nfor _k in RAWm: RAWm[_k] = RAWm[_k].loc[_cm]\nRAWv = {k: uniform_filter1d(v.values, 5, axis=1, mode="nearest") for k,v in RAWm.items()}\nnC   = len(_cm)\nremB = RAWm["R"].loc[:,pre].mean(axis=1).values          # REM resting rate, Hz\n\n_allv = np.concatenate([v[np.isfinite(v)] for v in RAWv.values()])\nHZMAX = float(np.nanpercentile(_allv, 95))\nprint(f"C1 RAW: {nC:,} neurons, same order as C2 | shared scale 0-{HZMAX:.1f} Hz "\n      f"(p95; p99 = {np.nanpercentile(_allv,99):.1f} Hz saturates)")\nMU = {k: np.nanmean(v, axis=0) for k,v in RAWv.items()}\nfor k,lab in [("W","Wake"),("N","NREM"),("R","REM")]:\n    b = MU[k][pre].mean(); pkv = MU[k][band].max()\n    print(f"  {lab:5s} baseline {b:6.3f} Hz | peak {pkv:6.3f} Hz | rise {pkv-b:+6.3f} Hz "\n          f"({100*(pkv-b)/b:+5.1f}%)")\n\n'

_SRC_DPR = 'TH_HZ = 0.5   # absolute detector, same for every state\n\nPc = P.merge(wr, on=["probe","cluster_ids","stimulus"])\nPc = Pc[(Pc.bin_time>=-0.2) & (Pc.bin_time<0.4) & (Pc.region.isin(CORTEX))]\ntt = np.sort(Pc.bin_time.unique()); pre_c=(tt<0); evk_c=(tt>=0)&(tt<0.2)\n\nrec = {}\nfor st in ["W","N","R"]:\n    d = Pc[Pc.state==st]\n    if d.empty: rec[st]=np.nan; continue\n    pv = d.pivot_table(index="region", columns="bin_time", values="fr_hz", aggfunc="mean").reindex(columns=tt)\n    ev = pv.loc[:,evk_c].mean(axis=1) - pv.loc[:,pre_c].mean(axis=1)\n    rec[st] = float((ev > TH_HZ).mean())\n\nE = pd.read_parquet(DPR)\nEw = E.merge(wr.rename(columns={"probe":"probe"}), on=["probe","cluster_ids","stimulus"])\ndpr = {st: float(Ew[Ew.state==st].emp_dp.median()) for st in ["W","N","R"]}\n\nsumm = pd.DataFrame({"state":["W","N","R"],\n                     "recruitment":[rec[s] for s in ["W","N","R"]],\n                     "median_dprime":[dpr[s] for s in ["W","N","R"]]})\nprint(summ.to_string(index=False))\nprint(f"\\ncortical areas matched in psth_cache: {sorted(Pc.region.unique())}")'

EXC, INH, WK = "#3B6EA5", "#C7382D", "#3A3A3A"   # shared palette

def ensure_raw(force=False):
    ensure_perneuron()
    if force or "RAWm" not in globals(): exec(_SRC_RAW, globals())

def ensure_dpr(force=False):
    ensure_perneuron()
    if force or "dpr" not in globals(): exec(_SRC_DPR, globals())

def ensure_perneuron(force=False):
    if force or "ZM" not in globals(): exec(_SRC_PERNEURON, globals())

def ensure_percolation(force=False):
    if force or "BM" not in globals(): exec(_SRC_PERCOLATION, globals())

def ensure_remtrials(force=False):
    if force or "REMt" not in globals(): exec(_SRC_REMTRIALS, globals())

print("shared builds ready: ensure_perneuron() · ensure_percolation() · ensure_remtrials()")

# ════════════════
# SECTION 2 · panel A heatmaps + ridges (vendored: 04_rem_crowding/_panelC_orderings.py)
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
"""Panel C of the REM figure, with the row ORDERING as a parameter.

EXTRACTED 2026-10-29 from `rem_dprime.ipynb` cell 46 (`# @PANEL_C`). The drawing is
unchanged -- same selection, same per-neuron normalisation, same colormap, same
figure size -- so this reproduces that panel byte-for-byte when called with
order="crowding". The only thing lifted out is `_o`, the row order.

Exec'd into globals() the same way `_shared_builds.py` is, and for the same reason:
it builds on the matrices that file leaves in the caller's namespace (Wm, RAWm,
times, pre, band).

    if "ensure_panelC" not in globals():
        exec(open(".../_panelC_orderings.py").read(), globals())
    ensure_panelC(); draw_panelC("latency")

DIFFERENCE FROM cell 46, deliberate, two of them:

  1. COHORT. `psth_cache.parquet` is the 31-animal superset and `_shared_builds.py`
     applies no cohort filter, so cell 46 draws whatever is in the cache. Here the
     neuron index is passed through `config.select_cohort` (keyed on the `probe`
     index level), so the panel follows DISCO_COHORT like every other figure.

  2. DEAD CODE DROPPED. Cell 46 carries a copy of panel A's ceiling/ladder build and
     loads `empirical_dprime_full.parquet` for an AUROC strip; neither is drawn by
     panel C -- the d'/AUROC strips moved to row E. Not reproduced.
"""
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import uniform_filter1d

# VENDORED 2026-11-03 into code/figures/_fig5/ so fig5_mechanism.py needs nothing from
# notebooks/. The only edit to the original is this path: it was an absolute literal
# pointing at the repo's code/ directory, which is now two levels up from this file.
import os as _os_pc
_PC_CFG_PATH = _os_pc.path.join(
    _os_pc.path.dirname(_os_pc.path.dirname(_os_pc.path.dirname(_os_pc.path.abspath(__file__)))),
    "code")

# colour key, matching the rest of the REM figure
_PC_EXC, _PC_INH, _PC_WK = "#3B6EA5", "#C7382D", "#3A3A3A"


def _pc_cohort_mask(index):
    """Keep the neurons whose `probe` index level is in DISCO_COHORT."""
    import sys as _s
    if _PC_CFG_PATH not in _s.path:
        _s.path.insert(0, _PC_CFG_PATH)
    import cohort as _co
    probes = index.get_level_values("probe").astype(str)
    return np.array([_co.in_cohort(p) for p in probes]), _co.COHORT


# cell 46's tier rule, kept verbatim. regions.py carries no thalamus set, so the
# thalamic nuclei stay an explicit literal here as they are there.
_PC_TH = {"PO","MD","VPM","VPL","LD","LP","LGd","LGv","VAL","VM","PF","CL","CM","PCN",
          "PVT","RT","MGv","MGm","MGd","MH","LH"}
_PC_SUBDIV = r"^(SC(dg|dw|ig|iw|op|sg|zo)|IC[cde])$"


def _pc_tiers(index):
    """region_base + tier per neuron, looked up from per_neuron_state by (probe, cluster).

    Imported BY PATH from the repo's canonical regions.py rather than through
    sys.path: cell 46 inserts `revision/` and relies on `regions` resolving to the
    shim there, which only works if nothing else has already bound that name.
    """
    import importlib.util as _ilu, re as _re
    _spec = _ilu.spec_from_file_location("_pc_regions", f"{_PC_CFG_PATH}/regions.py")
    _m = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_m)
    _CX, _BS = _m.CORTEX_SET, _m.BRAINSTEM_SET

    reg = (pd.read_parquet(PNS, columns=["subject_expt_probe", "cluster_ids", "region_base"])
             .drop_duplicates(["subject_expt_probe", "cluster_ids"])
             .set_index(["subject_expt_probe", "cluster_ids"])["region_base"])
    k = pd.MultiIndex.from_arrays([index.get_level_values("probe"),
                                   index.get_level_values("cluster_ids")])
    r = reg.reindex(k).to_numpy()

    def _tier(x):
        if x in _CX: return "cortex"
        if x in _PC_TH: return "thalamus"
        if x in _BS or _re.match(_PC_SUBDIV, str(x)): return "brainstem"
        return "other"

    return r, np.array([_tier(x) for x in r])


def build_panelC(stimulus=None):
    """One row per neuron: the selection, the normalised matrices and both sort keys.

    Selection, verbatim from cell 46 when `stimulus` is None: a neuron appears once,
    under the stimulus that drove its largest baseline-subtracted wake peak in
    0-200 ms. Normalisation is by that neuron's own ABSOLUTE wake peak (not
    baseline-subtracted), which is why the resting level reads as a fraction well
    below 1 rather than as 0.

    `stimulus="flash"|"click"|"puff"` instead keeps every wake-responder row for THAT
    stimulus. That is a different population, not a subset of the pooled one: the
    pooled panel shows each neuron under its best stimulus, so a neuron that responds
    to all three appears once there and three times across the three per-stimulus
    panels. Row counts therefore do not add up to the pooled n, and should not.
    """
    _bW = Wm.loc[:, pre].mean(axis=1)
    _pk = (Wm.sub(_bW, axis=0)).loc[:, band].max(axis=1)
    if stimulus is None:
        _sel = _pk.groupby(level=["probe", "cluster_ids"]).idxmax().values
    else:
        _lvl = list(Wm.index.names).index("stimulus")
        _sel = [k for k in Wm.index if k[_lvl] == stimulus]
        if not _sel:
            raise ValueError(f"stimulus={stimulus!r} matched no rows; have "
                             f"{sorted(set(Wm.index.get_level_values('stimulus')))}")
    _absPk = Wm.loc[:, band].max(axis=1)

    keepN = [k for k in _sel if k in set(RAWm["W"].index)]
    RN = {k: v.loc[keepN] for k, v in RAWm.items()}

    # cohort filter -- the one thing cell 46 does not do
    msk, cohort_name = _pc_cohort_mask(RN["W"].index)
    n0 = len(RN["W"])
    RN = {k: v[msk] for k, v in RN.items()}
    print(f"cohort {cohort_name}: {n0:,} -> {len(RN['W']):,} neurons "
          f"({n0 - len(RN['W']):,} dropped)")

    RAW = {k: np.asarray(RN[k].values, float) for k in ["W", "N", "R"]}
    ix = RN["W"].index
    den_peak = _absPk.reindex(ix).to_numpy()[:, None]                    # ABSOLUTE wake peak
    base_w   = _bW.reindex(ix).to_numpy()[:, None]                       # wake baseline
    den_exc  = _pk.reindex(ix).to_numpy()[:, None]                       # wake EXCURSION
    FRc = {k: v / den_peak for k, v in RAW.items()}                      # default scale

    # ── sort key 1 · crowding = REM resting level, as a fraction of own wake peak ──
    crowd = np.nanmean(FRc["R"][:, pre], axis=1)

    # ── sort key 2 · latency = time of the wake peak, 0-250 ms ────────────────────
    # measured on the same smoothed trace the heatmap draws, so a row's bright band
    # and its latency cannot disagree; baseline-subtracted, because the peak of the
    # RAW trace in a high-baseline neuron is not where its response is.
    lw = (times >= 0) & (times < 0.25)
    _w = uniform_filter1d(np.asarray(RN["W"].values, float), 5, axis=1, mode="nearest")
    _w = _w - np.nanmean(_w[:, pre], axis=1, keepdims=True)
    _wl = np.where(np.isfinite(_w[:, lw]), _w[:, lw], -np.inf)
    lat_ms = np.where(np.isfinite(_wl).any(axis=1),
                      times[lw][np.argmax(_wl, axis=1)] * 1000, np.nan)

    region, tier = _pc_tiers(RN["W"].index)
    _tc = pd.Series(tier).value_counts().to_dict()
    print("  tiers:", {k: int(v) for k, v in _tc.items()})

    return dict(RN=RN, FRc=FRc, RAW=RAW, den_peak=den_peak, den_exc=den_exc,
                base_w=base_w, crowd=crowd, lat_ms=lat_ms, n=len(RN["W"]),
                region=region, tier=tier)


# every key a drawing call may reach for; a PC built by an older version of this
# file is missing some of them, and a stale one must rebuild rather than KeyError
# halfway through a figure.
_PC_KEYS = {"RN", "FRc", "RAW", "den_peak", "den_exc", "base_w",
            "crowd", "lat_ms", "n", "region", "tier"}


_PC_CACHE = {}


def ensure_panelC(force=False, stimulus=None):
    """Build (or reuse) PC. `stimulus` selects a per-stimulus population; the result
    is cached per stimulus so switching back and forth costs nothing."""
    global PC
    key = stimulus
    cached = _PC_CACHE.get(key)
    stale = cached is None or not _PC_KEYS <= set(cached)
    if force or stale:
        _PC_CACHE[key] = build_panelC(stimulus=stimulus)
    PC = _PC_CACHE[key]
    return PC


# Every row has to be put on a common scale or the panel is a map of which neurons
# fire fast, not of what the states do to them. WHICH scale is a scientific choice,
# so the options are named, documented and switchable rather than implicit.
NORMS = {
    # key: (label, default CMAX)
    #
    # wake_peak -- FR / max(FR_wake). Denominator is ABSOLUTE, so a neuron's resting
    #   level is part of its own scale and REM's raised baseline stays visible as
    #   brightness. This is what makes the crowding panel show crowding. Cost: a row's
    #   CONTRAST depends on its baseline:peak ratio, so a high-baseline neuron reads as
    #   uniformly bright whether or not it responds.
    "wake_peak": ("fraction of own absolute wake peak", 1.15),
    #
    # wake_excursion -- (FR - baseline_wake) / (peak_wake - baseline_wake). 1.0 means
    #   "one full wake response above wake baseline". This is the manuscript's crowding
    #   index C on the same axis as the response, so REM resting level and REM response
    #   are directly comparable: a row whose REM pre-stimulus band sits near 1.0 has its
    #   own response excursion already used up by intrinsic firing.
    "wake_excursion": ("wake-evoked excursions above wake baseline", 1.5),
    #
    # z -- (FR - mean_pre) / sd_pre, per state, against that state's OWN pre-stimulus.
    #   Equalises the noise floor by construction, so brightness is DETECTABILITY rather
    #   than rate. It deliberately removes crowding (the baseline is subtracted in every
    #   state), which makes it the complement to the two above, not a replacement.
    "z": ("z vs own pre-stimulus (per state)", 8.0),
    #
    # own_excursion -- (FR - that STATE's own baseline) / (wake peak - wake baseline).
    #   Numerator is state-specific, denominator is fixed at the wake excursion, so the
    #   colour means ONE thing -- evoked response magnitude -- and 1.0 is "a full
    #   wake-sized response". Zero is that state's own resting level, so it does NOT
    #   smuggle in crowding: a state that simply fires more or less overall sits at zero
    #   either way, and only a genuine departure from its own baseline shows.
    #   This is the quantity `_shared_builds` already reports as "RESPONSE peak retained
    #   (own-baseline removed): NREM 134%  REM 38%", so a panel on this scale and the
    #   numbers quoted in the text are finally the same measurement.
    "own_excursion": ("evoked response (own baseline), in wake-response units", 1.5),
    #
    # raw_hz -- firing rate in Hz, no normalisation, no reference state at all. The
    #   elevated REM baseline is visible as literally what it is. CMAX is taken from
    #   the data (p95) because the population spans ~0.05 to >100 Hz and a fixed
    #   ceiling would either clip most rows or black out all of them.
    #   COST, and it is severe: row brightness is dominated by each neuron's ABSOLUTE
    #   rate, so the panel mostly shows which neurons fire fast. The evoked modulation
    #   (wake 6.6 -> 11.1 Hz) is ~14% of a 0-32 Hz scale, so the latency diagonal
    #   largely disappears. Honest, but it answers "who fires fast", not "who responds".
    "raw_hz": ("firing rate (Hz)", None),
    #
    # own_peak -- (FR - own baseline) / (own peak - own baseline), PER STATE. Every row
    #   peaks at exactly 1.0 in every state, so amplitude is removed by construction and
    #   the only thing left in the picture is SHAPE: how long the response stays high.
    #   A response that is cut short reads as a narrow bright band next to wake's wide
    #   one, which amplitude-preserving scales cannot show -- there, a short strong
    #   response and a long weak one look equally bright.
    "own_peak": ("response time course (fraction of own peak, per state)", 1.0),
    #
    # diff_wake -- (state - its own baseline) MINUS (wake - wake baseline), in wake-
    #   excursion units. Zero means "same response as wake at this moment". Negative
    #   means the response is missing relative to wake AT THAT TIME, which is what an
    #   interrupted response looks like: ~0 early, then negative once the OFF period
    #   bites. Wake's own panel is identically zero, which is the reference, not a bug.
    "diff_wake": ("response minus wake response (wake-excursion units)", 1.0),
}


def _pc_matrices(norm):
    """The three state matrices on the requested scale."""
    if norm not in NORMS:
        raise KeyError(f"norm must be one of {sorted(NORMS)}, got {norm!r}")
    if norm == "wake_peak":
        return {k: v / PC["den_peak"] for k, v in PC["RAW"].items()}
    if norm == "wake_excursion":
        return {k: (v - PC["base_w"]) / PC["den_exc"] for k, v in PC["RAW"].items()}
    if norm == "raw_hz":
        return {k: v.copy() for k, v in PC["RAW"].items()}
    if norm == "own_peak":
        out = {}
        for k, v in PC["RAW"].items():
            b = np.nanmean(v[:, pre], axis=1, keepdims=True)
            pk = np.nanmax(v[:, band], axis=1, keepdims=True) - b
            out[k] = (v - b) / np.where(pk > 0, pk, np.nan)
        return out
    if norm == "diff_wake":
        W = PC["RAW"]["W"]
        wsub = W - np.nanmean(W[:, pre], axis=1, keepdims=True)
        return {k: ((v - np.nanmean(v[:, pre], axis=1, keepdims=True)) - wsub) / PC["den_exc"]
                for k, v in PC["RAW"].items()}
    if norm == "own_excursion":
        return {k: (v - np.nanmean(v[:, pre], axis=1, keepdims=True)) / PC["den_exc"]
                for k, v in PC["RAW"].items()}
    out = {}
    for k, v in PC["RAW"].items():
        mu = np.nanmean(v[:, pre], axis=1, keepdims=True)
        sd = np.nanstd(v[:, pre], axis=1, keepdims=True)
        out[k] = (v - mu) / np.where(sd > 0, sd, np.nan)
    return out


# "region" is not a scalar sort like the others -- it is a grouping, handled as a
# special case in draw_panelC. Listed here so the key validates and so the y-axis
# label and title read correctly.
ORDERS = {
    "region":   (None, None, "neurons (n={n:,}), grouped by region",
                 "C \u00b7 wake responders, grouped by region"),
    # key: (sort array name, ascending?, y-axis label, panel title)
    "latency":  ("lat_ms", True,  "neurons (n={n:,}), fastest wake response at top",
                 "C · wake responders, ranked by wake response latency"),
    "crowding": ("crowd",  False, "neurons (n={n:,}), most crowded in REM at top",
                 "C · wake responders, ranked by REM crowding"),
}


# ═══════════════════════════════════════════════════════════════════════════════
# HERO FIGURE — the three phenotypes as one composite
# ═══════════════════════════════════════════════════════════════════════════════
# Structure is deliberate and conventional: A shows the data at scale, B reduces it
# to population traces with an honest error bar, C states the mechanism as two
# numbers per state. Increasing abstraction, decreasing n, each panel answerable
# from the one above it.
#
# UNITS ARE Hz THROUGHOUT, which matters. `_shared_builds` reports "RESPONSE peak
# retained: NREM 134%" -- a mean of per-neuron RATIOS, which is dominated by neurons
# with a small wake excursion sitting in the denominator. In Hz the population means
# are wake +4.55, NREM +4.02, REM +1.64, i.e. NREM is 88% of wake, not 134%. The two
# disagree because one averages ratios and the other averages rates; the Hz version
# is the one a reader can check against the axis, so it is what the figure shows.
#
# ERROR BARS ARE ACROSS ANIMALS, not neurons. Neurons within an animal are not
# independent samples of "what REM does to cortex", and an SEM over 5,551 neurons
# would be invisible and meaningless.

_HERO_SC   = {"W": "#3A3A3A", "N": "#3B6EA5", "R": "#C7382D"}
_HERO_NAME = {"W": "Wake", "N": "NREM", "R": "REM"}
_HERO_MK   = {"cortex": "o", "thalamus": "s", "brainstem": "^"}


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 5 PANEL A — heatmap by tier + ridgeline summary beneath
# ═══════════════════════════════════════════════════════════════════════════════
# Built to drop into another figure's gridspec: pass `fig` and `subplot_spec` and it
# renders in place, exactly as figS19a/b do for the S18 composite. Called with
# neither, it makes its own figure so it can be judged on its own first.
#
# ROW ORDER IS RANDOM WITHIN REGION, not by latency. Latency ordering produces the
# diagonal, which is handsome but reads as the figure's subject -- and the subject
# here is what the STATES do, not when each neuron fired in wake. Regions are
# shuffled within tier and neurons shuffled within region, so nothing in the picture
# is a consequence of the sort.
#
# The ridgeline is the row-mean of the block directly above it, in the same units on
# the same x axis -- an abstraction of the image, not a separate computation that
# happens to sit nearby.

# ═══════════════════════════════════════════════════════════════════════════════
# RIDGES IN THE fig5_summary.py IDIOM
# ═══════════════════════════════════════════════════════════════════════════════
# Matching code/figures/fig5_summary.py rather than approximating it:
#   * ridge y   = population mean, min-max normalised per state x tier, then scaled
#                 by h = n_responders / n_max. So ridge HEIGHT encodes how many
#                 neurons respond, not how hard they respond -- which is why REM's
#                 ridges are short there and should be short here.
#   * fill      = gouraud pcolormesh of the PEAK-LATENCY density along time,
#                 white -> mid -> dark, clipped to the ridge polygon. The ridge is
#                 shaded where peak latencies cluster.
#   * wake      = drawn first on EVERY panel in grey as the reference, with the
#                 state's own ridge overlaid at higher zorder so it occludes.
#
# DIFFERENCE FROM THAT FILE, stated because it changes what the heights mean:
# fig5_summary takes its latencies from df_responders' `exc_peak_s`, which carries a
# proper per-state responder test. PC has no per-state responder flag, so a neuron
# counts as responding here if its own-baseline-subtracted peak in 0-250 ms exceeds
# 2 SD of its own pre-stimulus. That is a reasonable stand-in, not the same test.

_RIDGE_SCHEME = {
    "W": dict(line="#1a1a1a", fill_mid="#bdbdbd", fill_dark="#2b2b2b"),
    "N": dict(line="#3B6EA5", fill_mid="#a8c8e6", fill_dark="#1b3f66"),
    "R": dict(line="#C7382D", fill_mid="#f0aba3", fill_dark="#7d1b14"),
}



def _span_bracket(fig, x_spine, x_serif, y0, y1, lw=1.0, color="#555"):
    """Plain square bracket spanning y0..y1: a spine with two short serifs.

    A curly brace reads as decorative; the square bracket is what journals use for
    "this label covers all of these". Figure coordinates, so one bracket spans
    several axes.
    """
    for xs, ys in (([x_spine, x_spine], [y0, y1]),      # spine
                   ([x_spine, x_serif], [y1, y1]),      # top serif
                   ([x_spine, x_serif], [y0, y0])):     # bottom serif
        fig.add_artist(plt.Line2D(xs, ys, color=color, lw=lw,
                                  transform=fig.transFigure, clip_on=False,
                                  solid_capstyle="butt"))


def _ridge_data(tiers, lat_hi=0.25, z_thr=2.0, ref="wake"):
    """Per state x tier: normalised mean trace, SEM (across animals), peak latencies.

    ref="own"  -- fig5_summary.py's convention: subtract each state's OWN baseline and
                  min-max rescale per state, then scale height by responder count.
                  Amplitude is discarded on purpose; height means "how many responded".
    ref="wake" -- reference every state to the WAKE baseline and scale all three by
                  WAKE's amplitude for that tier. Nothing is subtracted per state and
                  nothing is rescaled per state, so REM's ridge STARTS HIGH (its raised
                  baseline) and MOVES LITTLE (its lost response). Under "own" both of
                  those facts are normalised away: the baseline by the subtraction, the
                  small modulation by the per-state rescale, which inflates a wiggle to
                  the same height as wake's real response.
                  Height is not scaled by responder count here, because that would also
                  scale the baseline offset, which is a level and not an amplitude.
    """
    probe = PC["RN"]["W"].index.get_level_values("probe").to_numpy()
    animal = np.array([str(p).split("_")[0] for p in probe])
    latwin = (times >= 0) & (times < lat_hi)
    out, n_max = {}, 1
    _refbase = PC["base_w"] if ref == "wake" else None
    for k, v in PC["RAW"].items():
        b = np.nanmean(v[:, pre], axis=1, keepdims=True)
        sd = np.nanstd(v[:, pre], axis=1, keepdims=True)
        # responder detection always uses the state's OWN baseline -- that is what
        # "did this neuron respond in this state" means, regardless of how the ridge
        # is later referenced for display.
        det = uniform_filter1d(v - b, 5, axis=1, mode="nearest")
        sub = det if ref == "own" else uniform_filter1d(v - _refbase, 5, axis=1,
                                                        mode="nearest")
        pkv = np.nanmax(det[:, latwin], axis=1)
        pki = np.nanargmax(np.where(np.isfinite(det[:, latwin]), det[:, latwin], -np.inf),
                           axis=1)
        resp = pkv > (z_thr * sd.ravel())
        out[k] = {}
        for t in tiers:
            m = (PC["tier"] == t)
            lats = times[latwin][pki[m & resp]] * 1000
            # mean +/- SEM across ANIMALS, as in the hero figure
            A_ = [np.nanmean(sub[m & (animal == a)], axis=0)
                  for a in np.unique(animal) if (m & (animal == a)).sum() >= 20]
            M = np.vstack(A_) if A_ else np.zeros((1, sub.shape[1]))
            mu = np.nanmean(M, axis=0)
            se = (np.nanstd(M, axis=0, ddof=1) / np.sqrt(len(M))) if len(M) > 1 else mu * 0
            out[k][t] = dict(raw_mu=mu, raw_se=se, lats=lats, n=int(resp[m].sum()))
            n_max = max(n_max, out[k][t]["n"])

    for t in tiers:
        if ref == "wake":
            # ONE scale per tier, taken from wake, applied to all three states
            w = out["W"][t]["raw_mu"]
            lo, amp = np.nanmin(w), max(np.nanmax(w) - np.nanmin(w), 1e-9)
            for k in out:
                d = out[k][t]
                d["mu"] = (d["raw_mu"] - lo) / amp
                d["se"] = d["raw_se"] / amp
                d["h"] = 1.0
        else:
            for k in out:
                d = out[k][t]
                lo = np.nanmin(d["raw_mu"])
                amp = max(np.nanmax(d["raw_mu"]) - lo, 1e-9)
                d["mu"] = (d["raw_mu"] - lo) / amp
                d["se"] = d["raw_se"] / amp
                d["h"] = max(d["n"] / n_max, 0.05)
    return out


def _draw_ridge(ax, d, offset, scheme, vscale, xlim, zbase=1, n_fine=320, kde_sigma=6.0):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Polygon as _Poly
    from scipy.ndimage import gaussian_filter1d
    t_ms = times * 1000
    msk = (t_ms >= xlim[0]) & (t_ms <= xlim[1])
    y = d["mu"][msk] * d["h"] * vscale + offset
    se = d["se"][msk] * d["h"] * vscale
    tp = t_ms[msk]
    lats = d["lats"][(d["lats"] >= xlim[0]) & (d["lats"] <= xlim[1])]

    if len(lats) > 5 and y.max() > offset + 1e-3:
        cnt, _ = np.histogram(lats, bins=n_fine, range=xlim)
        dens = gaussian_filter1d(cnt.astype(float), sigma=kde_sigma)
        dens = dens / max(dens.max(), 1e-9)
        cmap = LinearSegmentedColormap.from_list(
            "rg", ["#ffffff", scheme["fill_mid"], scheme["fill_dark"]], N=256)
        tv = np.linspace(xlim[0], xlim[1], n_fine)
        T = np.vstack([tv, tv])
        Y = np.vstack([np.full(n_fine, offset), np.full(n_fine, y.max())])
        Z = np.vstack([dens, dens])
        mesh = ax.pcolormesh(T, Y, Z, cmap=cmap, vmin=0, vmax=1, shading="gouraud",
                             zorder=zbase, rasterized=True)
        yf = np.interp(tv, tp, y)
        poly = _Poly(list(zip(tv, np.full(n_fine, offset))) + list(zip(tv[::-1], yf[::-1])),
                     closed=True, transform=ax.transData)
        ax.add_patch(poly); poly.set_visible(False); mesh.set_clip_path(poly)
    else:
        ax.fill_between(tp, offset, y, color=scheme["fill_mid"], alpha=.30, lw=0, zorder=zbase)
    ax.fill_between(tp, y - se, y + se, color=scheme["line"], alpha=.12, lw=0, zorder=zbase+3)
    ax.plot(tp, y, lw=2.0, color=scheme["line"], solid_capstyle="round", zorder=zbase+4)
    return y.max() - offset


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLICATION RENDERER — panel A at journal size, with journal craft
# ═══════════════════════════════════════════════════════════════════════════════
# Separate from fig5_panelA on purpose: that one is the exploration surface and
# should stay flexible. This one makes the decisions.
#
# WHAT MAKES IT "SCIENCE STYLE", concretely:
#   size      figure is specified in MILLIMETRES at the column width it will print
#             at, so point sizes mean what they say. A 11-inch figure shrunk to
#             180 mm in the typesetter turns 9 pt type into 5 pt.
#   type      one family, four sizes, no bold except the panel letter and state
#             names. Journals read as calm because nothing competes.
#   ink       no frames, no gridlines, ticks outward and short, only the ticks a
#             reader needs (-200 / 0 / 200). Every line that is not data is noise.
#   labels    tier names OUTSIDE the data, in the margin, with their n beneath --
#             white text on the image is for slides, not for print.
#   colourbar horizontal, short, three ticks, sitting in the white space above the
#             panels instead of occupying a full column. Clipping is disclosed by
#             the top tick reading "≥".
#   stimulus  a filled triangle on the time axis rather than a line across the data.
#   scale     the ridges get a scale bar, not an axis.
#   vector    heatmaps rasterised at 600 dpi, everything else vector, so the PDF is
#             small and the text stays selectable and crisp.
#
# Deliberately NOT included: arrows or callouts naming the result. A figure states
# what is shown; the finding belongs in the caption and the text.

def fig5_panelA_pub(fig=None, subplot_spec=None, tiers=("cortex", "thalamus", "brainstem"),
                    order="crowding_hz", norm="wake_peak", CMAX=1.15, xmax_ms=260,
                    stimulus=None,
                    seed=0, width_mm=240, height_mm=178, letter="A",
                    annotate_medians=True, ridge_ref="fig5", tier_counts=True,
                    heat_xlabels=True, dpi=450):
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    import matplotlib as _mpl
    # HARVEST FIX. This was `ensure_panelC()`, which rebuilds PC with stimulus=None
    # and so silently reverts panel A to the pooled population whatever the caller
    # had selected. PC is cached per stimulus, so passing it through is free.
    ensure_panelC(stimulus=stimulus)
    tiers = list(tiers)
    A = _pc_matrices(norm)
    MM = 1 / 25.4
    TRI_ = chr(0x25b2)
    FS = dict(letter=13.0, state=11.5, tick=9.5, label=10.5, tier=10.0, small=9.0)

    # ── row order ───────────────────────────────────────────────────────────
    rng = np.random.default_rng(seed)
    o, bounds, sizes = [], [], []
    for t in tiers:
        w = np.flatnonzero(PC["tier"] == t)
        if order == "crowding_hz":
            c = np.nanmean(PC["RAW"]["R"][:, pre], axis=1)[w]
            k_ = -np.where(np.isnan(c), -np.inf, c)
        elif order == "crowding":
            c = np.asarray(PC["crowd"], float)[w]
            k_ = -np.where(np.isnan(c), -np.inf, c)
        else:
            reg = PC["region"][w]
            rank = {r: i for i, r in enumerate(rng.permutation(pd.unique(pd.Series(reg).dropna())))}
            k_ = np.array([rank.get(r, len(rank)) for r in reg], float)
            k_ = k_ * (len(k_) + 1.0) + rng.permutation(len(k_))
        o.append(w[np.argsort(k_, kind="stable")]); sizes.append(len(w))
        bounds.append(int(np.sum(sizes)))
    o = np.concatenate(o); NN = len(o); bnd = bounds[:-1]
    RD = (_ridge_data_fig5(tiers) if ridge_ref == "fig5"
          else _ridge_data(tiers, ref=ridge_ref))

    rc = {"font.family": "sans-serif",
          "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
          "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
          "xtick.major.size": 2.0, "ytick.major.size": 2.0,
          "xtick.direction": "out", "ytick.direction": "out",
          "pdf.fonttype": 42, "ps.fonttype": 42,
          "axes.spines.top": False, "axes.spines.right": False}
    with _mpl.rc_context(rc):
        own = fig is None
        if own:
            fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
            fig.patch.set_facecolor("white")
        gkw = dict(height_ratios=[3.3, 1.00], hspace=0.34, wspace=0.055)
        if subplot_spec is None:
            G = fig.add_gridspec(2, 3, left=.200, right=.980, top=.720, bottom=.105, **gkw)
        else:
            G = GridSpecFromSubplotSpec(2, 3, subplot_spec=subplot_spec, **gkw)

        t_ms = times * 1000
        STx = [("W", "Wake", _HERO_SC["W"]), ("N", "NREM", _HERO_SC["N"]),
               ("R", "REM", _HERO_SC["R"])]
        xt = [v for v in (-200, -100, 0, 100, 200) if v <= xmax_ms]

        # ── heatmaps ────────────────────────────────────────────────────────
        # HARVEST FIX. The label/bracket and colourbar below used fig.axes[0..2],
        # which is only this panel's three heatmaps when panel A is the FIRST thing
        # drawn on the figure. Collect them explicitly instead.
        a0, _HAX = None, []
        for j, (k, lab, col) in enumerate(STx):
            ax = fig.add_subplot(G[0, j], sharey=a0) if a0 is not None else fig.add_subplot(G[0, j])
            if a0 is None:
                a0 = ax
            _HAX.append(ax)
            im = ax.imshow(np.clip(uniform_filter1d(A[k][o], 5, axis=1, mode="nearest"),
                                   0, CMAX), aspect="auto", cmap="magma",
                           vmin=0, vmax=CMAX, interpolation="antialiased",
                           extent=[t_ms[0], t_ms[-1], NN, 0], rasterized=True)
            # NOT interpolation="nearest". At print width each panel is ~380 px tall
            # for 16,519 rows, so "nearest" SAMPLES every ~43rd row instead of
            # averaging them -- the image fills with aliasing speckle that looks like
            # data. "antialiased" resamples, which is what downsampling requires.
            im.set_zorder(0)
            ax.set_xlim(t_ms[0], xmax_ms)
            # The heatmap row keeps its own time labels: it is separated from the
            # ridge row by a wide gap, so a shared axis is not readable across it.
            ax.set_xticks(xt)
            if heat_xlabels:
                ax.tick_params(axis="x", labelsize=FS["tick"], length=2.0, pad=2.0)
                if j == 1:
                    ax.set_xlabel("time from stimulus (ms)", fontsize=FS["label"],
                                  labelpad=2.0)
            else:
                # embedded and short: one time axis for the panel, on the ridges
                ax.set_xticklabels([]); ax.tick_params(axis="x", length=1.5)
            ax.set_title(lab, fontsize=FS["state"], color=col, pad=3, fontweight="bold")
            for sp in ax.spines.values():
                sp.set_visible(False)
            for y_ in bnd:                                  # tier separators
                ax.axhline(y_, color="w", lw=0.9)
            if j == 0:
                ax.set_yticks([]); ax.set_ylabel("")
                edges = [0] + bnd + [NN]
                _AB = {"cortex": "CTX", "thalamus": "THAL", "brainstem": "BS"}
                _yt = ax.get_yaxis_transform()        # x: axes frac, y: DATA (rows)
                for t, y0, y1 in zip(tiers, edges[:-1], edges[1:]):
                    ymid = 0.5 * (y0 + y1)
                    _lab2 = _AB.get(t, t[:4].upper())
                    if tier_counts:
                        _lab2 += f"  {y1 - y0:,}"
                    ax.text(-0.022, ymid, _lab2, transform=_yt, ha="right",
                            va="center", fontsize=FS["tier"] - 1.5, color="#1a1a1a")
            else:
                ax.set_yticks([])

        # ── colourbar: horizontal, short, in the white space above ──────────
        # ── TOP STRIP, positioned RELATIVE to this panel's own axes ────────
        # Absolute figure fractions only work when the panel owns the whole figure.
        # Embedded in another figure's gridspec they land somewhere else entirely,
        # so every offset below is a fraction of the heatmap row's own height.
        _p0, _p2 = a0.get_position(), _HAX[2].get_position()
        _HR = _p0.y1 - _p0.y0                      # heatmap row height
        Y_BAR, H_BAR = _p0.y1 + 0.38 * _HR, 0.030 * _HR + 0.008
        Y_TITLE      = Y_BAR + H_BAR + 0.055 * _HR
        CB_W         = 0.42 * (_p2.x1 - _p0.x0)
        _CX          = 0.5 * (_p0.x0 + _p2.x1)     # centred on the three panels

        cax = fig.add_axes([_CX - CB_W / 2, Y_BAR, CB_W, H_BAR])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.outline.set_visible(False)
        cb.set_ticks([0, CMAX / 2, CMAX])
        cb.set_ticklabels(["0", f"{CMAX/2:.2f}".rstrip("0").rstrip("."), f"\u2265{CMAX:g}"])
        cb.ax.tick_params(labelsize=FS["small"], length=0, pad=3.0)
        fig.text(_CX, Y_TITLE, "firing rate  (fraction of each neuron's own wake peak)",
                 ha="center", va="bottom", fontsize=FS["label"], color="#333")
        # ── ridges ──────────────────────────────────────────────────────────
        gap, b0 = 1.0, None
        for j, (k, lab, col) in enumerate(STx):
            ax = fig.add_subplot(G[1, j], sharey=b0) if b0 is not None else fig.add_subplot(G[1, j])
            if b0 is None:
                b0 = ax
            for i, t in enumerate(tiers):
                y0 = (len(tiers) - 1 - i) * gap
                ax.axhline(y0, color="#dcdcdc", lw=0.4, zorder=0)
                _draw_ridge(ax, RD["W"][t], y0, _RIDGE_SCHEME["W"], gap * .80,
                            (t_ms[0], xmax_ms), zbase=1)
                if k != "W":
                    _draw_ridge(ax, RD[k][t], y0, _RIDGE_SCHEME[k], gap * .80,
                                (t_ms[0], xmax_ms), zbase=10)
            ax.set_xlim(t_ms[0], xmax_ms)
            ax.set_ylim(-gap * .30, len(tiers) * gap)
            ax.set_yticks([]); ax.set_xticks(xt)
            ax.tick_params(axis="x", labelsize=FS["tick"], length=2.0, pad=1.5)
            ax.set_xlabel("time from stimulus (ms)" if j == 1 else "",
                          fontsize=FS["label"], labelpad=1.5)
            for sp in ("left", "right", "top"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color("#666")
            # stimulus marker: a glyph on the axis, not a rule through the data
            ax.plot([0], [-gap * .30], marker="^", ms=2.6, color="#1a1a1a",
                    clip_on=False, zorder=6)
            if j == 0:
                y_lo = gap * 2.02
                ax.plot([-0.085, -0.085], [y_lo, y_lo + gap * .80],
                        transform=ax.get_yaxis_transform(), color="#1a1a1a", lw=1.4,
                        clip_on=False, solid_capstyle="butt")
                ax.text(-0.085, y_lo + gap * .92, "1" + "×",
                        transform=ax.get_yaxis_transform(),
                        fontsize=FS["small"] - 1, va="bottom", ha="center", color="#333")
                _ab = {"cortex": "ctx", "thalamus": "thal", "brainstem": "bs"}
                for i2, t2 in enumerate(tiers):
                    yy = ((len(tiers) - 1 - i2) * gap + gap * .34 + gap * .30) / (len(tiers) * gap + gap * .30)
                    ax.text(-0.025, yy, _ab.get(t2, t2[:4]), transform=ax.transAxes,
                            fontsize=FS["small"] - 1.5, ha="right", va="center",
                            color="#666")

        # ── the point a reader will otherwise miss: these are the SAME rows ──
        # Three heatmaps side by side read as three populations unless told otherwise.
        # The spanning bracket says "one set of neurons"; the arrows between panels say
        # "followed into". Both describe the DESIGN, not the result, so they belong on
        # the figure rather than only in the caption.
        pA, pB, pC = (_HAX[i].get_position() for i in (0, 1, 2))
        # Rotated, in the left margin, spanning the heatmap block it describes.
        # Horizontal at the top it had to share a line with the colour-bar title and
        # grew into it as soon as n reached five digits.
        fig.text(pA.x0 - 0.082, (pA.y0 + pA.y1) / 2,
                 f"wake responders    n = {NN:,}", rotation=90,
                 ha="center", va="center", fontsize=FS["label"], color="#333")
        # bracket spanning every tier block, so the label visibly covers all of them
        _span_bracket(fig, pA.x0 - 0.062, pA.x0 - 0.048, pA.y0, pA.y1,
                      lw=1.0, color="#555")

        # what the ridge row IS -- descriptive, so a reader never has to guess

        if letter:
            fig.text(0.010, 0.980, letter, fontsize=FS["letter"], fontweight="bold",
                     ha="left", va="top", color="#111")
        if own:
            # The figure is 180 mm wide because that is its PRINT width. The on-screen
            # preview must therefore be rendered at print resolution or it shows a
            # quarter-size image of a 16,519-row heatmap and looks broken -- which is
            # a preview artifact, not the figure. 300 dpi over 180 mm is ~2130 px.
            fig.set_dpi(dpi)
    print(f"pub panel: {NN:,} neurons | " + "  ".join(f"{t} {n:,}" for t, n in zip(tiers, sizes))
          + f" | {width_mm}×{height_mm} mm")
    return fig, dict(heat=a0, ridge=b0, cbar=cb, order=o, bounds=bnd)


def check_text_overlaps(fig, pad=1.0, verbose=True):
    """Report every pair of text artists whose rendered boxes intersect.

    Hand-placed fig.text/ax.text are invisible to matplotlib's layout engine, so
    nothing warns when two of them collide -- which is how this panel accumulated
    five overlapping labels across as many rounds of "fix the overlap". This
    measures the drawn extents instead of trusting the coordinates.
    """
    fig.canvas.draw()
    items = []
    for ax in fig.axes:
        cand = list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels())
        if ax.get_title():
            cand.append(ax.title)
        for lbl in (ax.xaxis.label, ax.yaxis.label):
            if lbl.get_text().strip():
                cand.append(lbl)
        for t in cand:
            if t.get_text().strip() and t.get_visible():
                items.append((t, f"ax:{t.get_text()[:28]!r}"))
    for t in fig.texts:
        if t.get_text().strip():
            items.append((t, f"fig:{t.get_text()[:28]!r}"))
    boxes = []
    for t, name in items:
        try:
            boxes.append((t.get_window_extent(fig.canvas.get_renderer()), name))
        except Exception:
            pass
    hits = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][0].expanded(1.0, 1.0), boxes[j][0]
            if (a.x0 - pad < b.x1 and b.x0 < a.x1 + pad
                    and a.y0 - pad < b.y1 and b.y0 < a.y1 + pad):
                hits.append((boxes[i][1], boxes[j][1]))
    if verbose:
        print(f"  overlap check: {len(boxes)} text items, {len(hits)} collisions")
        for a, b in hits:
            print(f"    COLLIDE  {a}  <->  {b}")
    return hits


def _ridge_data_fig5(tiers, lat_hi=0.30):
    """fig5_summary.py's ridge recipe, exactly.

    From code/figures/fig5_summary.py (build_traces + _draw_state_ridge):
        trace  = per-group mean, MIN-MAX normalised per state x group, then its own
                 pre-stimulus baseline subtracted
        height = h = n_responders(state, group) / n_max, so the ridge is SHORT where
                 few neurons respond. This is what makes REM small there, and it is
                 the piece I had dropped.
        fill   = KDE of exc_peak_s, the per-state responder peak latency

    Responder counts and latencies come from df_responders, the same source that file
    uses -- not from a threshold invented here. That also settles the 54% vs 19%
    discrepancy: the 2 SD stand-in counted roughly three times too many REM responders,
    so REM's ridge was roughly three times too tall.
    """
    import sys as _s
    if _PC_CFG_PATH not in _s.path:
        _s.path.insert(0, _PC_CFG_PATH)
    import config as _cfg

    rp = pd.read_parquet(Path(_cfg.PROCESSED) / "df_responders.parquet",
                         columns=["subject_expt_probe", "cluster_ids", "stimulus",
                                  "state", "is_responder", "exc_peak_s"])
    ix = PC["RN"]["W"].index.to_frame(index=False)
    ix.columns = ["subject_expt_probe", "cluster_ids", "stimulus"]
    ix["tier"] = PC["tier"]
    rp = rp.merge(ix, on=["subject_expt_probe", "cluster_ids", "stimulus"], how="inner")

    probe = PC["RN"]["W"].index.get_level_values("probe").to_numpy()
    animal = np.array([str(p).split("_")[0] for p in probe])

    out, n_max = {}, 1
    for k, v in PC["RAW"].items():
        b = np.nanmean(v[:, pre], axis=1, keepdims=True)
        sub = uniform_filter1d(v - b, 5, axis=1, mode="nearest")
        out[k] = {}
        for t in tiers:
            m = (PC["tier"] == t)
            r = rp[(rp.state == k) & (rp.tier == t) & (rp.is_responder == 1)]
            lats = r.exc_peak_s.dropna().to_numpy() * 1000
            lats = lats[(lats >= 0) & (lats <= lat_hi * 1000)]
            A_ = [np.nanmean(sub[m & (animal == a)], axis=0)
                  for a in np.unique(animal) if (m & (animal == a)).sum() >= 20]
            M = np.vstack(A_) if A_ else np.zeros((1, sub.shape[1]))
            mu = np.nanmean(M, axis=0)
            se = (np.nanstd(M, axis=0, ddof=1) / np.sqrt(len(M))) if len(M) > 1 else mu * 0
            amp = max(np.nanmax(mu) - np.nanmin(mu), 1e-9)          # per state x tier
            mu_n = (mu - np.nanmin(mu)) / amp
            mu_n = mu_n - np.nanmean(mu_n[pre])                     # own baseline
            out[k][t] = dict(mu=mu_n, se=se / amp, lats=lats, n=int(len(r)))
            n_max = max(n_max, out[k][t]["n"])
    for k in out:
        for t in out[k]:
            out[k][t]["h"] = max(out[k][t]["n"] / n_max, 0.05)      # THE height rule
    return out

# ═════════════════════════
# SECTION 3 · loaders and trajectory panels (vendored: mechanism_figure cell 1)
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
"""Loaders and panel renderers for fig 5, EXTRACTED VERBATIM from cell 1 of
notebooks/revision_reply/15_mechanism_figure/mechanism_figure.ipynb on 2026-11-03.

Exec'd into the caller's globals(), not imported: the figure assembly reads the module
level names this leaves behind (SRC, NQ, MINCELL, C_N/C_R/C_W, COSCOLS/COSTIME...) the
same way the notebook cell did. Kept verbatim so a diff against the notebook is a
one-line check rather than a review.
"""
# %% Mechanism figure — NREM by OFF timing, REM by crowding, built symmetrically.
#
# LAYOUT  (3 rows x 4 cols; col 0 is left EMPTY for the hand-drawn ensemble schematics)
#   A  wake   | legend space
#   B  NREM   | C cosine vs OFF onset   D reach vs OFF onset    E arousal vs pre-stim SWA
#   F  REM    | G cosine vs crowding    H reach vs crowding     I arousal vs crowding
#
# The two evidence rows ask the SAME two questions of a different endogenous variable:
# does the ensemble still look like itself (cosine), and how far does the response get
# (reach). Reach is baseline-subtracted in BOTH rows so they are directly comparable --
# a raw-rate rule counts ongoing firing as a response and inverts the REM result.
#
# Any panel whose source is not built yet renders EMPTY with the missing path named, so the
# figure can be assembled now and filled in as products land.
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import matplotlib as mpl, matplotlib.pyplot as plt
from scipy import stats

MAN = "/Users/szczotka@ad.wisc.edu/projects/ece2/discoflow/analysis/manuscript"
sys.path.insert(0, f"{MAN}/Disconnection/notebooks")
from nbpaths import R_STATS, PSTH_DIR, REVISION_OUT, ARTIFACT

CACHE = f"{REVISION_OUT}/rebuttal_cache"

# rebuttal_cache is MIXED: 21 products exist in the raw tree and only one
# (crowding_per_trial) has a masked build, so a flat f"{REVISION_OUT}/rebuttal_cache"
# resolves to a directory that is almost empty under DISCO_ARTIFACT=masked and every
# read fails with "missing reach_per_trial.parquet". _cache() takes the masked copy
# where one exists and falls back to raw where none does, and records which, so the
# provenance is visible rather than implied by the flag.
import os as _os_c
_CACHE_PROV = {}

def _cache(name):
    _m = f"{REVISION_OUT}/rebuttal_cache/{name}"
    _r = f"{MAN}/revision/outputs/rebuttal_cache/{name}"
    if _os_c.path.exists(_m):
        _CACHE_PROV[name] = "masked" if _m != _r else "raw"
        return _m
    _CACHE_PROV[name] = "raw (no masked build)"
    return _r

SRC = dict(
    off      = f"{R_STATS}/off_qf/off_lmm/inputs/off_truncation_aligned/per_trial.csv",
    cos_win  = f"{R_STATS}/off_lmm/inputs/cosine_hybrid_per_trial/per_trial_cosine.csv",
    cos_grid = f"{R_STATS}/off_lmm/inputs/cosine_hybrid_per_trial/time_grid.csv",
    cos_wake = f"{PSTH_DIR}/cosine_hybrid_per_trial_wtemplate/per_trial_cosine.csv",
    reach    = _cache("reach_per_trial.parquet"),
    crowd    = _cache("crowding_per_trial.parquet"),
    delta    = _cache("prestim_delta_windows.parquet"),
    remfr    = _cache("arousal_from_r_trials.parquet"),   # pre-stimulus population rate
)
USE_WAKE_TEMPLATE = True     # G: wake template if built, else fall back to within-state

def _cos_label():
    """Y label for the trajectory panels, reporting the source ACTUALLY loaded.

    load_C and load_G both fall back to within-state cosine when the wake-template
    product is missing, but the panels used to hardcode "cosine to wake template"
    either way -- so a masked run (where the template CSV had never been assembled
    from its shards) drew within-state data under a wake-template label, and the
    crowding grading looked absent. The label now follows the data.
    """
    return ("cosine to wake template" if (USE_WAKE_TEMPLATE and have("cos_wake")[0])
            else "cosine to own-state template")
NQ, MINCELL, MINAN = 5, 8, 5
# A 5-bin line needs more animals than a single point does: with 5 animals the arousal arm
# of D wandered 0.64/0.69/0.51/0.66/0.60, which is sampling noise drawn as a dose-response.
MINAN_LINE = 8
INK, GREY = "#1a1a1a", "#c9ced4"
C_N, C_R, C_W = "#3B6FA8", "#C1121F", "#6a6a6a"
C_AR = "#E67E22"      # arousal trials, same orange used in the arousal-PSTH figure

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom",
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.linewidth": .6, "figure.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False})

def have(k):
    p = SRC[k]
    return (os.path.exists(p), p)

# ── loaders: each returns (DataFrame with [subject, x, y], note) or (None, reason) ──────
COSCOLS, COSTIME = None, None
def _cos_table(which, curve=False):
    """curve=False -> scalar mean cosine 0-200 ms; curve=True -> the whole trajectory."""
    global COSCOLS, COSTIME
    ok, p = have(which)
    if not ok: return None, f"missing {os.path.basename(os.path.dirname(p))}/"
    tg = pd.read_csv(SRC["cos_grid"])
    allc = [f"cos_{i}" for i in tg.time_bin_idx]
    COSTIME = tg.time_s.values * 1e3
    COSCOLS = allc
    win = [f"cos_{i}" for i in tg[(tg.time_s >= 0) & (tg.time_s < 0.200)].time_bin_idx]
    c = pd.read_csv(p, usecols=["subject","experiment","state","stimulus","trial_time","region"] + allc)
    c["cos"] = c[win].mean(axis=1)
    agg = {cc: (cc, "mean") for cc in allc} if curve else {}
    t = (c.groupby(["subject","experiment","state","stimulus","trial_time"], observed=True)
           .agg(cos=("cos","mean"), nr=("region","nunique"), **agg).reset_index())
    t = t[t.nr >= 3]; t["sess"] = t.subject + "_" + t.experiment
    t["tt"] = t.trial_time.round(1)
    return t, None

def _off_onset(with_noff=False, states=("N",)):
    ok, p = have("off")
    if not ok: return None, "missing off_qf staging"
    o = pd.read_csv(p, usecols=["subject","experiment","stimulus","state","trial_time",
                                "has_truncating_off_5_200","first_off_onset_ms_5_200"])
    o = o[o.state.astype(str).isin(states)]
    g = (o.groupby(["subject","experiment","stimulus","state","trial_time"], observed=True)
           .agg(has=("has_truncating_off_5_200","max"),
                onset=("first_off_onset_ms_5_200","median")).reset_index())
    if not with_noff: g = g[g.has & g.onset.notna()]
    g["sess"] = g.subject + "_" + g.experiment; g["tt"] = g.trial_time.round(1)
    return g, None

OFF_BINS = [(0,50),(50,100),(100,150),(150,200),(200,400)]
def load_C():       # NREM cosine TRAJECTORY by OFF onset (+ wake and no-OFF references)
    # Same template as G, so the two evidence rows measure the SAME quantity: distance from
    # the WAKE ensemble. Scored within-state, C would ask "does NREM still look like NREM",
    # which is not the question the figure puts to REM.
    which = "cos_wake" if (USE_WAKE_TEMPLATE and have("cos_wake")[0]) else "cos_win"
    cos, e = _cos_table(which, curve=True)
    if cos is None: return None, e
    off, e2 = _off_onset(with_noff=True)
    if off is None: return None, e2
    off = off.drop(columns="state")
    n = cos[cos.state == "N"].merge(off[["sess","stimulus","tt","onset","has"]],
        on=["sess","stimulus","tt"], how="inner").drop_duplicates(["sess","stimulus","tt"])
    grp = {"wake": cos[cos.state == "W"], "no OFF": n[~n.has.astype(bool)]}
    for lo, hi in OFF_BINS:
        g = n[n.has.astype(bool) & (n.onset >= lo) & (n.onset < hi)]
        if len(g) >= 60: grp[f"OFF {lo}-{hi} ms"] = g
    return grp, ("WAKE template" if which == "cos_wake"
                 else "within-state cosine · NREM template")

def load_D():                                   # NREM reach vs OFF onset
    ok, p = have("reach")
    if not ok: return None, "missing reach_per_trial.parquet"
    r = pd.read_parquet(p)
    off, e = _off_onset()
    if off is None: return None, e
    r["state"] = r.state.astype(str)
    r = r[r.state == "N"].copy(); r["tt"] = r.trial_time.round(1)
    m = r.merge(off[["sess","state","stimulus","tt","onset"]],
                on=["sess","state","stimulus","tt"],
                how="inner").drop_duplicates(["sess","state","stimulus","tt"])
    return m.rename(columns={"onset":"x","p_bs":"y"}), f"n={len(m):,} NREM trials"

def load_E():                                   # NREM arousal vs pre-stimulus SWA
    ok, p = have("delta")
    if not ok: return None, "missing prestim_delta_windows.parquet"
    d = pd.read_parquet(p)
    if "abs_w4" not in d.columns: return None, "delta file lacks abs_w4 (4 s window)"
    return d.rename(columns={"abs_w4":"x","arousal":"y"}), f"n={len(d):,} NREM trials"

def load_G():       # REM cosine TRAJECTORY by crowding tercile (+ wake reference)
    ok, _ = have("crowd")
    if not ok: return None, "missing crowding_per_trial.parquet"
    which = "cos_wake" if (USE_WAKE_TEMPLATE and have("cos_wake")[0]) else "cos_win"
    cos, e = _cos_table(which, curve=True)
    if cos is None: return None, e + "\n(wake-template build running)"
    cr = pd.read_parquet(SRC["crowd"]); cr = cr[cr.state == "R"].copy()
    cr["tt"] = cr.trial_time.round(1)
    m = (cr.merge(cos[cos.state == "R"][["sess","stimulus","tt"] + COSCOLS],
         on=["sess","stimulus","tt"], how="inner").drop_duplicates(["sess","stimulus","tt"]))
    if len(m) < 150: return None, f"only {len(m)} REM trials joined"
    # An animal needs >=8 trials PER tercile for the bins to mean anything; animals thinner
    # than that were adding noise, not signal (they took the rank test from p=.005 to p=.049).
    m = m[m.groupby("subject").subject.transform("size") >= 3 * MINCELL]
    m["ter"] = m.groupby("subject").frac50.transform(
        lambda x: pd.qcut(x, 3, labels=["low","mid","high"], duplicates="drop"))
    grp = {"wake": cos[cos.state == "W"]}
    for t in ["low","mid","high"]:
        g = m[m.ter == t]
        # terciles are cut WITHIN animal, so name the absolute crowding each bin covers
        if len(g) >= 60: grp[f"crowding {t} ({g.frac50.mean():.2f})"] = g
    lab = "WAKE template" if which == "cos_wake" else "within-state cosine · REM template"
    return grp, lab

def load_H():                                   # REM reach vs crowding
    ok, _ = have("reach");  ok2, _ = have("crowd")
    if not (ok and ok2): return None, "missing reach/crowding per-trial parquet"
    r = pd.read_parquet(SRC["reach"]); cr = pd.read_parquet(SRC["crowd"])
    r["state"] = r.state.astype(str); cr["state"] = cr.state.astype(str)
    r = r[r.state == "R"].copy(); cr = cr[cr.state == "R"].copy()
    r["tt"] = r.trial_time.round(1); cr["tt"] = cr.trial_time.round(1)
    m = cr.merge(r[["sess","state","stimulus","tt","p_bs"]],
                 on=["sess","state","stimulus","tt"],
                 how="inner").drop_duplicates(["sess","state","stimulus","tt"])
    return m.rename(columns={"frac50":"x","p_bs":"y"}), f"n={len(m):,} REM trials"

def load_I():                                   # REM arousal vs crowding
    ok, _ = have("crowd")
    if not ok: return None, "missing crowding_per_trial.parquet"
    cr = pd.read_parquet(SRC["crowd"])
    rem = cr[cr.state.astype(str).isin(["R","Arousal from R"])].copy()
    if "Arousal from R" not in set(rem.state.astype(str)):
        return None, ("crowding cache holds no 'Arousal from R' trials —\n"
                      "rebuild build_crowding_per_trial.py with the arousal states included")
    rem["y"] = (rem.state.astype(str) == "Arousal from R").astype(int)
    return rem.rename(columns={"frac50":"x"}), f"n={len(rem):,} REM trials"


def traj_panel(ax, grp, note, colour, title_tmpl):
    """Cosine trajectories. grp = {label: DataFrame with COSCOLS}. Mean +/- SEM ACROSS
    ANIMALS, so one animal with many trials cannot carry a line."""
    if grp is None:
        ax.text(.5, .5, "awaiting\n" + note, transform=ax.transAxes, ha="center", va="center",
                fontsize=7, color="#9aa1a8", linespacing=1.5)
        for sp in ax.spines.values(): sp.set_linestyle((0, (3, 3))); sp.set_color("#c9ced4")
        ax.set_xticks([]); ax.set_yticks([]); return None
    keys = [k for k in grp if k not in ("wake",)]
    shades = plt.cm.YlOrRd(np.linspace(.45, .88, max(1, len(keys)))) if colour == C_R \
             else plt.cm.Blues(np.linspace(.45, .92, max(1, len(keys))))
    out = {}
    for lab, col in [("wake", "#1a1a1a")] + list(zip(keys, shades)):
        d = grp.get(lab)
        if d is None or not len(d): continue
        per = d.groupby("subject")[COSCOLS].mean()      # animal first
        if len(per) < 3: continue
        mu, se = per.mean(0).values, per.sem(0).values
        ax.fill_between(COSTIME, mu - se, mu + se, color=col, alpha=.18, lw=0, zorder=2)
        ax.plot(COSTIME, mu, color=col, lw=1.6 if lab == "wake" else 1.3,
                ls="-" if lab != "wake" else (0, (4, 2)), zorder=4,
                label=f"{lab} ({len(d):,})")
        out[lab] = float(np.nanmean(mu[(COSTIME >= 0) & (COSTIME < 200)]))
    ax.axhline(0, color="#d8dce0", lw=.6, zorder=1)
    ax.axvline(0, color="#d8dce0", lw=.6, ls=(0, (2, 2)), zorder=1)
    ax.set_xlabel("time from template peak (ms)", fontsize=7)
    ax.set_ylabel("cosine similarity", fontsize=7)
    ax.tick_params(labelsize=6.8)
    ax.legend(fontsize=5.4, frameon=False, loc="upper right", handlelength=1.1,
              labelspacing=.25, borderpad=.1)
    ax.text(.02, .035, title_tmpl, transform=ax.transAxes, fontsize=5.8,
            color="#8c949c", va="bottom")
    return dict(n_an=len(per), band_means=out, note=note)

# Binary outcomes with few positives (REM: 100 arousals over 29 animals) leave most
# within-animal quintile cells at exactly zero, so a median across animals sits on 0 and the
# Q5-Q1 Wilcoxon reports the zero inflation rather than a null. The claim these panels make --
# the endogenous variable is LOWER on trials that aroused -- is therefore also tested directly
# and without binning, by comparing x between aroused and non-aroused trials within animal.
def _paired_x(d, minpos=3):
    rows = []
    for _, g in d.groupby("subject", observed=True):
        pos, neg = g.loc[g.y == 1, "x"], g.loc[g.y == 0, "x"]
        if len(pos) >= minpos and len(neg) >= minpos:
            rows.append((pos.median(), neg.median()))
    if len(rows) < MINAN: return None
    dif = np.array([a - b for a, b in rows])
    return dict(n_an=len(rows), dif=float(np.median(dif)), n_lower=int((dif < 0).sum()),
                p=float(stats.wilcoxon(dif).pvalue))

# ── one generic dose-response panel: per-animal lines + centre, within-animal quintiles ─
def dose_panel(ax, df, note, xlab, ylab, colour, binlabels=None, ylim=None,
               central="median", paired_x=False, xfmt=None, xround=None):
    if df is None:
        ax.text(.5, .5, "awaiting\n" + note, transform=ax.transAxes, ha="center", va="center",
                fontsize=7, color="#9aa1a8", linespacing=1.5)
        for s in ax.spines.values(): s.set_linestyle((0, (3, 3))); s.set_color("#c9ced4")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(xlab); ax.set_ylabel(ylab)
        return None
    d = df.dropna(subset=["x","y"]).copy()
    d["q"] = d.groupby("subject").x.transform(
        lambda s: pd.qcut(s, NQ, labels=range(1, NQ+1), duplicates="drop"))
    t = (d.groupby(["subject","q"], observed=True)
           .agg(mean=("y","mean"), size=("y","size"), xm=("x","mean")).reset_index())
    t = t[t["size"] >= MINCELL]
    piv = t.pivot(index="subject", columns="q", values="mean").dropna()
    pivx = t.pivot(index="subject", columns="q", values="xm").reindex(piv.index)
    if len(piv) < MINAN:
        return dose_panel(ax, None, f"only {len(piv)} animals\nwith complete bins",
                          xlab, ylab, colour)
    # One VERY FAINT line per animal: joining each animal's bins keeps the within-animal
    # trajectory legible (which is what the paired test measures) without the dot cloud
    # reading as clutter. Kept deliberately low-contrast so the mean stays the figure.
    x = np.arange(piv.shape[1])
    for _, r in piv.iterrows():
        ax.plot(x, r.values, color="#9aa1a8", lw=.45, alpha=.30,
                solid_capstyle="round", zorder=1)
    ctr = piv.mean() if central == "mean" else piv.median()
    sem = piv.std(ddof=1) / np.sqrt(len(piv))
    ax.fill_between(x, (ctr - sem).values, (ctr + sem).values,
                    color=colour, alpha=.22, lw=0, zorder=2)
    ax.plot(x, ctr.values, color=colour, lw=2.0, zorder=3, solid_capstyle="round")
    ax.scatter(x, ctr.values, s=26, color=colour, ec="white", lw=1.0, zorder=4)
    ax.set_xticks(x)
    if binlabels:                      lbl = binlabels
    elif xfmt:                         # bins are within-animal quantiles, so the ordinal 1-5
        _v = pivx.mean().values         # means nothing on its own -- label each tick with the
        if xround:                      # value it covers, rounded for display only
            _v = np.round(_v / xround) * xround
        lbl = [xfmt.format(v) for v in _v]
    else:
        lbl = [str(i) for i in range(1, NQ+1)]
    ax.set_xticklabels(lbl, fontsize=6.5)
    ax.set_xlim(-.4, len(x) - .6); ax.set_xlabel(xlab); ax.set_ylabel(ylab)
    if ylim: ax.set_ylim(*ylim)
    ax.tick_params(labelsize=6.8)
    dif = (piv[piv.columns[-1]] - piv[piv.columns[0]]).dropna()
    p = stats.wilcoxon(dif).pvalue if len(dif) >= MINAN else np.nan
    out = dict(n_an=len(piv), med=ctr.values, p=float(p), note=note,
               dif=float(dif.mean() if central == "mean" else dif.median()))
    if paired_x: out["paired"] = _paired_x(d)
    return out

# ── outcome-first panels: group trials by WHAT HAPPENED, show the predictor's distribution ─
# The quintile panels ask "at this dose, how often did the animal wake?". These ask it
# backwards -- "on the trials that woke it, what was the state?" -- which is the comparison the
# paired statistic actually tests, and shows distributions rather than five summary points.
# Absolute delta is centred WITHIN animal (per-animal medians span 3,110-85,288, a 27x range,
# so pooling raw power would display between-animal spread, not the effect). NOTE: absolute and
# RELATIVE delta disagree about arousal (abs lower when aroused p=.011; rel higher p=.008) --
# abs_w4 is kept because that is what this panel has always reported, but the choice is a real
# one and belongs in Methods. Crowding is a fraction and needs no centring.
def load_F_violin():
    ok, p = have("delta")
    if not ok: return None, "missing prestim_delta_windows.parquet"
    d = pd.read_parquet(p)
    # ratio to the animal's OWN median (log10), not a within-animal centring of both arms:
    # centring each arm separately pinned both violins to zero and made a real -14% shift
    # look like no difference at all.
    d["v"] = np.log10(d.abs_w4) - np.log10(d.groupby("subject").abs_w4.transform("median"))
    return (d.rename(columns={"arousal": "aroused"})[["subject","v","aroused"]],
            f"n={len(d):,} NREM trials")

CTX_AREAS = ["VISp","VISl","VISam","VISa","VISpm","SSp","MOp","MOs","ACA","RSP"]

def load_I_violin():
    """Pre-stimulus cortical population rate, exactly as 03_arousal/
    rem_occlusion_arousal_from_r.ipynb reports it: ONE value per unique stimulus
    (animal x trial_time), averaged over cortical areas and probes. Collapsing matters --
    the raw table holds a row per region per probe, which would count 75 arousals as 352."""
    ok, p = have("remfr")
    if not ok: return None, "missing arousal_from_r_trials.parquet"
    pop = pd.read_parquet(p)
    for c in ("sep","region","state"): pop[c] = pop[c].astype(str)
    pop["subject"] = pop.sep.str.split("_discoflow").str[0]
    ctx = pop[pop.region.isin(CTX_AREAS) & pop.state.isin(["R","Arousal from R"])]
    evt = (ctx.groupby(["subject","trial_time","state"], observed=True)
              .pre_pop.mean().reset_index())
    evt["aroused"] = (evt.state == "Arousal from R").astype(int)
    # RAW Hz, not z: a paired plot already removes the between-animal spread (1.7-9.0 Hz) by
    # pairing, and z against the stayed mean would pin every "stayed" point to exactly 0,
    # making that column carry no information at all.
    return (evt.rename(columns={"pre_pop": "v"})[["subject","v","aroused"]],
            f"n={int((evt.aroused==0).sum()):,} / {int(evt.aroused.sum())} stimuli")

def violin_panel(ax, df, note, ylab, colour, labels=("stayed asleep","aroused"), minpos=3,
                 ylim=None, agg="median"):
    if df is None:
        ax.text(.5, .5, "awaiting\n" + note, transform=ax.transAxes, ha="center",
                va="center", fontsize=7, color="#9aa1a8")
        for sp in ax.spines.values(): sp.set_linestyle((0,(3,3))); sp.set_color("#c9ced4")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_ylabel(ylab); return None
    d = df.dropna(subset=["v"])
    grp = [d.loc[d.aroused == k, "v"].values for k in (0, 1)]
    vp = ax.violinplot(grp, positions=[0, 1], widths=.78, showextrema=False)
    for body, cc in zip(vp["bodies"], [colour, C_AR]):
        body.set_facecolor(cc); body.set_alpha(.26); body.set_edgecolor(cc); body.set_lw(.8)
    for k, cc in zip((0, 1), [colour, C_AR]):
        v = grp[k]; q1, md, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([k, k], [q1, q3], color=cc, lw=1.6, solid_capstyle="round", zorder=4)
        ax.scatter([k], [md], s=26, color=cc, ec="white", lw=1.0, zorder=5)
    # how each animal is summarised BEFORE pairing -- mean reproduces the published
    # rem_occlusion test (10/15, p=.022); median gives 9/15, p=.064 on the same data.
    _a = (lambda v: v.mean()) if agg == "mean" else (lambda v: v.median())
    rows = [(_a(g.loc[g.aroused == 0, "v"]), _a(g.loc[g.aroused == 1, "v"]))
            for _, g in d.groupby("subject", observed=True)
            if (g.aroused == 1).sum() >= minpos and (g.aroused == 0).sum() >= minpos]
    out = dict(note=note, n_trials=len(d))
    if rows:
        A = np.array(rows)
        for a, b in A:
            ax.plot([0, 1], [a, b], color="#9aa1a8", lw=.5, alpha=.45, zorder=2)
        ax.scatter(np.zeros(len(A)), A[:, 0], s=7, color="#6a6a6a", alpha=.75, lw=0, zorder=3)
        ax.scatter(np.ones(len(A)),  A[:, 1], s=7, color="#6a6a6a", alpha=.75, lw=0, zorder=3)
        dif = A[:, 1] - A[:, 0]
        p = stats.wilcoxon(dif).pvalue if len(dif) >= MINAN else float("nan")
        out.update(n_an=len(A), dif=float(np.median(dif)),
                   n_lower=int((dif < 0).sum()), p=float(p))
        ax.text(.5, .98, f"{out['n_lower']}/{len(A)} animals, p={p:.3g}",
                transform=ax.transAxes, ha="center", va="top", fontsize=6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_xlim(-.6, 1.6); ax.set_ylabel(ylab, fontsize=7); ax.tick_params(labelsize=6.5)
    if ylim: ax.set_ylim(*ylim)
    return out


# ── paired estimation plot (Gardner-Altman): what the test actually tests ────────────────
# A violin of pooled trials hides these effects, because the effect is not a split between two
# distributions -- it is a small, CONSISTENT per-animal shift. Trial-level overlap is near
# total (pre-stim delta: AUROC .45, d=-.18), yet 15/21 animals move the same way. So plot the
# animals: one line per animal from its own "stayed" to its own "aroused" value, with the
# bootstrapped paired difference and its 95% CI on a floating axis beside it.
def paired_panel(ax, df, note, ylab, colour, labels=("stayed","aroused"), minpos=3,
                 agg="median", nboot=5000, seed=0, show_delta=False):
    if df is None:
        ax.text(.5, .5, "awaiting\n" + note, transform=ax.transAxes, ha="center",
                va="center", fontsize=7, color="#9aa1a8")
        for sp in ax.spines.values(): sp.set_linestyle((0,(3,3))); sp.set_color("#c9ced4")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_ylabel(ylab); return None
    d = df.dropna(subset=["v"])
    _a = (lambda v: v.mean()) if agg == "mean" else (lambda v: v.median())
    rows = [(_a(g.loc[g.aroused == 0, "v"]), _a(g.loc[g.aroused == 1, "v"]))
            for _, g in d.groupby("subject", observed=True)
            if (g.aroused == 1).sum() >= minpos and (g.aroused == 0).sum() >= minpos]
    if len(rows) < MINAN:
        return paired_panel(ax, None, f"only {len(rows)} paired animals", ylab, colour)
    A = np.array(rows); dif = A[:, 1] - A[:, 0]
    for (a, b), dn in zip(A, dif < 0):                      # colour each animal by direction
        ax.plot([0, 1], [a, b], color=(colour if dn else "#b9bec4"), lw=.8,
                alpha=(.75 if dn else .55), zorder=2, solid_capstyle="round")
    ax.scatter(np.zeros(len(A)), A[:, 0], s=13, color="#6a6a6a", ec="white", lw=.4, zorder=3)
    ax.scatter(np.ones(len(A)),  A[:, 1], s=13, color=C_AR,     ec="white", lw=.4, zorder=3)
    for k, v in ((0, A[:, 0]), (1, A[:, 1])):               # group mean as a short bar
        ax.plot([k - .17, k + .17], [v.mean()] * 2, color="#1a1a1a", lw=1.6, zorder=4)
    p = stats.wilcoxon(dif).pvalue
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_xlim(-.5, 1.5); ax.set_ylabel(ylab, fontsize=7); ax.tick_params(labelsize=6.5)
    ax.text(.5, 1.0, f"{int((dif<0).sum())}/{len(A)} animals, p={p:.3g}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=6.2)
    # CI is still computed (it belongs in the legend) but not drawn -- the paired lines are
    # the panel; a bootstrap violin beside them was extra furniture, not extra information.
    rng = np.random.default_rng(seed)
    bs = dif[rng.integers(0, len(dif), (nboot, len(dif)))].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    if show_delta:
        ins = ax.inset_axes([.80, 0, .20, 1], transform=ax.transAxes)
        ins.axhline(0, color="#c9ced4", lw=.6)
        ins.plot([0, 0], [lo, hi], color="#1a1a1a", lw=1.4, solid_capstyle="round")
        ins.scatter([0], [dif.mean()], s=16, color="#1a1a1a", zorder=5)
        ins.set_xlim(-.9, .9); ins.set_xticks([]); ins.tick_params(labelsize=5.6)
        ins.yaxis.tick_right(); ins.set_facecolor("none")
        for sp in ("top","left","bottom"): ins.spines[sp].set_visible(False)
    return dict(note=note, n_an=len(A), dif=float(dif.mean()), ci=(float(lo), float(hi)),
                n_lower=int((dif < 0).sum()), p=float(p))


# HARVEST: cell 1's own demo figure, the popclass schematics it feeds and the
# summary printout are cut here. They DREW on import, which a producer must not do,
# and the schematics were panels I/J/K, which this figure no longer has.

# ═════════════════════════════════
# SECTION 4 · dose-response helpers (vendored: mechanism_figure cell 8)
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# %% Panel D candidates — four ways to count "% of neurons active", same trials and bins ═══
# Same per-trial active rule (popclass, 1 SD above the neuron's own baseline on that trial),
# same 5,418 NREM trials, same fixed OFF-onset bins, within-animal centring and wake line
# as panel D. Only the per-trial number changes:
#   1  cumulative, raw              % of units that crossed at any point 0-190 ms (= panel D)
#   2  cumulative - own chance      minus the same count over the 190 ms ending 10 ms before
#                                   the stimulus (pcum: counted from -200 ms), per trial
#   3  snapshot, mean 0-190 ms      % of units above threshold at an average moment
#   4  snapshot - own pre           minus that trial's own -200..0 ms level
# 2 and 4 subtract per trial, as reach (panel C) does. Panel D's trials all have OFFs that
# start at >= 50 ms, so the pre-stimulus window is ordinary NREM -- unlike the OFF-at-onset
# film row, where it held the OFF itself and the subtraction cancelled a real response.
# The wake line of each panel is computed with that panel's own measure.
import matplotlib.pyplot as plt, numpy as np, pandas as pd, sys as _syv

# WAS a runtime read of the gitignored mechanism_figure.ipynb, the same block that
# fig5_mechanism.py replaced on 2026-11-12; this sibling was missed. It exec'd the
# notebook cell containing `def dose_active` purely to pick up the three constants below
# as a side effect. `dose_active` is never called here (its only two mentions were the
# guard and the cell-matching string), and `load_D_active`, `_wake_active`,
# `_active_per_trial` and `_ensure_fig5v2` appear nowhere in this file. Only ACT_DIR,
# ACT_FILES and ACT_T are used, at the four lines just below. They are stated directly,
# exactly as code/preprocessing/stage_neurons_active_per_trial.py states them, and
# ACT_DIR follows DISCO_ARTIFACT through config as the notebook's own copy did.
#
# This was the last runtime notebook read in either mechanism figure: traced on
# 2026-11-20, fig5_mechanism.py opened no notebook at all and this file opened
# mechanism_figure.ipynb twice -- once here, once from the exec'd cell's own bootstrap.
_syv.path.insert(0, f"{MAN}/Disconnection/code")
import config as _cfg_act
ACT_DIR   = str(_cfg_act.REVISION_OUT)
ACT_FILES = ["active_timecourse.parquet", "active_timecourse_click-puff.parquet"]
ACT_T     = 0.1875      # centre of the last 5 ms bin before 195 ms -> "active by 190 ms"

MEASURES = [("cum",      "cumulative, raw",          "Δ neurons active (%)"),
            ("cum_ch",   "cumulative − own chance", "Δ neurons active (%)"),
            ("snap",     "snapshot, mean 0–190 ms",  "Δ neurons active (%)"),
            ("snap_pre", "snapshot − own pre",       "Δ neurons active (%)")]

def _active_measures():
    """one row per session x stimulus x state x trial, all four measures."""
    if "_ACTM" in globals(): return globals()["_ACTM"]
    _syv.path.insert(0, f"{MAN}/Disconnection/code"); import config as _c
    cols = ["probe", "stimulus", "state", "trial_time", "bin_time", "n_all", "n_above", "cum2", "pcum2"]
    A = pd.concat([pd.read_parquet(f"{ACT_DIR}/{f}", columns=cols, filters=[("bin_time", "<", 0.19)])
                   for f in ACT_FILES], ignore_index=True)
    A = _c.select_cohort(A, "probe")
    A["sess"] = A.probe.astype(str).str.rsplit("_", n=1).str[0]; A["tt"] = A.trial_time.round(1)
    A["stimulus"] = A.stimulus.astype(str); A["state"] = A.state.astype(str)
    A["bt"] = A.bin_time.astype(float).round(4)
    k = ["sess", "stimulus", "state", "tt"]
    last = A[A.bt == round(ACT_T, 4)].groupby(k)[["cum2", "n_all"]].sum()
    chan = A[A.bt == round(ACT_T - .2, 4)].groupby(k)[["pcum2", "n_all"]].sum()
    post = A[A.bt > 0].groupby(k)[["n_above", "n_all"]].sum()
    pre  = A[A.bt < 0].groupby(k)[["n_above", "n_all"]].sum()
    T = pd.DataFrame({"cum":  100*last.cum2/last.n_all,
                      "snap": 100*post.n_above/post.n_all})
    T["cum_ch"]   = T.cum  - 100*chan.pcum2/chan.n_all
    T["snap_pre"] = T.snap - 100*pre.n_above/pre.n_all
    T = T[last.n_all >= 5].reset_index()
    globals()["_ACTM"] = T
    return T

def dose_measure(ax, key, col=None):
    T = _active_measures()
    off, e = _off_onset(); assert off is not None, e
    d = (T[T.state == "N"].merge(off[["sess", "stimulus", "tt", "onset"]],
                                 on=["sess", "stimulus", "tt"], how="inner")
           .drop_duplicates(["sess", "stimulus", "tt"])
           .rename(columns={"onset": "x", key: "y"}))
    w = T[T.state == "W"]
    _saved = globals().get("_WKR")
    globals()["_WKR"] = w.groupby(w.sess.str.split("_").str[0])[key].mean()
    try:
        r = _dose_centred(ax, d, "OFF onset (ms)", dict((m[0], m[2]) for m in MEASURES)[key],
                          col or NRC, edges=[50, 80, 110, 140, 170, 200], rnd=10, fmt="{:.0f}")
    finally:
        if _saved is None: globals().pop("_WKR", None)
        else: globals()["_WKR"] = _saved
    if r.get("wake"):     # keep the wake line inside the panel
        lo, hi = ax.get_ylim(); top = r["wake"]["mean"] + r["wake"]["sem"]
        if top > hi: ax.set_ylim(lo, top + .10*(top - lo))
    r["n"] = len(d)
    return r

# ════════════════════════════════════════════
# SECTION 5 · brainstem cosine swap (vendored: COMPOSITE v2)
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
KEY = "cum_ch"


def _load_C_tier(path):
    """load_C, scored on a different cosine product. Mirrors _load_G_tier exactly:
    swap the source only, and restore it, because _cos_table reassigns COSCOLS/COSTIME
    on every call and leaving them pointing at the brainstem product corrupts later
    panels."""
    keep = SRC["cos_wake"]
    try:
        SRC["cos_wake"] = path
        return load_C()
    finally:
        SRC["cos_wake"] = keep

# ═══════════════════════════════════════
# SECTION 6 · Allen film data (vendored: allen_brain_percolation)
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
"""Allen dorsal-cortex film helpers for fig 5 panel B, EXTRACTED on 2026-11-03 from
notebooks/revision_reply/02_percolation_off/allen_brain_percolation.ipynb.

Four source cells, concatenated in dependency order and sliced short of the lines that
DRAW: the paths cell (OT / PER / RT / PARC), the film cell (_film_data, _film_panel),
and the two data cells (_active_now for the NREM OFF strata, _active_rem for the REM
crowding bins). The source cells end by rendering demo figures; those lines are gone.

Two edits to the originals, both noted inline where they occur:
  * the paths cell's rcParams.update is dropped -- it set font.size 9.5 and dpi 120 for
    that notebook's full-page films and would leak into anything drawn afterwards;
  * the film cell's trailing _flash_film() demo call is dropped.

Exec'd into the caller's globals(), like the other _fig5 parts.
"""
import pandas as pd, numpy as np, json, os, warnings, time; warnings.filterwarnings("ignore")
import matplotlib as mpl, matplotlib.pyplot as plt
# rcParams line dropped on extraction: it set font.size 9.5 / dpi 120 for the
# source notebook's full-page films, which would leak into this figure.
MAN="/Users/szczotka@ad.wisc.edu/projects/ece2/discoflow/analysis/manuscript"; REV=f"{MAN}/revision/outputs"
import sys as _sys; _sys.path.insert(0, f"{MAN}/Disconnection/code"); import config as _cfg
# OT was hardcoded to the RAW r_stats tree. OFF DETECTION is unwindowed, so the
# 200-220 ms artifact changes n_offs_total on 4.6% of trials and the stratum on
# ~1.2% -- the rendered timecourses are unaffected (causal half-Gaussian kernel,
# so bins before 195 ms are provably identical), but the ROW each trial lands in
# is not. Resolve through config (2026-10-28).
OT=str(_cfg.R_STATS / "off_lmm" / "inputs" / "off_truncation_aligned" / "per_trial.csv")
PER=f"{REV}/all_animals_off_periods.parquet"; RT=f"{REV}/all_animals_responder_tc.parquet"; PARC=f"{REV}/dorsal_parcellation.npz"
SC={"noOFF":"#1a1a1a","atOnset":"#7048e8","eG":"#C7382D","lG":"#E0855A"}
SL={"noOFF":"no OFF","atOnset":"global OFF at onset","eG":"early global","lG":"late global"}
MODC={"flash":"#C7382D","click":"#2E8B8B","puff":"#B8860B"}; SEED={"flash":"VISp","click":"SSp","puff":"SSp"}
SYS={"VISp":"#C7382D","VISpm":"#C7382D","VISam":"#C7382D","VISa":"#C7382D","VISl":"#C7382D","VISrl":"#C7382D","VISal":"#C7382D",
 "SSp":"#2E8B8B","SSs":"#2E8B8B","AUD":"#2E8B8B","MOp":"#B8860B","MOs":"#B8860B","ACA":"#6C5CE0","RSP":"#6C5CE0","PL":"#6C5CE0","ORB":"#8a8a8a"}
print(f"paths set | {_cfg.describe().splitlines()[0]}\n  OT={OT}")

# ===== Flash percolation film — dense time, smooth colour =====
# Same 9 areas, same staged strata and per-stratum baseline as Fig S23, flash only.
# Two display changes:
#   * TIME: a frame every 10 ms (S22 jumps 30/50/70/100/140 and skips the onset sequence)
#   * COLOUR: each area's value is spread with a Gaussian (SMOOTH_UM) by normalised
#     convolution over the RECORDED areas only, so neighbouring recorded areas blend into
#     each other instead of meeting at a hard edge. Unrecorded cortex stays grey and gets
#     nothing. The data are still one value per area: the gradient is a display choice,
#     set SMOOTH_UM = 0 for the flat fills.
import json as _jf, sys as _sf
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap as _LSC
for _n, _c in {"ember":   ["#0d0202", "#4a0a0c", "#9e1a1a", "#e0402a", "#ff8c66", "#ffe1d1"],
               "glacier": ["#03071a", "#0b2a5c", "#1d5fae", "#4b9be0", "#a9d4ff", "#eef7ff"]}.items():
    if _n not in mpl.colormaps: mpl.colormaps.register(_LSC.from_list(_n, _c, N=256))

if "RT" not in globals():   # cold kernel: run the path/config cell from disk
    _nbf = _jf.load(open("/Users/szczotka@ad.wisc.edu/projects/ece2/discoflow/analysis/manuscript/"
                         "Disconnection/notebooks/revision_reply/02_percolation_off/allen_brain_percolation.ipynb"))
    exec("".join(_nbf["cells"][1]["source"]), globals())

STIM_F    = "flash"
TS_F      = list(range(40, 161, 10))   # ms
SMOOTH_UM = 300                        # display blur between recorded areas; 0 = flat fills
BRAIN_WF  = 0.78                       # inches per brain
CMAP_F    = "magma"                    # also: ember, glacier, Reds, Purples (compared below)
ROWS_F    = [("atOnset", "OFF at onset"), ("w50_130", "early OFF"),
             ("w130_200", "late OFF"), ("noOFF", "no OFF"), ("wake", "wake")]

def _film_data(metric="hz"):
    """Strata + per-area timecourses for STIM_F; cached so re-rendering is instant.
    metric "hz": responders' mean evoked rate (s/n).  metric "active": % of responders
    active in the bin (nact/n), minus its own pre-stimulus level -> extra % recruited."""
    _key = (STIM_F, metric)
    if _key in globals().get("_FILM_CACHE", {}):
        return globals()["_FILM_CACHE"][_key]
    _sf.path.insert(0, f"{MAN}/Disconnection/code"); import config as _c
    Z = np.load(PARC, allow_pickle=True)
    L = Z["labels"]; ci = {int(k): v for k, v in _jf.loads(str(Z["codes"])).items()}
    code_ = {v: k for k, v in ci.items()}; res = float(Z["res"]) if "res" in Z else 25.0
    E = np.zeros(L.shape, bool)
    E[:-1] |= L[:-1] != L[1:]; E[1:] |= L[:-1] != L[1:]
    E[:, :-1] |= L[:, :-1] != L[:, 1:]; E[:, 1:] |= L[:, :-1] != L[:, 1:]
    E &= L > 0

    # ---- staged strata (as S22), cohort-filtered ----
    OWIN = [(50, 130), (130, 200)]
    ot = _c.select_cohort_by(pd.read_csv(OT), "subject", "experiment")
    N = ot[(ot.state == "N") & (ot.stimulus == STIM_F)].copy()
    N["sess"] = N.subject_expt_probe.str.rsplit("_", n=1).str[0]
    g = (N.groupby(["sess", "stimulus", "trial_time"])
           .agg(ns=("region", "nunique"), koff=("has_truncating_off", "sum"),
                onmed=("first_off_onset_ms", "median")).reset_index())
    g = g[g.ns >= 3].copy(); g["cvg"] = g.koff/g.ns; g["tt"] = g.trial_time.round(2)
    P = pd.read_parquet(PER); P = P[P.stimulus == STIM_F]
    f1 = P.groupby(["sess", "stimulus", "region", "trial_time"]).onset_ms.min().reset_index()
    pre = (f1[f1.onset_ms < 50].groupby(["sess", "stimulus", "trial_time"])
             .region.nunique().rename("npre").reset_index())
    pre["tt"] = pre.trial_time.round(2)
    g = g.merge(pre[["sess", "stimulus", "tt", "npre"]], on=["sess", "stimulus", "tt"],
                how="left").fillna({"npre": 0})
    g["pre_cov"] = g.npre/g.ns
    def _s(pc, npre, cv, koff, on):
        if pc >= 0.6 and npre >= 3: return "atOnset"
        if cv == 0:                 return "noOFF"
        if cv >= 0.6 and koff >= 3:
            for a, b in OWIN:
                if a <= on < b: return f"w{a}_{b}"
        return "o"
    g["st"] = [_s(*v) for v in zip(g.pre_cov, g.npre, g.cvg, g.koff, g.onmed)]
    R = pd.read_parquet(RT); R = R[R.stimulus == STIM_F].copy()
    R["rate"] = R.s/R.n if metric == "hz" else 100*R.nact/R.n; R["tt"] = R.trial_time.round(2)
    R = R.merge(g[["sess", "stimulus", "tt", "st"]], on=["sess", "stimulus", "tt"], how="inner")
    W = pd.read_parquet(f"{REV}/all_animals_wake_resp_tc.parquet")
    W = W[W.stimulus == STIM_F].copy(); W["rate"] = W.sr/W.nr if metric == "hz" else 100*W.nactr/W.nr

    ROWS = [("wake", ""), ("noOFF", ""), ("atOnset", ""), ("w50_130", ""), ("w130_200", "")]
    tg = np.sort(R.bin_time.unique()); pb = (tg >= -0.2) & (tg < 0)
    AR = [a for a in code_ if a in R.region_base.unique()]
    def tc(a, s):
        d = W[W.region_base == a] if s == "wake" else R[(R.region_base == a) & (R.st == s)]
        if d.empty: return None
        v = d.groupby("bin_time").rate.mean().reindex(tg).values
        return v - np.nanmean(v[pb])
    TC = {(a, s): tc(a, s) for a in AR for s, _ in ROWS}
    vmax = float(np.nanpercentile([np.nanmax(TC[(a, s)]) for a in AR for s in ("wake", "noOFF")
                                   if TC[(a, s)] is not None], 85))
    D = dict(stim=STIM_F, L=L, code_=code_, res=res, E=E, g=g, tg=tg, AR=AR, TC=TC, vmax=vmax,
             label="responders' evoked firing (Hz)" if metric == "hz"
                   else "responders active above baseline (%)")
    globals().setdefault("_FILM_CACHE", {})[_key] = D
    return D

def _film_panel(fig, spec, D, cmap, gamma=1.0, vmin=0.0, rows=None, ts=None, colors=None):
    """Draw one film block (rows x time brains, row labels, ms titles) into SubplotSpec `spec`.
    Returns the colour norm, for a colourbar drawn by the caller.
    colors: {row key: label colour}, for rows other than the NREM strata (e.g. REM)."""
    ROWS = rows or ROWS_F; ts = ts or TS_F; cmap = plt.get_cmap(cmap)
    L, code_, res, E, tg, AR, TC, vmax = (D[k] for k in
        ("L", "code_", "res", "E", "tg", "AR", "TC", "vmax"))
    # ---- rendering: normalised convolution over recorded areas ----
    ctx = L > 0; sig = SMOOTH_UM/res
    def brain(vals):
        val = np.zeros(L.shape); m = np.zeros(L.shape)
        for a, v in vals.items():
            if np.isfinite(v): k = L == code_[a]; val[k] = max(v, 0); m[k] = 1
        if sig > 0:
            num = gaussian_filter(val*m, sig); den = gaussian_filter(m, sig)
            val = np.where(den > 1e-3, num/np.maximum(den, 1e-3), 0)
        rgba = np.zeros((*L.shape, 4)); rgba[ctx] = [.90, .91, .92, 1.]
        on = m > 0; rgba[on] = cmap(np.clip((val[on] - vmin)/(vmax - vmin), 0, 1)**gamma)
        rgba[E] = rgba[E]*0.55 + np.array([1, 1, 1, 1])*0.45   # faint area outlines
        return rgba
    def snap(a, s, t):
        v = TC.get((a, s)); return v[int(np.argmin(np.abs(tg - t/1000)))] if v is not None else np.nan
    SC = {"wake": "#111111", "noOFF": "#1a1a1a", "atOnset": "#7048e8",
          "w50_130": "#C7382D", "w130_200": "#E0855A", **(colors or {})}
    gs = spec.subgridspec(len(ROWS), len(ts), wspace=.03, hspace=.05)
    for r, (sk, sl) in enumerate(ROWS):
        for c, t in enumerate(ts):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(brain({a: snap(a, sk, t) for a in AR}), interpolation="bilinear")
            ax.set_axis_off()
            if r == 0: ax.set_title(f"{t}", fontsize=8.5, fontweight="bold", pad=3)
            if c == 0:
                ax.text(-.08, .5, sl.replace(" ", "\n", 1) if len(sl) > 7 else sl,
                        transform=ax.transAxes, va="center", ha="right", fontsize=8.5,
                        fontweight="bold", color=SC[sk], linespacing=1.1)
    return mpl.colors.PowerNorm(gamma, vmin, vmax)

def _film_colorbar(fig, rect, cmap, norm, label, gamma=1.0, vmin=0.0):
    cax = fig.add_axes(rect)
    fig.colorbar(plt.cm.ScalarMappable(cmap=plt.get_cmap(cmap), norm=norm), cax=cax,
                 extend="min" if vmin > 0 else "neither",
                 orientation="horizontal").set_label(label, fontsize=7.5)
    if gamma != 1:   # PowerNorm bunches ticks at the low end; space them evenly along the bar
        cax.set_xticks(np.unique(np.round(vmin + np.linspace(0, 1, 5)**(1/gamma)*(norm.vmax - vmin))))
    cax.tick_params(labelsize=6.5)
    return cax

def _flash_film(cmap=None, rows=None, stats=True, metric="hz", data=None, gamma=1.0, vmin=0.0,
                letter=None, title=None, title_color="#111111"):
    """data: a dict shaped like _film_data()'s, to render precomputed values instead.
    gamma > 1 keeps low values dark (colour = (value/cap)**gamma; the colourbar is warped to match).
    vmin: colour floor -- everything at or below it gets the bottom colour of the scale.
    letter/title: optional panel letter and stimulus name, top left."""
    D = data or _film_data(metric); cmap = cmap or CMAP_F; ROWS = rows or ROWS_F
    L, g, AR, vmax = D["L"], D["g"], D["AR"], D["vmax"]
    bh = BRAIN_WF*L.shape[0]/L.shape[1]
    fig = plt.figure(figsize=(len(TS_F)*BRAIN_WF + 1.3, len(ROWS)*bh + 1.0), dpi=150)
    outer = fig.add_gridspec(1, 1, left=.085, right=.995, top=.93, bottom=.16)
    norm = _film_panel(fig, outer[0], D, cmap, gamma, vmin, ROWS)
    fig.text(.995, .965, "ms", ha="right", fontsize=8.5, fontweight="bold")
    if letter: fig.text(.005, .995, letter, ha="left", va="top", fontsize=14, fontweight="bold")
    if title: fig.text(.035 if letter else .005, .99, title, ha="left", va="top", fontsize=10.5,
                       fontweight="bold", color=title_color)
    _film_colorbar(fig, [.42, .075, .18, .022], cmap, norm, D["label"], gamma, vmin)
    plt.show()
    if not stats: return
    nt = g[g.st != "o"].st.value_counts()
    print(f"flash | {metric} | colour cap {vmax:.2f} | smoothing {SMOOTH_UM} um | areas {AR}")
    print("NREM flash trials per stratum:", nt.to_dict())

# the source cell drew a demo film here; dropped on extraction.


# ===== Flash film: % of neurons active NOW, above a shared baseline =====
# Same per-trial "active" rule and source as the cell above (active_timecourse.parquet),
# but a snapshot instead of a running total:
#   * value = % of the area's units above threshold IN THAT 5 ms BIN, pooled over the row's
#     trials, minus a baseline: the area's pre-stimulus (-200..0 ms) level in the same state.
#   * the baseline is SHARED: wake rows use wake's own; every NREM row uses the no-OFF NREM
#     trials' pre-stimulus level (UP state, ~3% of units). No row is corrected with its own
#     pre-stimulus period, which for OFF-at-onset trials is not neutral.
#   * a snapshot does not accumulate spontaneous crossings, so there is no drift to remove;
#     values below baseline (suppression) are clipped to 0 on the map and printed below.
#   * colour is gamma-compressed (GAMMA_I) so weak recruitment stays dark
import json as _ji, sys as _si
import numpy as np, pandas as pd

GAMMA_I = 2.0   # colour = (value/cap)**GAMMA_I: 5 pp of a ~9 pp cap renders at ~30% brightness; 1.0 = linear
ACT_PATH_I = ("/Users/szczotka@ad.wisc.edu/projects/ece2/discoflow/analysis/manuscript/"
              "revision/outputs/artifact_masked/active_timecourse.parquet")

if "_flash_film" not in globals():   # cold kernel: define the film cell without drawing it
    _nbi = _ji.load(open("/Users/szczotka@ad.wisc.edu/projects/ece2/discoflow/analysis/manuscript/"
                         "Disconnection/notebooks/revision_reply/02_percolation_off/allen_brain_percolation.ipynb"))
    _FILM_NO_DRAW = True
    exec("".join(next(c for c in _nbi["cells"] if "def _flash_film" in "".join(c["source"]))["source"]), globals())
    _FILM_NO_DRAW = False

def _active_now():
    _key = ("active_now", STIM_F)
    if _key in globals().get("_FILM_CACHE", {}):
        return globals()["_FILM_CACHE"][_key]
    _si.path.insert(0, f"{MAN}/Disconnection/code"); import config as _c
    base = _film_data("hz")
    A = pd.read_parquet(ACT_PATH_I, filters=[("stimulus", "==", STIM_F)],
                        columns=["probe", "state", "region_base", "trial_time", "bin_time", "n_all", "n_above"])
    A = _c.select_cohort(A, "probe")
    A["sess"] = A.probe.astype(str).str.rsplit("_", n=1).str[0]
    A["tt"] = A.trial_time.round(2); A["bin_time"] = A.bin_time.astype(float).round(4)
    N = A[A.state == "N"].merge(base["g"][["sess", "tt", "st"]], on=["sess", "tt"], how="inner")
    A = pd.concat([N, A[A.state == "W"].assign(st="wake")], ignore_index=True)
    S = A.groupby(["region_base", "st", "bin_time"], observed=True)[["n_all", "n_above"]].sum()
    S["pct"] = 100*S.n_above/S.n_all
    pre = S[S.index.get_level_values("bin_time") < 0].groupby(level=[0, 1]).pct.mean()
    tg = np.round(np.arange(0.0025, 0.4, 0.005), 4)
    TC, BL = {}, {}
    for (a, s), d in S.groupby(level=[0, 1], observed=True):
        ref = "wake" if s == "wake" else "noOFF"
        if (a, ref) not in pre.index: continue
        BL[(a, s)] = pre[(a, ref)]
        TC[(a, s)] = d.droplevel([0, 1]).pct.reindex(tg).values - BL[(a, s)]
    AR = [a for a in base["AR"] if (a, "noOFF") in TC]
    vmax = float(np.nanpercentile([np.nanmax(TC[(a, s)]) for a in AR for s in ("wake", "noOFF")
                                   if (a, s) in TC], 85))
    D = dict(base, tg=tg, AR=AR, TC=TC, vmax=vmax, BL=BL,
             label="neurons active above 1 SD, above baseline (%)")
    globals().setdefault("_FILM_CACHE", {})[_key] = D
    return D



# ===== REM snapshot film by CROWDING: flash / click / puff, one composite =====
# Figure 14's measure and rendering, for REM. Rows are pre-stimulus crowding bins instead of
# OFF strata:
#   * crowding = frac50 from rebuttal_cache/crowding_per_trial.parquet (build_crowding_per_trial.py):
#     the fraction of the trial's neurons whose own -200..0 ms rate already sits >= halfway up
#     their WAKE evoked excursion (w_base + 0.5*(w_peak - w_base)), same stimulus
#   * terciles are cut WITHIN animal, pooling stimuli, on animals with >= 10 REM trials
#     (MIN_TR_R; Fig 5's REM cosine panel uses 24, which drops 3 more animals)
#   * value = % of the area's units above threshold (mean + 1 SD of the trial's own -1..0 s
#     baseline; REM has no UP-state selection) in each 5 ms bin, minus that ROW'S OWN
#     -200..0 ms level. Unlike Figure 14, the baseline is per row, not shared: crowding is
#     DEFINED by pre-stimulus firing, so crowded trials already sit higher before the
#     stimulus (VISp 8% vs 5% of units). Against a shared REM baseline that tonic offset reads
#     as recruitment -- +2 pp at 40 ms, and a flat +3 pp for click at every lag. The REM
#     pre-stimulus window holds no transient (the reason Figure 14 avoided own baselines was
#     the OFF sitting inside it at onset), so the row's own level is the right reference.
#   * colour: magma, GAMMA_I, one cap shared across the three stimuli
import json as _jr, inspect as _inr, sys as _sr
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt

_NBR = ("/Users/szczotka@ad.wisc.edu/projects/ece2/discoflow/analysis/manuscript/"
        "Disconnection/notebooks/revision_reply/02_percolation_off/allen_brain_percolation.ipynb")
if "_film_panel" not in globals() or "colors" not in _inr.signature(_film_panel).parameters:
    # cold kernel, or a kernel that ran the film cell before it took `colors`
    _cr = _jr.load(open(_NBR))["cells"]
    _FILM_NO_DRAW = True
    exec("".join(next(c for c in _cr if "def _flash_film" in "".join(c["source"]))["source"]), globals())
    _FILM_NO_DRAW = False
GAMMA_I = globals().get("GAMMA_I", 2.0)

_ADIR_R = ("/Users/szczotka@ad.wisc.edu/projects/ece2/discoflow/analysis/manuscript/"
           "revision/outputs/artifact_masked/")
CROWD_R = _ADIR_R + "rebuttal_cache/crowding_per_trial.parquet"
MIN_TR_R = 10                       # REM trials per animal (Fig 5 uses 24 = 3 x MINCELL)
_STIMS_R = [("A", "flash", "FLASH", "active_timecourse.parquet"),
            ("B", "click", "CLICK", "active_timecourse_click-puff.parquet"),
            ("C", "puff",  "PUFF",  "active_timecourse_click-puff.parquet")]
ROWS_R = [("Rhi", "high crowding"), ("Rmid", "mid crowding"), ("Rlo", "low crowding"),
          ("wake", "wake")]
_RCOL = {"Rhi": "#C1121F", "Rmid": "#D9646B", "Rlo": "#E8A3A6"}

def _rem_crowd_bins():
    """REM trials -> crowding tercile (within animal, stimuli pooled)."""
    cr = pd.read_parquet(CROWD_R, columns=["sess", "subject", "state", "stimulus", "trial_time", "frac50"])
    cr = cr[(cr.state.astype(str) == "R") & cr.stimulus.isin([s for _, s, _, _ in _STIMS_R])].copy()
    cr["tt"] = cr.trial_time.round(2)
    cr = cr.dropna(subset=["frac50"]).drop_duplicates(["sess", "stimulus", "tt"])
    cr = cr[cr.groupby("subject").subject.transform("size") >= MIN_TR_R]
    cr["st"] = cr.groupby("subject").frac50.transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=["Rlo", "Rmid", "Rhi"])).astype(str)
    return cr

def _active_rem(stim, path):
    _key = ("active_rem_crowd", stim)
    if _key in globals().get("_FILM_CACHE", {}):
        return globals()["_FILM_CACHE"][_key]
    _sr.path.insert(0, f"{MAN}/Disconnection/code"); import config as _c
    base = _film_data("hz")                       # parcellation + recorded-area list
    A = pd.read_parquet(path, filters=[("stimulus", "==", stim), ("state", "in", ["W", "R"])],
                        columns=["probe", "state", "region_base", "trial_time", "bin_time", "n_all", "n_above"])
    A = _c.select_cohort(A, "probe")
    A["sess"] = A.probe.astype(str).str.rsplit("_", n=1).str[0]
    A["tt"] = A.trial_time.round(2); A["bin_time"] = A.bin_time.astype(float).round(4)
    A["state"] = A.state.astype(str)
    cb = _rem_crowd_bins(); cb = cb[cb.stimulus == stim]
    R = A[A.state == "R"].merge(cb[["sess", "tt", "st", "frac50", "subject"]], on=["sess", "tt"], how="inner")
    A = pd.concat([R, A[A.state == "W"].assign(st="wake")], ignore_index=True)
    S = A.groupby(["region_base", "st", "bin_time"], observed=True)[["n_all", "n_above"]].sum()
    S["pct"] = 100*S.n_above/S.n_all
    pre = S[S.index.get_level_values("bin_time") < 0].groupby(level=[0, 1]).pct.mean()
    tg = np.round(np.arange(0.0025, 0.4, 0.005), 4)
    TC, BL = {}, {}
    for (a, s), d in S.groupby(level=[0, 1], observed=True):
        ref = pre.get((a, s))                  # the row's own pre-stimulus level
        if ref is None or not np.isfinite(ref): continue
        BL[(a, s)] = ref
        TC[(a, s)] = d.droplevel([0, 1]).pct.reindex(tg).values - ref
    AR = [a for a in base["AR"] if (a, "Rlo") in TC]
    vmax = float(np.nanpercentile([np.nanmax(TC[(a, s)]) for a in AR for s in ("wake", "Rlo")
                                   if (a, s) in TC], 85))
    tri = R.drop_duplicates(["sess", "tt"])
    D = dict(base, tg=tg, AR=AR, TC=TC, vmax=vmax, BL=BL, PRE=pre,
             ntr=tri.st.value_counts().to_dict(), nan=int(tri.subject.nunique()),
             frac=tri.groupby("st").frac50.mean().to_dict(),
             label="neurons active above 1 SD, above pre-stimulus (%)")
    globals().setdefault("_FILM_CACHE", {})[_key] = D
    return D

# ════════════════════
# SECTION 7 · the film panel, ridge redraw, legend headroom (vendored: COMPOSITE v3)
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
import json as _j3, time as _t3
_AB3 = None   # HARVEST: _film_bootstrap is unreachable (the film helpers are
              # vendored above), so its notebook path is not resolved here.
# REVISION_OUT already carries the artifact suffix; do not add it twice.
_ADIR3 = str(_cfg.REVISION_OUT) + '/'
_ACT3 = _ADIR3 + 'active_timecourse_click-puff.parquet'
_STIM3 = BLOCKS[0][1]   # placeholder; the assembly sets it per block

# ── the film: rows, colours, frames ───────────────────────────────────────────────
FILM_GROUPS = [("wake", 1), ("NREM", 4), ("REM", 3)]
FILM_ROWS = [("wake", ""),           # labelled by its own gutter bracket, not inline
             ("atOnset", "OFF at onset"), ("w50_130", "early OFF"), ("w130_200", "late OFF"),
             ("noOFF", "no OFF"),
             ("Rhi", "high crowding"), ("Rmid", "mid crowding"), ("Rlo", "low crowding")]
FILM_COL = {"atOnset": "#1d3f6e", "w50_130": "#3B6FA8", "w130_200": "#6f9bd1",
            "noOFF": "#7fa6d6", "Rhi": "#C1121F", "Rmid": "#D9646B", "Rlo": "#E8A3A6",
            "wake": "#111111"}
FILM_TS = list(range(30, 161, 10))      # frames, ms


def _film_bootstrap():
    """Define allen_brain_percolation's film helpers here, without drawing anything.

    Three source cells are exec'd: the paths cell (OT / PER / RT / PARC), the film cell
    (_film_panel, _film_data) and the two data cells, each sliced short of the line that
    renders. The slices matter: _active_now's cell ends by drawing five colour-scale
    candidates, and _active_rem's builds all three stimuli, which is three times the work
    for two blocks this figure does not use.

    rcParams are saved and restored around it. The paths cell sets font.size 9.5 and
    figure.dpi 120 for that notebook's full-page films; inherited here they would resize
    every tick label in the composite.
    """
    c = _j3.load(open(_AB3))["cells"]
    def src(tag): return "".join(next(x for x in c if tag in "".join(x["source"]))["source"])
    g = globals()
    rc = dict(plt.rcParams); show = plt.show; plt.show = lambda *a, **k: None
    try:
        exec(src("OT=str(_cfg.R_STATS"), g)                  # paths + parcellation
        g["_FILM_NO_DRAW"] = True; exec(src("def _flash_film"), g); g["_FILM_NO_DRAW"] = False
        s = src("def _active_now"); exec(s[:s.index("_DI = _active_now()")], g)
        s = src("def _active_rem"); exec(s[:s.index("_DR = {stim:")], g)
    finally:
        plt.show = show; plt.rcParams.update(rc); plt.close("all")


def _film_build(stim=_STIM3, act=_ACT3):
    """NREM-by-OFF rows + REM-by-crowding rows + wake, for one stimulus, on one grid.

    Exactly Figure 16b's assembly: the NREM strata and their shared no-OFF reference come
    from _active_now, the three crowding bins and wake from _active_rem (own-row
    reference, because crowding IS pre-stimulus firing), and the area list is the
    intersection so no row is drawn on a map the other half does not have.
    """
    if "_film_panel" not in globals(): _film_bootstrap()
    globals()["STIM_F"] = stim; globals()["ACT_PATH_I"] = act
    N, R = _active_now(), _active_rem(stim, act)
    TC = {k: v for k, v in N["TC"].items() if k[1] != "wake"}
    TC.update({k: v for k, v in R["TC"].items() if k[1] in ("Rhi", "Rmid", "Rlo", "wake")})
    AR = [a for a in N["AR"] if a in R["AR"]]
    D = dict(R, AR=AR, TC=TC)
    w = (R["tg"] > .02) & (R["tg"] < .20)
    cap, i0 = {}, 0
    for gname, n in FILM_GROUPS:
        ks = [k for k, _ in FILM_ROWS[i0:i0 + n]]; i0 += n
        cap[gname] = float(np.nanpercentile(
            [np.nanmax(TC[(a, k)][w]) for a in AR for k in ks if (a, k) in TC], 95))
    ntr = N["g"][N["g"].st != "o"].st.value_counts().to_dict()
    return D, cap, dict(nrem_trials=ntr, rem_trials=R["ntr"], rem_animals=R["nan"],
                        crowd_frac={k: round(v, 3) for k, v in R["frac"].items()})


def panel_film_click(fig, spec, letter="B"):
    """Draw the film block into `spec`: brains, TIME arrow, state brackets, 3 colourbars.

    _film_panel already renders rows x frames into a SubplotSpec, so the block is three
    calls -- one per colour group -- into a 3-row subgridspec with the group sizes as
    height ratios. Everything after that is furniture, and all of it is placed from the
    spec's own bbox so the panel follows the gridspec instead of fixed figure fractions.

    Type sizes are reset after each call: _film_panel writes row labels and frame times at
    8.5 pt, which is right for a full-page film and roughly twice what this figure uses.
    """
    D, cap, meta = globals()["_FILM_CLICK"]
    # Capped at fig 5's height. Every offset in this function is written as
    # <inches>/H, so a TALLER figure shrinks them all in figure fractions and
    # the TIME arrow slides toward the first brain row. The cap reproduces
    # fig 5's internal spacing at any figure height.
    H = min(fig.get_size_inches()[1], 12.0)
    bb = spec.get_position(fig)
    sub = spec.subgridspec(len(FILM_GROUPS), 1,
                           height_ratios=[n for _, n in FILM_GROUPS], hspace=.10)
    norms, tops, i0 = [], [], 0
    for gi, (gname, n) in enumerate(FILM_GROUPS):
        n0 = len(fig.axes)
        norms.append(_film_panel(fig, sub[gi], dict(D, vmax=cap[gname]), "magma", 1.0,
                                 rows=FILM_ROWS[i0:i0 + n], colors=FILM_COL, ts=FILM_TS))
        for a in fig.axes[n0:]:
            for t in a.texts: t.set_fontsize(5.2)
            if a.get_title():
                if gi == 0: tops.append(a)
                a.set_title("")                  # frame times are drawn on the arrow below
        i0 += n
    # TIME arrow, with the frame times written along it (replaces 14 per-brain titles)
    xs = [(a.get_position().x0 + a.get_position().x1)/2 for a in tops]
    ya = bb.y1 + .165/H
    fig.add_artist(mpl.patches.FancyArrowPatch(
        (tops[0].get_position().x0, ya), (tops[-1].get_position().x1 + .008, ya),
        transform=fig.transFigure, arrowstyle="-|>,head_length=4,head_width=2.2",
        color=INK, lw=.9, mutation_scale=1))
    for x, t in zip(xs, FILM_TS):
        fig.add_artist(mpl.lines.Line2D([x, x], [ya - .018/H, ya + .018/H], color=INK, lw=.7))
        fig.text(x, ya + .030/H, f"{t}", ha="center", va="bottom", fontsize=5.2,
                 fontweight="bold")
    fig.text(tops[0].get_position().x0 - .006, ya, "TIME (ms)", ha="right", va="center",
             fontsize=5.6, fontweight="bold", color=INK)
    # One bracket + rotated label per state group in the left gutter, wake included. Wake is
    # the reference for BOTH sleep halves, and with a bracket on NREM and REM only it read as
    # the last row of REM. Bracket length is the group's extent, so wake's is one row long.
    # Wake now leads the block, so it reads as the reference the two sleep halves are
    # compared against rather than as an afterthought below them.
    GCOL = {"NREM": NRC, "REM": REC, "wake": "#111111"}
    for gi, (gname, n) in enumerate(FILM_GROUPS):
        gb = sub[gi].get_position(fig); gh = gb.y1 - gb.y0
        col = GCOL[gname]
        fig.add_artist(mpl.lines.Line2D([bb.x0 - .098]*2, [gb.y0 + .03*gh, gb.y1 - .03*gh],
                                        color=col, lw=1.3))
        fig.text(bb.x0 - .104, (gb.y0 + gb.y1)/2, gname, rotation=90, ha="right",
                 va="center", fontsize=6.0, fontweight="bold", color=col)
    # a rule at every group boundary, for the same reason: one rule above REM and none below
    # it grouped wake with REM by proximity.
    for gi in range(len(FILM_GROUPS) - 1):
        ga, gnext = sub[gi].get_position(fig), sub[gi + 1].get_position(fig)
        yd = (ga.y0 + gnext.y1)/2
        fig.add_artist(mpl.lines.Line2D([bb.x0 - .094, bb.x1], [yd, yd], color=INK, lw=.7))
    # one colourbar per colour group, right of the block
    cx = bb.x1 + .012
    for gi, (gname, n) in enumerate(FILM_GROUPS):
        gb = sub[gi].get_position(fig); gh = gb.y1 - gb.y0
        cax = fig.add_axes([cx, gb.y0 + .10*gh, .007, .80*gh])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap="magma", norm=norms[gi]), cax=cax)
        cax.tick_params(labelsize=4.8, length=1.5, width=.5)
        cb.outline.set_linewidth(.5)
        cb.locator = mpl.ticker.MaxNLocator(3 if n > 1 else 2); cb.update_ticks()
    fig.text(cx + .040, (bb.y0 + bb.y1)/2, "% of units active, above pre-stimulus",
             rotation=90, ha="center", va="center", fontsize=5.2)
    # the panel letter clears the time axis, so it sits higher than the other eight
    if letter:
        fig.text(bb.x0 - .055, bb.y1 + .030, letter, fontsize=15, fontweight="bold",
                 va="top", ha="left", color=INK)
    return dict(stimulus=_STIM3, areas=len(D["AR"]),
                caps={k: round(v, 2) for k, v in cap.items()}, **meta)


def _ridge_grad(ax, tp, y0, yv, lats, sch, xlim, z, n=320, sigma=6.0):
    """_draw_ridge's latency shading, reusable at any offset and z-order.

    A KDE of the tier's responder peak latencies is painted across the ridge and clipped
    to its own outline, so the bright part of the fill marks WHERE THE PEAKS CLUSTER --
    that is the information a flat fill throws away. The ramp starts at white, which is
    opaque, so the fill still occludes whatever is drawn behind it.
    """
    from matplotlib.colors import LinearSegmentedColormap as _LSC
    from matplotlib.patches import Polygon as _Poly
    from scipy.ndimage import gaussian_filter1d as _g1
    if len(lats) <= 5 or yv.max() <= y0 + 1e-3:
        ax.fill_between(tp, y0, yv, color=sch["fill_mid"], lw=0, zorder=z); return
    cnt, _ = np.histogram(lats, bins=n, range=xlim)
    dens = _g1(cnt.astype(float), sigma=sigma); dens /= max(dens.max(), 1e-9)
    cmap = _LSC.from_list("rg", ["#ffffff", sch["fill_mid"], sch["fill_dark"]], N=256)
    tv = np.linspace(xlim[0], xlim[1], n)
    mesh = ax.pcolormesh(np.vstack([tv, tv]),
                         np.vstack([np.full(n, y0), np.full(n, yv.max())]),
                         np.vstack([dens, dens]), cmap=cmap, vmin=0, vmax=1,
                         shading="gouraud", zorder=z, rasterized=True)
    yf = np.interp(tv, tp, yv)
    poly = _Poly(list(zip(tv, np.full(n, y0))) + list(zip(tv[::-1], yf[::-1])),
                 closed=True, transform=ax.transData)
    ax.add_patch(poly); poly.set_visible(False); mesh.set_clip_path(poly)


def _redraw_ridges(fig, pa, tiers=("cortex", "thalamus", "brainstem"),
                   xmax=260, step=.55, vs=2.1):
    """Replace panel A's ridge row with the overlapping ridgeline, latency shading kept.

    fig5_panelA_pub lives in _panelC_orderings.py, which rem_panelC_orderings.ipynb and
    code/figures/fig5_summary.py also use, so the design change is made HERE -- clear the
    three ridge axes it returned and redraw them -- rather than by editing the shared
    renderer out from under its other callers.

    DESIGN
      overlap    the three tiers overlap by about 45%, each with a white outline under its
                 coloured one so it reads as sitting in FRONT of its neighbour rather than
                 crossing it.
      depth      drawn ctx -> thal -> bs, so the LOWER tier is in front: bs occludes thal,
                 thal occludes ctx. Drawn the other way round (which is what the first
                 pass did) ctx sat on top and the two tiers below it were hidden behind
                 their own neighbour.
      fill       the latency KDE, not a flat colour: the bright part of each ridge is
                 where that tier's responder peaks cluster. This is the one piece of
                 information the plain-fill variant lost, so it is kept.
      wake       a dashed grey ghost at the same offset in the NREM and REM columns, so
                 the wake-to-state gap -- the panel's whole point in REM -- is visible
                 inside each tier rather than only across columns.

    ALSO FIXES the "1x" scale bar. The shared renderer puts it at x = -0.085 in axes
    coordinates and the tier labels at -0.025 with ha="right", so the bar and the word
    "ctx" landed on top of each other. Here the tier names sit INSIDE the panel on their
    own baselines and the bar is out in the margin, where neither can reach the other.
    """
    RD = _ridge_data_fig5(list(tiers))
    t_ms = times*1000
    xlim = (-250, xmax)
    msk = (t_ms >= xlim[0]) & (t_ms <= xlim[1]); tp = t_ms[msk]
    Gr = pa["ridge"].get_subplotspec().get_gridspec()
    rax = [a for a in fig.axes
           if a.get_subplotspec() is not None
           and a.get_subplotspec().get_gridspec() is Gr
           and a.get_subplotspec().rowspan.start == 1]
    rax.sort(key=lambda a: a.get_position().x0)
    AB = {"cortex": "ctx", "thalamus": "thal", "brainstem": "bs"}
    lo, hi = -step*.35, 2*step + step*vs*1.06
    for j, (ax, k) in enumerate(zip(rax, ("W", "N", "R"))):
        ax.clear()
        sch = _RIDGE_SCHEME[k]
        for i, t in enumerate(tiers):           # ctx first (back) ... bs last (front)
            y0, z = (len(tiers) - 1 - i)*step, 10 + 8*i
            w = RD["W"][t]; yw = w["mu"][msk]*w["h"]*step*vs + y0
            d = w if k == "W" else RD[k][t]
            y = yw if k == "W" else d["mu"][msk]*d["h"]*step*vs + y0
            _ridge_grad(ax, tp, y0, y, d["lats"], sch, xlim, z)
            ax.plot(tp, y, lw=1.9, color="white", zorder=z + 1, solid_capstyle="round")
            ax.plot(tp, y, lw=1.0, color=sch["line"], zorder=z + 2, solid_capstyle="round")
            if k != "W":
                ax.plot(tp, yw, lw=.7, color="#8a8a8a", ls=(0, (2.5, 1.5)), zorder=z + 3)
            if j == 0:
                ax.text(xlim[0] + 5, y0 + .03, AB[t], fontsize=5.0, color="#777",
                        ha="left", va="bottom", zorder=z + 4)
        ax.set_xlim(*xlim); ax.set_ylim(lo, hi); ax.set_yticks([])
        ax.set_xticks([v for v in (-200, -100, 0, 100, 200, 300, 400) if v <= xmax])
        ax.tick_params(axis="x", labelsize=5.8, length=2.0, pad=1.5)
        ax.set_xlabel("time from stimulus (ms)" if j == 1 else "", fontsize=6.6, labelpad=1.5)
        for sp in ("left", "right", "top"): ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#666"); ax.spines["bottom"].set_linewidth(.5)
        ax.plot([0], [lo], marker="^", ms=2.6, color="#1a1a1a", clip_on=False, zorder=40)
        if j == 0:                                   # 1x scale bar, out in the margin
            yb = 2*step
            ax.plot([-.125, -.125], [yb, yb + step*vs], transform=ax.get_yaxis_transform(),
                    color="#1a1a1a", lw=1.3, clip_on=False, solid_capstyle="butt")
            ax.text(-.138, yb + step*vs*.5, "1\u00d7", transform=ax.get_yaxis_transform(),
                    fontsize=5.4, va="center", ha="right", color="#333", clip_on=False)


def _clear_legend(ax, pad=.03, max_grow=1.2):
    """Raise the top of the y-axis until the legend sits over empty space.

    These panels are about 4.3 x 1.9 cm and a five-entry legend is a third of that, so no
    corner of them is reliably free -- in panel C it sat across the wake decay. Rather than
    guess a headroom factor, measure one: take the legend's box in AXES coordinates, find
    the highest drawn point inside its x-span (lines and the SEM/IQR ribbons both), and
    grow the top until that point sits `pad` below the legend. The legend is positioned in
    axes coordinates, so its box does not move when the limits change.

    Grows by at most `max_grow` of the original span. A panel whose legend cannot be
    cleared keeps a readable scale instead of flattening to nothing.
    """
    fig = ax.figure
    lg = ax.get_legend()
    if lg is None: return
    try:
        rend = fig.canvas.get_renderer()
    except AttributeError:
        fig.canvas.draw(); rend = fig.canvas.get_renderer()
    bb = lg.get_window_extent(rend).transformed(ax.transAxes.inverted())
    if bb.y0 - pad <= .15: return            # legend taller than the panel; nothing to do
    y0, y1 = ax.get_ylim(); span = y1 - y0
    xlo, xhi = ax.get_xlim()
    xa, xb = xlo + bb.x0*(xhi - xlo), xlo + bb.x1*(xhi - xlo)
    top = -np.inf
    for ln in ax.get_lines():
        x = np.asarray(ln.get_xdata(), float); y = np.asarray(ln.get_ydata(), float)
        m = (x >= xa) & (x <= xb) & np.isfinite(y)
        if m.any(): top = max(top, float(y[m].max()))
    for col in ax.collections:
        for pth in col.get_paths():
            v = pth.vertices
            m = (v[:, 0] >= xa) & (v[:, 0] <= xb) & np.isfinite(v[:, 1])
            if m.any(): top = max(top, float(v[m, 1].max()))
    if not np.isfinite(top): return
    need = y0 + (top - y0)/(bb.y0 - pad)
    ax.set_ylim(y0, min(max(y1, need), y0 + (1 + max_grow)*span))


# ── v2's source, up to its patch loop: gives us `_s` (base) and `_PATCH` (v2's edits) ──
_v2 = None

# ═════════════════════════════════════════════════
# SECTION 8 · panel A cosmetics (vendored: FIG 5 FINAL)
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
def _pa_row_axes(fig, pa, row):
    """The axes of one row of panel A's own inner gridspec (0 = heatmaps, 1 = ridges)."""
    G = pa["ridge"].get_subplotspec().get_gridspec()
    ax = [a for a in fig.axes
          if a.get_subplotspec() is not None
          and a.get_subplotspec().get_gridspec() is G
          and a.get_subplotspec().rowspan.start == row]
    return sorted(ax, key=lambda a: a.get_position().x0)


def _shrink_cbar(fig, pa, wfrac=.55, hfrac=.55, title_fs=7.5, tick_fs=6.0):
    """Shrink panel A's colourbar and its title, keeping both centred where they were.

    Done by repositioning rather than by changing fig5_panelA_pub, because that renderer
    is shared and its other callers draw panel A at full-page size, where 42% of the block
    width is the right answer.
    """
    cax = pa["cbar"].ax
    p = cax.get_position()
    w, h = p.width*wfrac, p.height*hfrac
    cx = (p.x0 + p.x1)/2
    cax.set_position([cx - w/2, p.y0 + (p.height - h)/2, w, h])
    cax.tick_params(labelsize=tick_fs, length=0, pad=2.0)
    q = cax.get_position()
    for t in fig.texts:                       # the bar's title is a figure-level text
        if t.get_text().startswith("firing rate"):
            t.set_fontsize(title_fs); t.set_position((cx, q.y1 + .004))


def _tighten_ridges(fig, pa, close=.40):
    """Close `close` of the gap between the heatmap row and the ridge row.

    Panel A's inner split is height_ratios [3.3, 1] with hspace 0.34 -- a fraction of the
    MEAN row height, so the gap grew with the panel when it was made taller. Moving the
    ridge axes up leaves their height, and the 1x scale bar that is drawn in their axes
    coordinates, exactly as they were.
    """
    heat = _pa_row_axes(fig, pa, 0)
    rid = _pa_row_axes(fig, pa, 1)
    if not heat or not rid: return 0.0
    gap = min(a.get_position().y0 for a in heat) - max(a.get_position().y1 for a in rid)
    dy = gap*close
    for a in rid:
        p = a.get_position()
        a.set_position([p.x0, p.y0 + dy, p.width, p.height])
    return dy

# ════════════════════════════════════════════════
# SECTION 9 · state brackets (vendored: FIG 5 v4 LAYOUT)
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
def _state_brackets(fig, groups, dy=.031, lw=1.1, fs=6.4):
    """A short rule + state name over each group of panels in the lower rows.

    Once the dose row and the cosine row each carry an NREM panel and a REM panel, trace
    colour alone stops being enough -- it says which state a CURVE belongs to, not which
    state a PANEL is about, and the two cosine panels of a pair differ by tier rather than
    by state. The bracket says it once per group.
    """
    # dy clears the PANEL LETTERS. They are drawn at p.y1 + .022 with va="top", so they
    # occupy y1 + .0066 .. y1 + .022; a bracket at .015 ran straight through them, and over
    # a two-panel group the centred label landed exactly on the second panel's letter
    # (NREM on F, REM on H). .031 puts the rule above the whole letter band.
    for axes, label, col in groups:
        axes = axes if isinstance(axes, (list, tuple)) else (axes,)
        ps = [a.get_position() for a in axes]
        x0, x1 = min(p.x0 for p in ps), max(p.x1 for p in ps)
        y = max(p.y1 for p in ps) + dy
        fig.add_artist(mpl.lines.Line2D([x0, x1], [y, y], color=col, lw=lw,
                                        transform=fig.transFigure, clip_on=False))
        fig.text((x0 + x1)/2, y + .003, label, ha="center", va="bottom",
                 fontsize=fs, fontweight="bold", color=col)

# ══════════════════════════════
# SECTION 10 · REM dose with wake at its own crowding (vendored: FIG 5 v5)
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
def dose_measure_rem(ax, key, col=None):
    """v4's dose_measure_rem, plus wake's own crowding so the reference can be a point.

    The wake x is built with exactly the join the REM curve uses -- same product, same
    (sess, stimulus, tt) key, same de-duplication -- so the two are on one axis rather
    than one being a number quoted from somewhere else.
    """
    T = _active_measures()
    cr = pd.read_parquet(SRC["crowd"]); cr["state"] = cr.state.astype(str)
    cr["tt"] = cr.trial_time.round(1)
    R = cr[cr.state == "R"]
    d = (T[T.state == "R"]
         .merge(R[["sess", "stimulus", "tt", "frac50"]], on=["sess", "stimulus", "tt"],
                how="inner")
         .drop_duplicates(["sess", "stimulus", "tt"])
         .rename(columns={"frac50": "x", key: "y"}))
    if d.empty:
        ax.text(.5, .5, "no REM trials after the crowding join", transform=ax.transAxes,
                ha="center", va="center", fontsize=6); return {"n": 0}
    w = T[T.state == "W"]
    W = cr[cr.state == "W"]
    wj = (w.merge(W[["sess", "stimulus", "tt", "frac50"]], on=["sess", "stimulus", "tt"],
                  how="inner").drop_duplicates(["sess", "stimulus", "tt"]))
    wkx = wj.groupby(wj.sess.astype(str).str.split("_").str[0]).frac50.mean()
    _saved = globals().get("_WKR")
    globals()["_WKR"] = w.groupby(w.sess.str.split("_").str[0])[key].mean()
    try:
        r = _dose_centred(ax, d, "fraction of neurons crowded",
                          dict((m[0], m[2]) for m in MEASURES)[key],
                          col or "#C1121F", nq=5, rnd=.01, fmt="{:.2f}", wake_x=wkx)
    finally:
        if _saved is None: globals().pop("_WKR", None)
        else: globals()["_WKR"] = _saved
    r["n"] = len(d); r["wake_trials"] = int(len(wj))
    return r

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 11 · the figure
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
import os as _os, json as _json, glob as _glob, re, numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec

CM = 1/2.54
NRC, REC, CNC, INK, GREY = "#3B6FA8", "#C1121F", "#6B6B6B", "#1a1a1a", "#8a9098"
EXC_C, INH_C = "#C7382D", "#2E8B8B"

def _pack(n, rng, r=1.0, mind=.26, tries=400):
    """Cell 1's packer, with its give-up path fixed.

    There, when `tries` rejection samples all fail the minimum-spacing test, the for/else
    appends `v` -- the last draw from the square [-1,1]^2, which is usually the sample that
    was just rejected FOR BEING OUTSIDE the circle. At nresp=44 that rarely fired; at 62 it
    fires often, which is why dropouts appeared outside the ring. Here spacing is relaxed
    instead, and the last resort is still a point inside the circle.
    """
    pts, lim = [], (r - .07)**2
    for _ in range(n):
        placed, m = False, mind
        for _relax in range(6):
            for _ in range(tries):
                v = rng.uniform(-1, 1, 2)
                if v[0]**2 + v[1]**2 > lim: continue
                if all((v[0]-p[0])**2 + (v[1]-p[1])**2 > m**2 for p in pts):
                    pts.append(v); placed = True; break
            if placed: break
            m *= .75
        if not placed:
            while True:
                v = rng.uniform(-1, 1, 2)
                if v[0]**2 + v[1]**2 <= lim: pts.append(v); break
    return np.array(pts) if pts else np.zeros((0, 2))

REVx = f"{MAN}/revision/outputs"
DISx = f"{MAN}/Disconnection"
BS_COS = f"{PSTH_DIR}/cosine_hybrid_per_trial_wtemplate_brainstem/per_trial_cosine.csv"
BS_READY = _os.path.exists(BS_COS)

def _wake_reach():
    """per-animal mean wake cortical reach, for the intact-ceiling line in B and H.
    Same product the sleep panels use (reach_per_trial), state W: 10,666 trials."""
    if "_WKR" in globals(): return globals()["_WKR"]
    r = pd.read_parquet(SRC["reach"])
    w = r[r.state.astype(str) == "W"]
    g = w.groupby(w.sess.astype(str).str.split("_").str[0]).p_bs.mean()
    globals()["_WKR"] = g
    return g

def _dose_centred(ax, d, xlab, ylab, col, nq=5, rnd=10, fmt="{:.0f}", edges=None,
                  wake_x=None):
    """Reach panels, centred WITHIN animal -- the quantity the LMM actually tests.

    The models are reach ~ predictor + (1|subject) + (1|session): random intercepts
    absorb each animal's baseline reach, so the fixed effect is the WITHIN-animal slope.
    Plotting raw reach instead showed that slope on top of a between-animal sd of ~0.12,
    which is as large as the effect, so 30-odd faint lines read as noise and the panel
    looked unconvincing despite p = 1e-65 (OFF onset) and p = 2e-8 (crowding).
    Centring each animal on its own mean removes exactly what the random intercept
    removes. The grand mean is printed so the absolute level is not lost.
    """
    d = d.dropna(subset=["x", "y"]).copy()
    # aggregate per ANIMAL, not per session. `sess` is subject_experiment and 12 animals
    # contribute two sessions (day1 and the _RT day), so grouping on sess counted them
    # twice: 34 "animals" for 22 real ones, and it flattered H (26/32 -> 16/22).
    # The LMM reports n_subjects = 22, which is what this now matches.
    d["subject"] = d.sess.astype(str).str.split("_").str[0]
    # Binning. Default is within-animal quantiles (the sample the LMM is fitted on);
    # only the TICK LABELS are rounded.
    #
    # `edges` switches to FIXED bins, which is what B uses so the axis reaches the early
    # OFF onsets. Quantile bins hide them: the detector window is 5-200 ms, so onsets run
    # 52.5-197.5, but only 10% of trials start before 90 ms and a quintile cannot resolve
    # them -- the lowest bin MEAN is 90, which is why the panel appeared to begin there.
    # Fixed edges were avoided originally because partly-populated bins drop whole animals
    # via the dropna below (that is real for H: 16/22 -> 10/20). Measured for B, it is
    # not: edges [50,80,110,140,170,200] keep 27 of 28 animals, with 459 trials in the
    # first bin. So B takes fixed edges and H stays on quantiles.
    if edges is not None:
        d = d[(d.x >= edges[0]) & (d.x < edges[-1])].copy()
        d["q"] = pd.cut(d.x, bins=edges, right=False, labels=False)
    else:
        d["q"] = d.groupby("subject").x.transform(
            lambda v: pd.qcut(v.rank(method="first"), nq, labels=False))
    piv = d.pivot_table(index="subject", columns="q", values="y",
                        aggfunc="mean").dropna()
    xmid = d.groupby("q").x.median().reindex(piv.columns)
    if edges is not None:
        # Label fixed bins by their LEFT EDGE, so the axis reads 50, 80, 110, ... and the
        # panel visibly starts where the detector does. Each point is the mean over
        # trials in [edge, next edge); bins are 30 ms wide. The within-bin median (70 for
        # the first bin) and the midpoint (65) both read as if the panel began later than
        # it does. Nothing can sit at exactly 50: the OFF window is 5-200 ms on a 5 ms
        # grid, so the earliest onset that exists is 52.5 ms.
        xmid = pd.Series(edges[:-1], index=range(len(edges) - 1)).reindex(piv.columns)
        rnd = 1
    cen = piv.sub(piv.mean(axis=1), axis=0)
    xs = np.arange(cen.shape[1])
    # per-animal lines removed: 22 centred traces crossing each other read as noise
    # and buried the mean. Spread is the IQR ribbon; consistency is the n/N count.
    q1, q3 = cen.quantile(.25), cen.quantile(.75)
    ax.fill_between(xs, q1.values, q3.values, color=col, alpha=.11, lw=0, zorder=2)
    m, se = cen.mean(), cen.sem()
    ax.fill_between(xs, m - se, m + se, color=col, alpha=.22, lw=0, zorder=4)
    ax.plot(xs, m.values, color=col, lw=1.9, zorder=5)
    ax.scatter(xs, m.values, s=15, color=col, ec="white", lw=.7, zorder=6)
    ax.axhline(0, color="#9aa0a6", lw=.6, ls=(0, (3, 2)), zorder=1)
    # wake, expressed in the same within-animal units: each animal's wake reach minus its
    # own sleep-state mean, then averaged. Shows how far the best bin gets toward intact.
    wk_stat = None
    try:
        wk = (_wake_reach().reindex(piv.index) - piv.mean(axis=1)).dropna()
        if len(wk) >= 5:
            wm, wse = float(wk.mean()), float(wk.sem())
            wk_stat = dict(mean=round(wm, 3), sem=round(wse, 3), n=int(len(wk)))
            if wake_x is None:
                # No wake x exists for this axis -- OFF onset is undefined for a state with
                # no OFF periods -- so wake can only be a LEVEL, drawn across the panel.
                # band = SEM across animals, matching the data curve's band. Without it the
                # dashed line reads as an exact value rather than an estimate.
                ax.axhspan(wm - wse, wm + wse, color="#1a1a1a", alpha=.07, lw=0, zorder=2)
                ax.axhline(wm, color="#1a1a1a", lw=1.0, ls=(0, (5, 2)), zorder=3)
                ax.text(xs[-1], wm, "wake", fontsize=5.8, color="#1a1a1a",
                        va="bottom", ha="right", fontweight="bold")
            else:
                # Crowding IS defined for wake and it is low, so wake is a POINT at its own
                # x. The bins are drawn on a CATEGORICAL axis (one slot per quantile), so
                # the wake value has to be mapped through the bin centres; np.interp alone
                # would CLAMP it to slot 0, which is exactly where it must not be pinned
                # since wake sits at or below the first bin. Hence the explicit
                # extrapolation off either end.
                wxs = pd.Series(wake_x).reindex(piv.index).dropna()
                wx, wxe = float(wxs.mean()), float(wxs.sem())
                xv = np.asarray(xmid.values, float)
                def _pos(v):
                    if v <= xv[0]:  return (v - xv[0])/(xv[1] - xv[0])
                    if v >= xv[-1]: return len(xv) - 1 + (v - xv[-1])/(xv[-1] - xv[-2])
                    return float(np.interp(v, xv, xs))
                px = _pos(wx)
                # Wake stays a LINE -- its LEVEL is the reference the panel exists to show,
                # and a lone marker read as one more data point rather than as the ceiling.
                # The vertical dotted rule adds the fact the line alone cannot carry: where
                # wake sits on THIS axis. Crowding is defined for wake and it is low, so the
                # rule lands at the left, and the two cross at wake. Reading the crossing
                # against the REM curve nearby is the matched-crowding comparison.
                ax.axhspan(wm - wse, wm + wse, color="#1a1a1a", alpha=.07, lw=0, zorder=2)
                ax.axhline(wm, color="#1a1a1a", lw=1.0, ls=(0, (5, 2)), zorder=3)
                ax.axvline(px, color="#1a1a1a", lw=.7, ls=(0, (1, 2)), zorder=2)
                ax.text(xs[-1], wm, "wake", fontsize=5.8, color="#1a1a1a",
                        va="bottom", ha="right", fontweight="bold")
                wk_stat["crowding"] = round(wx, 3)
    except Exception:
        pass
    swing = m.iloc[-1] - m.iloc[0]
    nsame = int((np.sign(cen.iloc[:, -1] - cen.iloc[:, 0]) == np.sign(swing)).sum())
    # labels built FROM the surviving columns, so locator and label counts cannot
    # disagree -- that mismatch is what made B raise and fall back to a placeholder
    ax.set_xticks(xs)
    ax.set_xticklabels([fmt.format(round(v/rnd)*rnd) for v in xmid.values],
                       fontsize=5.8)
    # zoom to the mean trend; two extreme animals must not set the scale
    rlo = float(np.nanpercentile(cen.values, 4)); rhi = float(np.nanpercentile(cen.values, 96))
    pad = .16*(rhi - rlo)
    ax.set_ylim(min(rlo, float((m - se).min()) - pad),
                max(rhi, float((m + se).max()) + pad))
    ax.margins(x=.06)
    ax.set_xlabel(xlab, fontsize=6.6)
    ax.set_ylabel(ylab, fontsize=6.6)
    _frame(ax)
    return dict(swing=float(swing), animals=f"{nsame}/{len(cen)}", wake=wk_stat)

def _strip_notes(ax, keep=()):
    """traj_panel/dose_panel leave faint grey captions inside the axes. They are
    unreadable at this size and sit on top of the data, so drop them."""
    for t in list(ax.texts):
        s_ = t.get_text()
        if s_ in keep: continue
        col = t.get_color()
        if isinstance(col, str) and col.lower() in ("#9a9a9a", "#8a9098", "#aaa", "grey", "gray"):
            t.remove()
        elif s_.startswith(("cosine to", "grand ", "mean ")):
            t.remove()

def _simplify_legend(ax, loc="upper right", ncol=1):
    """strip parenthesised numbers from inherited labels, keeping the condition name."""
    h, l = ax.get_legend_handles_labels()
    lg = ax.get_legend()
    if lg is not None: lg.remove()
    if not h: return
    lab = [re.sub(r"\s*\([^)]*\)", "", x).strip() for x in l]
    ax.legend(h, lab, fontsize=4.9, frameon=False, ncol=ncol, loc=loc,
              handlelength=1.1, labelspacing=.26, borderpad=.15, handletextpad=.5)
    _clear_legend(ax)

def _sig_stars(ax):
    """Replace paired_panel's "15/21 animals, p=0.008" caption with a bracket + stars.

    paired_panel writes that caption as a TEXT ARTIST above the axes, not via set_title,
    so an earlier attempt to strip it with ax.set_title() was a silent no-op -- check both.
    """
    p = None
    t = ax.get_title()
    m = re.search(r"p\s*=\s*([0-9.eE+-]+)", t or "")
    if m: p = float(m.group(1))
    ax.set_title("")
    for a in list(ax.texts):                       # the caption may be an artist instead
        s_ = a.get_text()
        if "animals" in s_ or re.search(r"p\s*=\s*[0-9.]", s_):
            mm = re.search(r"p\s*=\s*([0-9.eE+-]+)", s_)
            if mm and p is None: p = float(mm.group(1))
            a.remove()
    if p is None: return None
    star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."
    xt = list(ax.get_xticks()); x0, x1 = (xt[0], xt[-1]) if len(xt) >= 2 else (0, 1)
    y0, y1 = ax.get_ylim(); yr = y1 - y0
    yb = y1 - .06*yr
    ax.plot([x0, x0, x1, x1], [yb - .025*yr, yb, yb, yb - .025*yr],
            color="#1a1a1a", lw=.9, clip_on=False, zorder=9)
    ax.text((x0 + x1)/2, yb + .012*yr, star, ha="center", va="bottom",
            fontsize=8.5 if star != "n.s." else 6.0, fontweight="bold",
            color="#1a1a1a", zorder=9)
    ax.set_ylim(y0, y1 + .10*yr)
    return star

def _tidy(ax, xs=6.4, ys=6.0, ts=5.8):
    """dose_panel/paired_panel/traj_panel set their own type sizes, tuned for a 3-panel
    row. At 4 panels per row they overflow into the neighbour, so clamp them here."""
    ax.xaxis.label.set_size(xs); ax.yaxis.label.set_size(ys)
    ax.yaxis.labelpad = 1.5; ax.xaxis.labelpad = 1.5
    ax.tick_params(labelsize=ts, length=2, width=.6)
    for t in ax.get_xticklabels() + ax.get_yticklabels(): t.set_fontsize(ts)
    if ax.get_title(): ax.set_title(ax.get_title(), fontsize=6.4)

def _frame(ax):
    for s in ax.spines.values(): s.set_color("#c8ccd0"); s.set_linewidth(.7)
    ax.tick_params(labelsize=6, length=2, width=.6)

def _placeholder(ax, title, note, col):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("#fbfcfd")
    for s in ax.spines.values():
        s.set_color(col); s.set_linewidth(.8); s.set_linestyle((0, (3, 2)))
    ax.text(.5, .60, title, transform=ax.transAxes, ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=col, linespacing=1.35)
    ax.text(.5, .25, note, transform=ax.transAxes, ha="center", va="center",
            fontsize=5.2, color=GREY, style="italic", linespacing=1.3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

# ── shared per-neuron table: occupancy vs own ceiling, with E/I ────────────────────
def _neuron_table():
    """per_neuron_state + 2 s ceiling + E/I (FSI for cortex, Lozano CCG for brainstem).
    Same construction as rem_dprime.ipynb so the numbers match fig S23."""
    if "_NTAB" in globals(): return globals()["_NTAB"]
    CEIL = "maxfr_2000ms_p999"
    tab = pd.read_parquet(f"{REVx}/rem_ceiling/per_neuron_state.parquet")
    s = pd.read_csv(f"{REVx}/max_fr_lookup.csv")
    l = pd.read_csv(f"{REVx}/max_fr_lookup_long.csv")
    mx = s.merge(l.drop(columns=[c for c in ["n_spikes", "mean_fr"] if c in l.columns]),
                 on=["subject_expt_probe", "cluster_ids"], how="outer")
    D = tab.merge(mx[["subject_expt_probe", "cluster_ids", CEIL]],
                  on=["subject_expt_probe", "cluster_ids"], how="left")
    D = D.rename(columns={CEIL: "ceiling"})
    D = D[(D.ceiling > 1) & (D.baseline > 0.05)].copy()
    D["occ"] = 100*D.baseline/D.ceiling
    fsi = _json.load(open(f"{DISx}/data/processed/fsi_clusters.json"))
    FSI = {k: set(int(x) for x in v) for k, v in fsi.items()}
    LOZ = {}
    for f in [str(_REPO / "data" / "processed" / "ei_labels_ccg.parquet")]:
        # read_PARQUET: the path ends .parquet and pd.read_csv on it fails with
        # UnicodeDecodeError at byte 7 (the "PAR1" magic), which is what blanked
        # panels D and E on any cold kernel.
        _L = pd.read_parquet(f); _L = _L[_L.ei.isin(["excitatory", "inhibitory"])]
        LOZ.update({(r.sep, int(r.source)): ("inh" if r.ei == "inhibitory" else "exc")
                    for r in _L.itertuples()})
    import sys as _s; _s.path.insert(0, f"{MAN}/revision")
    from regions import CORTEX_SET as CX, BRAINSTEM_SET as BS
    def _ei(sep, cid, reg):
        if reg in CX: return "inh" if int(cid) in FSI.get(sep, set()) else "exc"
        return LOZ.get((sep, int(cid)))
    D["ei"] = [_ei(a, b, c) for a, b, c in
               zip(D.subject_expt_probe, D.cluster_ids, D.region_base)]
    D["tier"] = np.where(D.region_base.isin(CX), "cortex",
                         np.where(D.region_base.isin(BS), "brainstem", "other"))
    globals()["_NTAB"] = D
    return D

# ── D: headroom as the ceiling ladder (the d′ composite's panel A style) ─────────
# Every typed neuron ranked by its OWN demonstrated ceiling, with W / N / R pre-stimulus
# rates against it. The argument is the GAP between the REM trace and the filled ceiling.
# No E/I split here: the split is fig S23A's job, and two half-width sub-axes with their
# own titles crowded the row without changing the message.
def panel_D(ax):
    L = _neuron_table()
    piv = (L.pivot_table(index=["subject_expt_probe", "cluster_ids"],
                         columns="state", values="occ").reset_index())
    cei = (L.groupby(["subject_expt_probe", "cluster_ids"], as_index=False).ceiling.first())
    piv = piv.merge(cei, on=["subject_expt_probe", "cluster_ids"])
    Ls = piv.dropna(subset=["W", "N", "R", "ceiling"]).sort_values("ceiling").reset_index(drop=True)
    x = np.arange(len(Ls)); win = max(5, len(Ls)//40)
    ax.fill_between(x, 0, Ls.ceiling, color="#e9edf1", lw=0,
                    label="demonstrated ceiling")
    ax.plot(x, Ls.ceiling, color="#9aa7b4", lw=.7)
    for st, col, lab in (("W", "#1a1a1a", "wake"), ("N", NRC, "NREM"), ("R", REC, "REM")):
        v = (Ls.ceiling*Ls[st]/100).values
        sm = pd.Series(v).rolling(win, center=True, min_periods=max(1, win//8)).mean()
        ax.plot(x, sm.values, color=col, lw=1.2, label=lab)
    ax.set_xlim(0, len(Ls)); ax.set_ylim(0, float(np.percentile(Ls.ceiling, 99)))
    ax.set_xlabel("neuron, ranked by its own ceiling", fontsize=6.4)
    ax.set_ylabel("firing rate (Hz)", fontsize=6.4)
    ax.legend(fontsize=6.4, frameon=False, loc="upper left", handlelength=1.4,
              labelspacing=.34, borderpad=.2, handletextpad=.6)
    _frame(ax)
    return dict(n=int(len(Ls)), rempct=round(float(Ls.R.median()), 1),
                wpct=round(float(Ls.W.median()), 1))

# ── E: preferential inhibitory recruitment is not the explanation ────────────────
# ONE claim, pooled: if reduced brainstem responsiveness in REM were caused by inhibitory
# neurons being driven harder, the inhibitory distribution would sit to the RIGHT of the
# excitatory one. It sits to the left. Per-nucleus breakdown is fig S24 -- the main figure
# only needs the summary, and 12 labelled rows were unreadable at this size.
def panel_E(ax):
    from scipy.stats import mannwhitneyu, gaussian_kde
    D = _neuron_table()
    bs = D[(D.tier == "brainstem") & D.ei.notna() & D.state.isin(["W", "R"])]
    n = (bs.groupby(["subject_expt_probe", "cluster_ids", "ei", "state"],
                    as_index=False).baseline.mean())
    p = n.pivot_table(index=["subject_expt_probe", "cluster_ids", "ei"],
                      columns="state", values="baseline").dropna().reset_index()
    p = p[(p.W > .05) & (p.R > .05)].copy()
    p["lr"] = np.log2(p.R/p.W)
    LO, HI = -3.2, 3.2
    xs = np.linspace(LO, HI, 320)
    out = {}
    for ei, col, sgn, nm in (("exc", EXC_C, +1, "excitatory"),
                             ("inh", INH_C, -1, "inhibitory")):
        v = p.loc[p.ei == ei, "lr"].dropna().values
        v = v[(v > LO) & (v < HI)]
        if len(v) < 20: continue
        d = gaussian_kde(v, bw_method=.30)(xs); d /= d.max()
        ax.fill_between(xs, 0, sgn*d, color=col, alpha=.88, lw=0, zorder=3)
        ax.plot(xs, sgn*d, color="white", lw=.7, zorder=4)
        med = float(np.median(v)); out[ei] = (round(med, 3), int(len(v)))
        ax.plot([med]*2, [0, sgn*.95], color=INK, lw=1.3, zorder=6)
        ax.text(med + .12, sgn*.60, f"{med:+.2f}", fontsize=6.0, color=INK,
                fontweight="bold", ha="left", va="center", zorder=7)
        ax.text(LO + .12, sgn*.86, nm, fontsize=5.8, color=col,
                fontweight="bold", ha="left",
                va="center", zorder=7)
    ax.axvline(0, color="#5a6570", lw=1.0, ls=(0, (3, 2)), zorder=5)
    ax.text(0, 1.10, "wake", fontsize=5.2, color="#5a6570",
            ha="center", va="bottom")
    pe = p.loc[p.ei == "exc", "lr"]; pi = p.loc[p.ei == "inh", "lr"]
    p_more = mannwhitneyu(pi, pe, alternative="greater").pvalue
    p_less = mannwhitneyu(pe, pi, alternative="greater").pvalue
    ax.set_xlim(LO, HI); ax.set_ylim(-1.18, 1.18); ax.set_yticks([])
    ax.set_xlabel("pre-stimulus firing,  log$_2$(REM / wake)", fontsize=6.6)
    ax.text(.985, .975, "BRAINSTEM", transform=ax.transAxes, ha="right", va="top",
            fontsize=6.2, fontweight="bold", color=REC)
    ax.text(.985, .885, f"p={p_less:.0e}", transform=ax.transAxes, ha="right",
            va="top", fontsize=5.6, color=INK, fontweight="bold")
    _frame(ax)
    out["p_less"] = float(p_less); out["p_more"] = float(p_more)
    return out


def _load_G_tier(path):
    """load_G, but scored on a different cosine product (same grid, same processing)."""
    # swap the source only. _cos_table reassigns COSCOLS/COSTIME on every call, and
    # blanking them here is what raised KeyError: 'Column not found: None'.
    keep = SRC["cos_wake"]
    try:
        SRC["cos_wake"] = path
        return load_G()
    finally:
        SRC["cos_wake"] = keep



# ══ the figure ═══════════════════════════════════
ensure_perneuron(); ensure_raw()

# Build BOTH films before drawing anything. The colour cap has to be computed across the
# two stimuli, which cannot be done one block at a time.
_FILMS = {}
for _L, _stim, _lab, _act in BLOCKS:
    _t0 = _t3.time()
    _FILMS[_stim] = _film_build(_stim, _ADIR3 + _act)
    print(f"film data ({_stim}) built in {_t3.time() - _t0:.0f}s")

_SHARED_CAP = {}
for _g, _n in FILM_GROUPS:
    _SHARED_CAP[_g] = max(_FILMS[s][1][_g] for _, s, _, _ in BLOCKS)
print("shared film caps across " + "+".join(s for _, s, _, _ in BLOCKS) + ": "
      + "  ".join(f"{k} {v:.2f}" for k, v in _SHARED_CAP.items()))

# ══ no-OFF dropped from the DRAWING, and the OFF-onset lines ═════════════════════════════
# Ported from fig 5 v7 (mechanism_figure.ipynb) so the main figure and this supplement show
# the same rows. BOTH changes are draw-time only.
#
# no-OFF IS NOT REMOVED FROM THE BUILD, AND MUST NOT BE. In _active_now() every NREM row is
# baselined on the no-OFF trials' pre-stimulus level (ref = "wake" if s == "wake" else
# "noOFF"), and the area list is [a for a in base["AR"] if (a, "noOFF") in TC]. Drop it from
# the data and every remaining row loses its reference and the map loses its areas. The two
# films above are therefore built with the FULL row set, _SHARED_CAP is taken from those
# full-row caps, and only FILM_GROUPS / FILM_ROWS -- which panel_film_click reads at DRAW
# time -- are reduced here. Keeping the cap also keeps this figure on fig 5's scale, which
# caps the same way; recomputing it over the three OFF strata alone would lower it and
# brighten all three, so identical recruitment would render differently in the two figures.
DRAW_NO_OFF      = False
ONSET_LINE_ROWS  = ("w50_130", "w130_200")
ONSET_LINE_LABEL = True

# Median OFF onset per stratum, PER BLOCK -- the two stimuli have near-opposite OFF-onset
# distributions, so one number for both would be wrong. `onmed` is each trial's median
# first_off_onset_ms across its regions, the SAME quantity the stratum rule bins on, so the
# line is inside its window by construction. _film_build already populated _FILM_CACHE for
# each stimulus, so this reads the strata table rather than rebuilding anything.
_ONSET_MED = {}
for _L, _stim, _lab, _act in BLOCKS:
    _gN = globals()["_FILM_CACHE"][("active_now", _stim)]["g"]
    _ONSET_MED[_stim] = {}
    for _k in ONSET_LINE_ROWS:
        _d = _gN.loc[_gN.st == _k, "onmed"].dropna()
        if len(_d):
            _ONSET_MED[_stim][_k] = (float(_d.median()), int(len(_d)))
    print(f"median OFF onset, {_stim}: "
          + "  ".join(f"{k} {v:.0f} ms (n={n} trials)"
                      for k, (v, n) in _ONSET_MED[_stim].items()))

# panel_film_click walks FILM_GROUPS and slices FILM_ROWS[i0:i0+n], i0 += n -- the group
# sizes ARE the row partition, so both have to shrink together. Derived from the original
# grouping rather than hardcoding "NREM loses one", so it stays correct wherever the row
# sits: here the groups run wake / NREM / REM, in fig 5 they run NREM / REM / wake.
if not DRAW_NO_OFF:
    _GRP_DRAW, _ROW_DRAW, _i0 = [], [], 0
    for _g, _n in FILM_GROUPS:
        _ks = FILM_ROWS[_i0:_i0 + _n]; _i0 += _n
        _kept = [r for r in _ks if r[0] != "noOFF"]
        _GRP_DRAW.append((_g, len(_kept))); _ROW_DRAW += _kept
    if (sum(n for _, n in _GRP_DRAW) != len(_ROW_DRAW)
            or len(_ROW_DRAW) != len(FILM_ROWS) - 1):
        raise RuntimeError(f"row bookkeeping does not balance: {_GRP_DRAW} vs {_ROW_DRAW}")
    FILM_GROUPS, FILM_ROWS = _GRP_DRAW, _ROW_DRAW
    print(f"film rows drawn: {[k for k, _ in FILM_ROWS]}   groups {FILM_GROUPS}")

# _film_panel returns only the colour norm, so there is no handle on the brains it drew and
# the OFF-onset line would have nowhere to anchor. It creates axes row-major (for r in rows:
# for c in ts) and fig.axes preserves creation order, so diffing the axes list before and
# after recovers the grid -- the same before/after diff panel_film_click already uses to
# resize its labels. Raises on a count mismatch rather than mis-assigning rows.
_real_film_panel, _FILM_AX = _film_panel, {}


def _film_panel_capture(fig, spec, D, cmap, *a, **k):
    _before = {id(ax) for ax in fig.axes}
    out = _real_film_panel(fig, spec, D, cmap, *a, **k)
    _new = [ax for ax in fig.axes if id(ax) not in _before]
    _rows, _ts = k.get("rows") or [], k.get("ts") or []
    if _rows and _ts:
        if len(_new) != len(_rows) * len(_ts):
            raise RuntimeError(f"_film_panel made {len(_new)} axes, expected "
                               f"{len(_rows)}x{len(_ts)} -- row capture would mis-assign")
        for _r, (_sk, _sl) in enumerate(_rows):
            _FILM_AX[_sk] = _new[_r * len(_ts):(_r + 1) * len(_ts)]
    return out


_film_panel = _film_panel_capture


def _draw_onset_lines(fig, stim):
    """Dashed vertical line at the stratum's median OFF onset, early- and late-OFF rows.

    The strata are DEFINED by OFF onset, but the film gives no cue where inside that window
    the OFF actually arrived, so a reader cannot see whether recruitment stops at the OFF or
    merely later. Placed by a linear fit of frame time -> axes centre in FIGURE coordinates
    (the frames are evenly spaced, 30-160 ms), so it extrapolates honestly instead of
    clamping to the last frame; if it lands outside the film it is SKIPPED and printed, not
    pinned to the edge.
    """
    _tsf = np.asarray(FILM_TS, float)
    for _k in ONSET_LINE_ROWS:
        _mv, _axs = _ONSET_MED.get(stim, {}).get(_k), _FILM_AX.get(_k)
        if _mv is None or not _axs:
            print(f"  !! {stim} {_k}: no row or no median onset -- line not drawn")
            continue
        _t = _mv[0]
        _pos = [ax.get_position() for ax in _axs]
        _m, _b = np.polyfit(_tsf, np.array([(q.x0 + q.x1) / 2 for q in _pos]), 1)
        _x = _m * _t + _b
        if not (_pos[0].x0 <= _x <= _pos[-1].x1):
            print(f"  !! {stim} {_k}: median onset {_t:.0f} ms is outside the "
                  f"{FILM_TS[0]}-{FILM_TS[-1]} ms frames -- line not drawn")
            continue
        _y0, _y1 = min(q.y0 for q in _pos), max(q.y1 for q in _pos)
        _ln = Line2D([_x, _x], [_y0, _y1], color=FILM_COL[_k], lw=1.0, ls=(0, (2.4, 1.8)),
                     zorder=9, solid_capstyle="butt")
        _ln.set_transform(fig.transFigure)
        fig.add_artist(_ln)
        if ONSET_LINE_LABEL:
            fig.text(_x, _y1 + .0012, f"{_t:.0f}", ha="center", va="bottom", fontsize=4.6,
                     fontweight="bold", color=FILM_COL[_k], zorder=10,
                     bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=.80))

CM = 1 / 2.54
fig = plt.figure(figsize=(17.8 * CM, 38.5 * CM), dpi=400)
# Two blocks, each a heatmap row over a film row, with a gap row between them so the two
# modalities read as separate statements rather than one four-row figure.
#
# hspace is FAR tighter than fig 5's .47, and deliberately. fig 5 has three internal
# gaps; this has four plus an explicit gap row, and at .47 roughly a third of the page
# was white. The content of each row is unchanged -- fig5_panelA_pub draws its heatmaps
# and ridges to its own proportions inside whatever spec it is given, and _tighten_ridges
# pulls the ridge strip up against the heatmaps, so a shorter row loses slack, not data.
#
# `top` leaves room for block A's colour-bar TITLE, which _shrink_cbar places above the
# bar and outside the gridspec: at top=.972 it was clipped by the figure edge.
# The gap row is now only visual separation: B's colour bar is dropped (see below), so
# nothing has to fit between the blocks.
gs = fig.add_gridspec(5, 12, height_ratios=[4.50, 3.40, 0.30, 4.50, 3.40],
                      hspace=.14, wspace=3.3, left=.165, right=.988, top=.948, bottom=.018)
fig.add_subplot(gs[2, :]).axis("off")          # the gap

RES = {}
_ROWS = {"A": (0, 1), "B": (3, 4)}
for _L, _stim, _lab, _act in BLOCKS:
    _rH, _rF = _ROWS[_L]

    _ntex = len(fig.texts)
    _pa_fig, _pa = fig5_panelA_pub(
        fig=fig, subplot_spec=gs[_rH, 0:11], order="crowding", stimulus=_stim,
        norm="wake_peak", CMAX=0.85, xmax_ms=400, seed=0,
        letter=None, tier_counts=False, heat_xlabels=False)
    _redraw_ridges(fig, _pa, xmax=400)

    # ONE COLOUR BAR FOR THE WHOLE FIGURE, on block A.
    #
    # Both blocks are drawn with the same norm ("wake_peak") and the same CMAX, so B's
    # bar carries no information A's does not. It also cannot fit: fig5_panelA_pub puts
    # the bar and its title ABOVE the heatmaps, outside the gridspec, at
    # _p0.y1 + 0.465*_HR + 0.008 -- about 0.10 figure fractions with these row ratios.
    # Reserving that between the blocks would cost a third of a block of blank page, and
    # at any smaller gap B's title lands on block A's film. Dropping the duplicate costs
    # nothing and removes the collision at its source.
    if _L == BLOCKS[0][0]:
        _shrink_cbar(fig, _pa)
    else:
        try:
            _pa["cbar"].ax.remove()
        except Exception:
            pass
        for _tx in list(fig.texts[_ntex:]):
            if "firing rate" in _tx.get_text():
                _tx.remove()
    _tighten_ridges(fig, _pa)

    # panel_film_click reads its data out of globals(); point it at this stimulus, with
    # the SHARED cap substituted for the per-stimulus one it was built with.
    _D, _cap, _meta = _FILMS[_stim]
    globals()["_FILM_CLICK"] = (_D, dict(_SHARED_CAP), _meta)
    globals()["_STIM3"] = _stim
    _FILM_AX.clear()
    RES[_stim] = panel_film_click(fig, gs[_rF, 0:11], letter=None)
    _draw_onset_lines(fig, _stim)

    # NO FILM LIFT. An earlier version shifted the film axes up to close the gap the
    # ridge tightening leaves. That moves only the AXES: panel_film_click draws the TIME
    # arrow and the frame-time labels as FIGURE-level artists, which stayed where they
    # were, so the first brain row climbed into them. The gap is closed with row ratios
    # instead, which move axes and furniture together.
    _lift = 0.0

    # Block letter and the stimulus it shows, side by side at the top left. The name
    # sits NEXT TO the letter rather than rotated in the gutter: a reader looking at a
    # row of brains halfway down the block should not have to hunt the margin to learn
    # which stimulus it is.
    _p = _pa["heat"].get_position()
    fig.text(0.012, _p.y1 + .013, _L, fontsize=17, fontweight="bold",
             va="top", ha="left", color="#111")
    fig.text(0.040, _p.y1 + .010, _lab, fontsize=13, fontweight="bold",
             va="top", ha="left", color="#333")
    # and again, quietly, alongside the film block, so each half is self-labelling
    _fb = gs[_rF, 0:11].get_position(fig)
    fig.text(0.040, (_fb.y0 + _fb.y1) / 2 + _lift, _lab, rotation=90, fontsize=9,
             fontweight="bold", va="center", ha="center", color="#8a9098")

# OVERLAP CHECK. _panelC_orderings ships check_text_overlaps(); the fig 5 harvest
# dropped it as unreachable, which was a mistake -- every layout pass since has found
# collisions by eye, two rounds late. Run it on the finished figure and PRINT what it
# finds. It reports only; it never moves anything.
fig.canvas.draw()
try:
    _ov = check_text_overlaps(fig, pad=1.0, verbose=False)
    print(f"\noverlap check: {len(_ov)} colliding text pair(s)" if _ov
          else "\noverlap check: clean")
    for _o in (_ov or [])[:25]:
        print(f"   {_o}")
except Exception as _e:
    print(f"\noverlap check FAILED: {type(_e).__name__}: {_e}")

for _ext in ("png", "pdf"):
    _p = FIG_DIR / ("figS23_modality_mechanism." + _ext)
    fig.savefig(_p, dpi=400, bbox_inches="tight", facecolor="white")
    print(f"wrote {_p}")
plt.close(fig)

print("\nshared caps: " + "  ".join(f"{k} {v:.2f}" for k, v in _SHARED_CAP.items()))
for _k, _v in RES.items():
    print(f"  {_k}: {_v}")
