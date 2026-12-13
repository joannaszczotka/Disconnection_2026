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
            if (cand / "code" / "config.py").is_file():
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

# Current tree, artifact-aware -- the same resolution fig5_mechanism.py uses. An earlier
# version read a pre-fix copy out of data/archive/ so it could join on trial_time against
# the pre-fix responder timecourse; nothing here does that join any more (OT is read only
# by _SRC_PERCOLATION, which has no caller), and the archive path made a clone fail on the
# assert below.
OT = str(_cfg.R_STATS / "off_lmm" / "inputs" / "off_truncation_aligned" / "per_trial.csv")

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
# koff counts REGIONS with an OFF, not probe x region rows. Detection runs on a
# probe's POOLED population, so every region on that probe carries the same flag;
# summing rows weighted a trial by how broadly its probes happened to sample and
# pushed cvg above 1.0 (max 1.67) while it was still gated against 0.6 as if it
# were a fraction. Regions over regions, one vote per region. Same fix as
# fig5_mechanism.py (62f6837); this rule is meant to match it.
_koff = (Nt[Nt.has_truncating_off.astype(bool)]
         .groupby(["sess","stimulus","trial_time"]).region.nunique()
         .rename("koff").reset_index())
g = (Nt.groupby(["sess","stimulus","trial_time"])
       .agg(ns=("region","nunique"),
            onmed=("first_off_onset_ms","median")).reset_index())
g = g.merge(_koff, on=["sess","stimulus","trial_time"],
            how="left").fillna({"koff": 0})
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
_PSTHS = os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3") + "/disco-per-cl/psths"
_PCV14 = "population_classes_v14_200ms_per_trial_early100ms/per_trial.csv"
PT_FRESH  = f"{_PSTHS}/{_PCV14}"
PT_PREFIX = f"{_PSTHS}/psths_beforestimtimescorr/{_PCV14}"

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
