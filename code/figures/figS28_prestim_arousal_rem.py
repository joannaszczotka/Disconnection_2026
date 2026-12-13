"""
Fig S28 - pre-stimulus firing on REM arousal trials.

Four panels, asking whether the trials that wake the animal out of REM were already
different before the stimulus arrived:

    A  left, arousal probability by modality with arousal and trial counts; right,
       pooled cortical pre-stimulus firing on arousal (red) against maintained-sleep
       (blue) trials. Points are trial-by-area observations, bars are medians.
    B  the same comparison per cortical area, ordered by effect size. Grey panels are
       areas with too few arousal trials to test.
    C  percentage change in firing by area and modality; grey cells, insufficient trials
    D  paired animal-level rates for cortical, thalamic and brainstem populations; thin
       lines are animals, thick lines medians

THE UNIT IS A UNIQUE STIMULUS, NOT A PROBE. pre_pop is averaged across probes within
(animal, trial_time, region) before anything else, so an animal with six probes in a
region contributes one value per stimulus rather than six. Without that collapse the
animals with the most probes would carry the comparison.

Panel A's arousal RATES are counted from the per-session scoring files rather than from
any cache, because the denominator is every REM stimulus delivered, including those on
probes that contribute no units to the firing-rate panels. That is the honest
denominator for "which stimuli wake from REM". Those files are artifact-invariant, so
they ship under data/processed/scoring/ and this script needs no data-root mount.

Harvested 2026-10-31 from notebooks/revision_reply/03_arousal/
rem_occlusion_arousal_from_r.ipynb, cells 1, 9, 11 and 13. Changes on the way in: paths
through config, the arousal-rate table turned into a function instead of a cell that
also drew its own throwaway figure, and the composite saved rather than shown. Cell 15
(a later standalone of panel D) is NOT used: cell 13 already draws D, and keeping two
versions of one panel is how they drift.

Inputs:
  <revision>/rebuttal_cache/arousal_from_r_trials.parquet   NO PRODUCER - see code/qc/
                                                            audit_data_provenance.py
  data/processed/scoring/discoflow-day{1,2}/ANPIX*/ephys_stimulus_times.csv
  data/processed/scoring/discoflow-day{1,2}/ANPIX*/sscoring.csv

Outputs:
  figures/<artifact>/figS28_prestim_arousal_rem.{png,pdf}
"""
import glob
import os
import sys as _sys
from pathlib import Path as _P

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu, ttest_1samp, wilcoxon, chi2_contingency

_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import config as _cfg

# Per-session scoring, shipped with the data release. Artifact-INVARIANT (the mask edits
# only post-stimulus bins), so it lives under SHARED_PROCESSED rather than the masked tree.
_SCORING = _cfg.SHARED_PROCESSED / "scoring"
from config import FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ── statistics come from the R mixed models, not from this file ───────────────
# Until 2026-11-02 every marker on this figure came from scipy.stats.mannwhitneyu
# computed here: ten tests for panel B, up to thirty for panel C, three for panel D and
# one for panel A, none corrected and none respecting that trials nest within probes
# within animals. The fits now live in code/analysis/14_arousal_prestim_lmm.R:
#     log2(pre-stimulus rate) ~ outcome + (outcome | animal) + (1 | sep)
# with the richest non-singular structure per cell and BH-FDR within each panel's
# family. Panel A LEFT needs no model here: arousal probability by modality within REM
# is Table S2 panel B, a binomial GLMM with FDR.
_AP_STATS = _P(_cfg.R_STATS) / "arousal_prestim" / "arousal_prestim_contrasts.csv"
if not _AP_STATS.exists():
    raise SystemExit(f"missing {_AP_STATS}\n  fit it first:\n"
                     "    python code/preprocessing/stage_arousal_prestim_for_r.py\n"
                     "    Rscript code/analysis/14_arousal_prestim_lmm.R")
_AP = pd.read_csv(_AP_STATS)


def ap_q(panel, region, stim="ALL"):
    """BH-FDR q for one contrast, or nan where the model could not estimate it."""
    r = _AP[(_AP.panel == panel) & (_AP.region == region) & (_AP.stim == stim)]
    return float(r.iloc[0].q_fdr) if len(r) else float("nan")


def stars(q):
    """House convention, as in figS19 and figS27: a MARKER, never a number."""
    if not np.isfinite(q):
        return ""
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""

STIM_C = {"flash": "#E6A817", "click": "#3a7ebf", "puff": "#c44e52"}
TRIALS = _cfg.SHARED_REVISION_OUT / "rebuttal_cache" / "arousal_from_r_trials.parquet"


def arousal_rate_table():
    """P(arousal from REM) per modality, counted from the raw per-session scoring.

    One row per delivered REM stimulus: the state at onset and whether it woke the
    animal. Sessions missing either file, or either column, are skipped rather than
    guessed at.
    """
    rows = []
    for e in ("discoflow-day1", "discoflow-day2"):
        for d in sorted(glob.glob(str(_SCORING / e / "ANPIX*"))):
            stp, scp = f"{d}/ephys_stimulus_times.csv", f"{d}/sscoring.csv"
            if not (os.path.exists(stp) and os.path.exists(scp)):
                continue
            st, sc = pd.read_csv(stp), pd.read_csv(scp)
            if "stimulus" not in st or "state" not in sc or "arousal" not in sc:
                continue
            n = min(len(st), len(sc))
            df = pd.DataFrame({
                "stim": st.stimulus.values[:n],
                "state": sc.state.astype(str).str.strip().values[:n],
                "ar": sc.arousal.astype(str).str.strip().values[:n] == "Y"})
            rows.append(df[(df.state == "R") & (df.stim.isin(["flash", "click", "puff"]))])
    if not rows:
        raise SystemExit(f"no scoring files under {_SCORING}; the data release ships them "
                         f"under data/processed/scoring/")
    Rw = pd.concat(rows)
    t = Rw.groupby("stim").ar.agg(aroused="sum", total="count")
    t["rate"] = 100 * t.aroused / t.total
    chi, p, _, _ = chi2_contingency(pd.crosstab(Rw.stim, Rw.ar))
    return t.loc[["flash", "click", "puff"]], p

mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
 "font.size":9,"axes.linewidth":0.8,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white","figure.dpi":120})
STAY,AROUSE,ACC="#3B6FB6","#D1495B","#C7382D"
pop = pd.read_parquet(TRIALS)
for c in ["sep","region","stim","state"]: pop[c]=pop[c].astype(str)
pop["animal"]=pop.sep.str.split("_discoflow").str[0]

# collapse to ONE value per unique stimulus per area (animal x trial_time), averaging across probes
EV=pop.groupby(["animal","trial_time","region","state"],observed=True).pre_pop.mean().reset_index()

# cortical areas = your region_base labels, verbatim (primary sensory flagged for the mechanistic contrast)
CTX=["VISp","VISl","VISam","VISa","VISpm","SSp","MOp","MOs","ACA","RSP"]
PRIMARY={"VISp","SSp","MOp"}
info={}
for reg in CTX:
    g=EV[EV.region==reg]; A=g[g.state=="R"].pre_pop; B=g[g.state=="Arousal from R"].pre_pop
    if len(B)<5: continue
    pct=100*(B.median()-A.median())/A.median() if A.median() else 0
    info[reg]=dict(A=A,B=B,pct=pct,p=mannwhitneyu(A,B).pvalue,nA=len(A),nB=len(B))
order=sorted(info,key=lambda r:info[r]["pct"])
print("unique-stimulus counts per area (stayed / aroused):")
for r in order: print(f"  {r:6s}: {info[r]['nA']:4d} / {info[r]['nB']:3d}")

tab, CHI_P = arousal_rate_table()
print(tab.round(2).to_string()); print(f"chi-square p={CHI_P:.3g}")

from scipy.stats import mannwhitneyu
DOT=18  # identical dot size for stayed AND aroused
rng=np.random.RandomState(0)
def dots(ax,A,B,ymax=None):
    for xi,(v,col,al) in enumerate([(np.clip(A,0,None),STAY,.28),(np.clip(B,0,None),AROUSE,.9)]):
        x=xi+(rng.rand(len(v))-0.5)*0.5
        ax.scatter(x,v,s=DOT,color=col,alpha=al,edgecolors=("none" if xi==0 else "w"),linewidths=.4,zorder=(2 if xi==0 else 4))
        ax.plot([xi-.34,xi+.34],[np.median(v)]*2,color="k",lw=2,zorder=5)
    ax.set_xlim(-.6,1.6)
    hi=ymax if ymax else np.nanpercentile(np.concatenate([A,B]),97); ax.set_ylim(-.05*hi,hi*1.12)

fig=plt.figure(figsize=(12,15))
outer=fig.add_gridspec(3,1,height_ratios=[0.9,1.7,1.45],hspace=0.34,left=0.08,right=0.95,top=0.97,bottom=0.045)

def blabel(ax,letter,text,dy=0.006):
    """Letter sits at the labelled axis's own left edge — a fixed x put C and D on top of
    each other once the bottom row held two panels."""
    p=ax.get_position()
    xl=max(0.012,p.x0-0.052); xt=max(0.052,p.x0-0.012)
    fig.text(xl,p.y1+dy,letter,fontsize=15,fontweight="bold",va="bottom",ha="left")
    if text: fig.text(xt,p.y1+dy,text,fontsize=12,fontweight="bold",va="bottom",ha="left")

# ===== TOP: modality bias  +  pooled cortex =====
top=outer[0].subgridspec(1,2,width_ratios=[1,1.5],wspace=0.34)
ordS=["flash","click","puff"]
axm=fig.add_subplot(top[0,0])
axm.bar(range(3),tab.loc[ordS,"rate"],color=[STIM_C[s] for s in ordS],width=0.62,edgecolor="w")
for i,s in enumerate(ordS):
    axm.text(i,tab.loc[s,"rate"]+0.15,f"{tab.loc[s,'rate']:.1f}%\n{int(tab.loc[s,'aroused'])}/{int(tab.loc[s,'total'])}",ha="center",va="bottom",fontsize=8.5)
axm.set_xticks(range(3)); axm.set_xticklabels(ordS); axm.set_ylabel("P(arousal from REM) [%]")
axm.set_ylim(0,tab.rate.max()*1.4); axm.set_title("Which stimuli wake from REM?",fontsize=10.5,fontweight="bold")
for sp in ("top","right"): axm.spines[sp].set_visible(False)

axp=fig.add_subplot(top[0,1])
# pooled cortex = the aggregate of the per-area panels (per trial×area), so n = Σ split n
ctx=EV[EV.region.isin(CTX)]
A=ctx[ctx.state=="R"].pre_pop.values; B=ctx[ctx.state=="Arousal from R"].pre_pop.values
dots(axp,A,B,ymax=np.nanpercentile(np.concatenate([A,B]),98))
axp.set_xticks([0,1]); axp.set_xticklabels([f"stayed asleep\nn={len(A)} (trial×area)",f"aroused\nn={len(B)}"])
axp.set_ylabel("pre-stim cortical firing (Hz)")
# pooled cortex: the LMM contrast, not a Mann-Whitney over trial x area observations
# treated as independent (which is what produced the published p = 2e-08).
_qc = ap_q("D", "cortex")
axp.set_title(f"Pooled cortex   {100*(np.median(B)-np.median(A))/np.median(A):+.0f}%   "
              + stars(_qc), fontsize=10.5, fontweight="bold")

# ===== MIDDLE: per cortical area (2x5) =====
mid=outer[1].subgridspec(2,5,wspace=0.42,hspace=0.62)
first_mid=None
for k,reg in enumerate(order):
    ax=fig.add_subplot(mid[k//5,k%5]); d=info[reg]; prim=reg in PRIMARY
    if k==0: first_mid=ax
    dots(ax,d["A"].values,d["B"].values)
    ax.set_xticks([0,1]); ax.set_xticklabels([f"n={d['nA']}",f"n={d['nB']}"],fontsize=7.5)
    star = stars(ap_q("B", reg))                     # BH-FDR across the 10 areas
    ax.set_title(f"{reg}   {d['pct']:+.0f}% {star}",fontsize=8.7,color=("#7a7a7a" if prim else "#111"),fontweight=("normal" if prim else "bold"))
    if k%5==0: ax.set_ylabel("pre-stim FR (Hz)",fontsize=8)

# ===== BOTTOM: per cortex x stimulus heatmap (narrower + taller so cells breathe) =====
bot=outer[2].subgridspec(1,3,width_ratios=[0.52,0.026,0.40],wspace=0.30)
axh=fig.add_subplot(bot[0,0]); cax=fig.add_subplot(bot[0,1]); axs=fig.add_subplot(bot[0,2])
e2=pop[pop.region.isin(CTX)].groupby(["animal","trial_time","region","stim","state"],observed=True).pre_pop.mean().reset_index()
M=np.full((len(order),3),np.nan); Pm=np.ones((len(order),3)); Nm=np.zeros((len(order),3))
for i,reg in enumerate(order):
    for j,s in enumerate(ordS):
        g=e2[(e2.region==reg)&(e2.stim==s)]; a=g[g.state=="R"].pre_pop; b=g[g.state=="Arousal from R"].pre_pop
        Nm[i,j]=len(b)
        if len(b)>=4 and a.median()>0:
            M[i,j]=100*(b.median()-a.median())/a.median(); Pm[i,j]=mannwhitneyu(a,b).pvalue
im=axh.imshow(M,cmap="RdBu_r",vmin=-80,vmax=80,aspect="auto")
axh.set_xticks(range(3)); axh.set_xticklabels(ordS,fontsize=10)
axh.set_yticks(range(len(order))); axh.set_yticklabels(order,fontsize=10)
for tl,reg in zip(axh.get_yticklabels(),order):
    tl.set_color("#7a7a7a" if reg in PRIMARY else "#111"); tl.set_fontweight("normal" if reg in PRIMARY else "bold")
axh.set_xticks(np.arange(-.5,3,1),minor=True); axh.set_yticks(np.arange(-.5,len(order),1),minor=True)
axh.grid(which="minor",color="white",lw=1.6); axh.tick_params(which="minor",length=0); axh.tick_params(length=0)
for i in range(len(order)):
    for j in range(3):
        if np.isnan(M[i,j]):
            axh.text(j,i,f"n={int(Nm[i,j])}\n(low)",ha="center",va="center",fontsize=7,color="#999")
        else:
            st = stars(ap_q("C", order[i], ordS[j]))     # FDR across the grid
            axh.text(j,i,f"{M[i,j]:+.0f}%{st}\nn={int(Nm[i,j])}",ha="center",va="center",fontsize=8,color=("white" if abs(M[i,j])>48 else "#111"),fontweight=("bold" if st else "normal"))
pr_idx=[i for i,reg in enumerate(order) if reg in PRIMARY]
if pr_idx: axh.axhline(min(pr_idx)-0.5,color="#111",lw=1.4)
cb=fig.colorbar(im,cax=cax)
cb.set_label("% change  (blue = lower on breakthrough)",fontsize=9,labelpad=8)
cb.ax.yaxis.set_label_position("left"); cb.ax.yaxis.label.set_va("center")
cb.ax.tick_params(labelsize=8)

# ===== BOTTOM RIGHT: does it hold outside cortex? =====
# Unit is one value per (animal, trial_time): rows are region x trial, so a single arousal
# contributes a row per recorded region. Thalamus is derived from the Allen hierarchy, never
# hand-listed, and AT is excluded outright (regions.EXCLUDE_REGIONS_ALWAYS).
import sys as _sys
# (code/ is already on sys.path from the bootstrap at the top of this file)
import regions as _R
try:
    from brainglobe_atlasapi import BrainGlobeAtlas as _BGA
except ImportError:
    from bg_atlasapi import BrainGlobeAtlas as _BGA
_atlas=_BGA("allen_mouse_25um")
_OUT=getattr(_R,"EXCLUDE_REGIONS_ALWAYS",set()); _HAB={"MH","LH"}
def _under(a,par):
    try:    return par in _atlas.get_structure_ancestors(str(a))
    except Exception: return False
def _fam(r):
    r=str(r)
    if r in _OUT: return None
    if r in _R.CORTEX_SET: return "cortex"
    if r in _R.BRAINSTEM_SET: return "brainstem"
    if r not in _HAB and _under(r,"TH"): return "thalamus"
    return None
_d=pop.copy(); _d["fam"]=_d.region.map(_fam); _d=_d[_d.fam.notna()].copy()
_d["w"]=_d.pre_pop*_d.n_units
_E=(_d.groupby(["fam","animal","trial_time","state"],observed=True)
      .agg(num=("w","sum"),den=("n_units","sum")).reset_index())
_E["pre"]=_E.num/_E.den
_lab=[]
FAMS=["cortex","thalamus","brainstem"]; FCOL={"cortex":"#C1121F","thalamus":"#3B6FA8","brainstem":"#1a7f5a"}
for i,f_ in enumerate(FAMS):
    per=_E[_E.fam==f_].pivot_table(index="animal",columns="state",values="pre",aggfunc="median").dropna()
    if not len(per): continue
    for _,r in per.iterrows():
        axs.plot([i-.17,i+.17],[r["R"],r["Arousal from R"]],color=FCOL[f_],lw=.8,alpha=.45,zorder=2)
        axs.scatter([i-.17,i+.17],[r["R"],r["Arousal from R"]],s=11,color=FCOL[f_],alpha=.65,lw=0,zorder=3)
    axs.plot([i-.17,i+.17],[per["R"].median(),per["Arousal from R"].median()],
             color=FCOL[f_],lw=2.8,zorder=5,solid_capstyle="round")
    # directional count stays descriptive; the marker is the LMM contrast for this family
    _lab.append((i, f"{int((per['Arousal from R']<per['R']).sum())}/{len(per)}  "
                    + stars(ap_q("D", f_)), FCOL[f_]))
for _i,_t,_c in _lab:                       # inside the axes, under the title
    axs.text(_i,0.97,_t,transform=axs.get_xaxis_transform(),ha="center",va="top",
             fontsize=8.5,color=_c)
axs.set_xticks(range(3)); axs.set_xticklabels(FAMS,fontsize=10)
axs.margins(y=.10)
axs.set_ylabel("pre-stim population FR (Hz)",labelpad=6)
axs.set_xlim(-.55,2.55)
for sp in ("top","right"): axs.spines[sp].set_visible(False)

# section labels (robust, from axis positions)
blabel(axm,"A","",dy=0.010)
blabel(first_mid,"B","Per cortical area",dy=0.022)
blabel(axh,"C","Per cortex × stimulus",dy=0.012)
blabel(axs,"D","Cortex vs thalamus vs brainstem, per animal",dy=0.012)

png = FIG_DIR / "figS28_prestim_arousal_rem.png"
pdf = FIG_DIR / "figS28_prestim_arousal_rem.pdf"
fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
print(f"\nSaved: {png}\nSaved: {pdf}")
