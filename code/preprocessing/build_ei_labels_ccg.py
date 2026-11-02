# %% ═══ Brainstem E/I via CONTINUOUS CCG (Lozano 2026) — v2, FAITHFUL threshold ═══
"""
Functional E/I typing from full-recording cross-correlograms.  HARVESTED INTO THE REPO.

Provenance: revision/rev_B_ccg_lozano_v2.py. Had no in-repo producer, yet its
ALL_neuron_labels.csv is what gives brainstem neurons an E/I label in the burying,
signal-detection and brainstem-E/I figures.

WHY v2 AND NOT v1: v1 set the 99th-percentile significance thresholds on RAW CCG
prominences and then applied them to JITTER-CORRECTED peaks. Raw positive peaks are
inflated by common input, so thr_pos came out ~+20 against Lozano's +7.04, ~82% of
excitatory candidates failed that inflated bar, and the E/I balance flipped (67% exc raw
-> 65% inh confirmed) — an artefact. v2 sets the thresholds on the corrected distribution,
as Lozano does. Every other criterion was already faithful: 30 ms interval jitter,
+/-20 ms peak window, z by flanks, >=50 um separation, lag != 0, peak within +/-6 ms,
inhibitory half-width >= 1.5 ms, excitatory common-input |z0|/|zpk| <= 1/4, no lag floor,
thresholds pooled across insertions.

Only ~6% of neurons are CCG-typable; the rest are unlabelled rather than discarded.

TWO REMAINING DEVIATIONS FROM LOZANO, both in how the 99th-percentile thresholds are
built. MEASURED 2026-10-30 on 8,985 sampled pairs from 3 insertions at N_JITTER=50,
comparing all four constructions on the SAME peaks (so jitter noise cancels):

    scheme                                       pos     neg
    A  as implemented here                     24.92    8.27
    B  fix dev 2 only                          20.19    5.21
    C  fix dev 1 only                          23.57    6.57
    D  fix both = Lozano's construction        18.27    4.29
       Lozano et al. report                     7.04    5.00

  1. ONE PEAK PER PAIR, NOT TWO. `prominence()` takes argmax(|z|) over the +/-20 ms
     window, so each pair contributes a single peak, to whichever tail won. Lozano
     determine the 99th percentile "across all positive and negative peaks ... separately",
     i.e. each pair contributes its positive peak to the positive distribution AND its
     negative peak to the negative one.
  2. THE +/-6 ms CUT IS APPLIED BEFORE THE PERCENTILE, NOT AFTER. pass1_corr() drops
     |lag| > 6 ms before writing, so the pool the threshold is taken from is already
     restricted to short lags, where |z| is much larger (99th pct 22.3 at 0-1 ms, 9.9 at
     2-3 ms, 6.2 at 5-6 ms). Lozano threshold first and restrict to +/-6 ms afterwards.

WHAT THE MEASUREMENT SHOWS. The two deviations fully account for the NEGATIVE threshold:
8.27 -> 4.29 against Lozano's 5.00. They do NOT account for the positive one, which stays
at 18.27 against their 7.04 even with both fixed. So the positive gap is NOT a construction
artefact -- our positive peaks really are ~2.6x more prominent in SD units than theirs.

WHY THAT IS EXPECTED, AND WHY IT ARGUES AGAINST ADOPTING THEIR ABSOLUTE NUMBERS. A z-scored
prominence is not scale-free: it grows with the number of spikes, hence with recording
duration. These are whole multi-hour recordings of high-rate brainstem units; theirs are
different structures and durations. Comparing our absolute z to theirs is therefore not
meaningful whatever the percentile construction, which is the argument FOR the percentile
rule used here and AGAINST reading controls/ccg_absolute_thresholds.py as the more faithful
version -- it applies a cut calibrated on another dataset's SNR.

NOT FIXED, AND NOT NEEDING TO BE, for the result: the inhibitory majority is not an artefact
of the asymmetric threshold. The percentile run (+19.44/-9.68, pos/neg ratio 2.01) gives
59.3% inhibitory; the absolute run (+7.04/-5.00, ratio 1.41 -- relatively MORE permissive on
positive) gives 61.5%, with the per-region ordering preserved (MRN 79->77%, VTA 73->74%,
APN 36->38%). If positive-strictness were manufacturing the inhibitory majority, relaxing it
would shrink that majority; it does not. Fixing the deviations is a Methods-accuracy matter
-- the percentile here is not built as ref. 44 build theirs, and the connection yield is
therefore not comparable to theirs as an independent quantity.

  If it is ever fixed: pass 1 stores neither the non-dominant peak nor lags > 6 ms, so the
  discarded values cannot be recovered from the existing *_corr_*.parquet -- it means
  recomputing the CCGs, not re-thresholding.

FAITHFUL AND VERIFIED against the Lozano Methods text: 1 ms bins over the whole
recording; 30 ms interval jitter; corrected = raw - jittered, normalised by the geometric
mean sqrt(Na*Nb) of total spike counts; peak sought within +/-20 ms; z-scored by the
flanks outside +/-20 ms; >=50 um separation; inhibitory half-width >= 1.5 ms; excitatory
common-input rejection at |CCG0|/|CCGpeak| > 1/4; peak within +/-6 ms; thresholds pooled
across insertions. NO COHORT FILTER, deliberately and in agreement with Lozano, who
"included for the functional connectivity analysis the mice from all cohorts" because the
coupled-pair yield is low (<1% in cortex). Downstream merges filter by cohort naturally,
since labels are keyed (sep, source).

STIMULUS-TIME INDEPENDENT: computed from whole-recording spike trains, so it does NOT
need re-running after the stim-time correction.

Run: <ece2> python code/preprocessing/build_ei_labels_ccg.py
     INSERTION="subj|exp|probe" ... for a single-insertion timing test
"""
import hashlib
import os, re, glob, pickle, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import wisc_ecephys_tools as wet
from ecephys.wne.sglx.utils import load_singleprobe_sorting
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # code/ on path
from regions import BRAINSTEM_SET      # one definition; SC included

# The spike and correlogram caches are keyed by the REGION SET as well as the probe.
# Without this a change to BRAINSTEM_SET is invisible to the cache: the pickles were
# filtered to the regions in force when they were written, so a rerun silently reuses
# the old unit set and the new regions never appear. Changing the set now changes the
# key, so stale entries are simply not hit.
_REGKEY = hashlib.sha1(','.join(sorted(BRAINSTEM_SET)).encode()).hexdigest()[:8]

import config as _cfg

DATA_ROOT = str(_cfg._DATA_ROOT)
# E/I labels are artifact-INVARIANT (whole-recording spike trains, see header), so they
# use SHARED_REVISION_OUT rather than REVISION_OUT: a DISCO_ARTIFACT=masked run must not
# fork these into a second copy. The default was an absolute path under one user's home
# directory, which no checkout but that one could resolve.
OUT_DIR   = Path(os.environ.get("EI_OUT_DIR",
    _cfg.SHARED_REVISION_OUT / "brainstem_ei_lozano_v2"))   # keeps the existing outputs
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path(os.environ.get("EI_CACHE_DIR",
    _cfg._DATA_ROOT / "disco-ccg" / "rev_lozano_cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CENSUS    = Path(os.environ.get("EI_CENSUS",
    _cfg.SHARED_REVISION_OUT / "brainstem_census.csv"))   # preprocessing/build_brainstem_census.py
CORTEX = ["VISp","VISpm","VISa","VISam","VISl","SSp","SSs","MOp","MOs","AUD","ACA","RSP"]
INSERTION = os.environ.get("INSERTION", "")
MIN_CENSUS_UNITS = 10

BIN=0.001; WIN=0.050; PEAK_WIN=0.020; SYN_MS=6.0; JITTER=0.030
N_JITTER=int(os.environ.get("N_JITTER","50")); MIN_DIST_UM=50.0
N_WORKERS=int(os.environ.get("N_WORKERS","16"))   # polite on a shared 224-core box
INH_HALFWIDTH_MS=1.5; COMMON_INPUT_RATIO=0.25; SIG_PCTL=99.0; MIN_SPIKES=500
NB=int(round(2*WIN/BIN)); EDGES=np.linspace(-WIN,WIN,NB+1)
LAG=(np.arange(NB)-NB//2)*BIN+BIN/2.0; LAG_MS=LAG*1000.0
FLANK=np.abs(LAG)>PEAK_WIN; PKWIN=(np.abs(LAG)<=PEAK_WIN)&(np.abs(LAG)>1e-9)

def base_region(r):
    if not isinstance(r,str): return None
    b=r.strip().split("-")[0]; b=re.sub(r'_(infra|supra)$','',b); b=re.sub(r'\d+[/\da-z]*$','',b)
    if b in CORTEX: return b
    for cb in sorted(CORTEX,key=len,reverse=True):
        if b.startswith(cb): return cb
    return b
def load_boundaries(p):
    d=pd.read_csv(p); d.columns=d.columns.str.strip()
    for c in d.select_dtypes(include="object").columns:
        d[c]=d[c].map(lambda x:x.strip() if isinstance(x,str) else x)
    return d
def assign(depth,b):
    for _,iv in b.iterrows():
        if iv['lo']<=depth<iv['hi']: return iv['label']
    return b['label'].iloc[0 if depth<b['lo'].iloc[0] else -1]

def raw_ccg(sa,sb):
    lo=np.searchsorted(sb,sa-WIN); hi=np.searchsorted(sb,sa+WIN); counts=hi-lo; tot=int(counts.sum())
    if tot==0: return np.zeros(NB)
    within=np.arange(tot)-np.repeat(np.cumsum(counts)-counts,counts)
    idx=np.repeat(lo,counts)+within; diffs=sb[idx]-np.repeat(sa,counts)
    return np.histogram(diffs,bins=EDGES)[0].astype(float)
def interval_jitter(st):
    base=np.floor(st/JITTER)*JITTER; return np.sort(base+np.random.random(st.shape[0])*JITTER)
def prominence(cc):
    m=cc[FLANK].mean(); sd=cc[FLANK].std()
    if sd==0 or not np.isfinite(sd): return None
    z=(cc-m)/sd; idx=np.where(PKWIN)[0]; ip=idx[np.argmax(np.abs(z[idx]))]
    zpk,lag=float(z[ip]),float(LAG_MS[ip]); h=abs(zpk)/2.0; l=ip; r=ip
    while l>0 and abs(z[l-1])>=h: l-=1
    while r<len(z)-1 and abs(z[r+1])>=h: r+=1
    return zpk,lag,(r-l+1)*BIN*1000.0,float(z[np.argmin(np.abs(LAG))])

def corrected_prominence(sa,sb):
    cc=raw_ccg(sa,sb); jacc=np.zeros(NB)
    for _ in range(N_JITTER): jacc+=raw_ccg(interval_jitter(sa),interval_jitter(sb))
    jacc/=N_JITTER
    corr=(cc-jacc)/np.sqrt(len(sa)*len(sb))    # geom-mean norm (cancels in z-score; kept for fidelity)
    return prominence(corr)

# ── extract + cache brainstem spikes (identical to v1; reuses v1 cache) ─────
def extract(subject,experiment,probe):
    sep=f"{subject}_{experiment}_{probe}"; sp=CACHE_DIR/f"{sep}_spikes_{_REGKEY}.pkl"
    if sp.exists():
        return pickle.load(open(sp,"rb"))
    bcsv=os.path.join(DATA_ROOT,experiment,subject,f"{probe}_boundaries.csv")
    if not os.path.exists(bcsv): return None
    bnd=load_boundaries(bcsv); s3=wet.get_sglx_project("shared")
    sk=load_singleprobe_sorting(sglxSortingProject=s3,sglxSubject=wet.get_sglx_subject(subject),
        experiment=experiment,probe=probe,alias="full",sorting="sorting",postprocessing="postpro",
        wneAnatomyProject=s3,allow_no_sync_file=True)
    sk=sk.refine_clusters({"quality":{"good"},"firing_rate":(0.05,float("inf"))},include_nans=True)
    props=sk.properties[["cluster_id","depth"]].copy()
    props["reg"]=props["depth"].apply(lambda d: base_region(assign(d,bnd)))
    bs=props[props["reg"].isin(BRAINSTEM_SET)]
    if len(bs)<2: return None
    vec=sk.get_spike_vector(return_times=True); st=vec[0]; sc=vec[2][vec[1]]
    o=np.argsort(st); st,sc=st[o],sc[o]
    units,depth,region={},{},{}
    for _,row in bs.iterrows():
        cid=int(row["cluster_id"]); ts=np.sort(st[sc==cid])
        if len(ts)>=MIN_SPIKES: units[cid]=ts.astype(np.float64); depth[cid]=float(row["depth"]); region[cid]=row["reg"]
    if len(units)<2: return None
    data={"sep":sep,"units":units,"depth":depth,"region":region}
    pickle.dump(data,open(sp,"wb")); return data

# ── PASS 1 (v2): JITTER-CORRECTED prominence for every qualifying pair ──────
# parallel over pair-chunks; workers inherit this insertion's spike trains via fork
# (copy-on-write, no serialization), so only small (a,b) tuples cross the boundary.
_UNITS=None
def _init_worker():
    np.random.seed((os.getpid()*2654435761) & 0xFFFFFFFF)   # decorrelate jitter across workers
def _pair_chunk(pairs):
    out=[]
    for a,b in pairs:
        pk=corrected_prominence(_UNITS[a],_UNITS[b])
        if pk is None: continue
        zpk,lag,hw,z0=pk
        out.append((a,b,zpk,lag,hw,z0))
    return out
def pass1_corr(data):
    global _UNITS
    sep=data["sep"]; cp=OUT_DIR/f"{sep}_corr_{_REGKEY}.parquet"
    if cp.exists(): return pd.read_parquet(cp)
    units,depth=data["units"],data["depth"]; cids=list(units)
    pairs=[(cids[i],cids[j]) for i in range(len(cids)) for j in range(i+1,len(cids))
           if abs(depth[cids[i]]-depth[cids[j]])>=MIN_DIST_UM]
    _UNITS=units                                            # set BEFORE fork so workers inherit it
    chunks=[pairs[k:k+400] for k in range(0,len(pairs),400)]
    rows=[]
    with ProcessPoolExecutor(max_workers=N_WORKERS,initializer=_init_worker,
                             mp_context=mp.get_context("fork")) as ex:
        for out in ex.map(_pair_chunk,chunks): rows.extend(out)
    df=pd.DataFrame(rows,columns=["a","b","zpk","lag","hw","z0"]); df["sep"]=sep
    df=df[(df.lag.abs()<=SYN_MS)&(df.lag.abs()>1e-9)]
    df.to_parquet(cp); return df

# ── classify: pure filter on stored CORRECTED peaks + Lozano exclusions ─────
def classify(data,corr,thr_pos,thr_neg):
    sep=data["sep"]; region=data["region"]
    cp=OUT_DIR/f"{sep}_connections.csv"
    sig=corr[(corr.zpk>=thr_pos)|(corr.zpk<=-thr_neg)].copy()
    conns=[]
    for _,r in sig.iterrows():
        a,b=int(r.a),int(r.b); zpk,lag,hw,z0=r.zpk,r.lag,r.hw,r.z0
        sign="exc" if zpk>0 else "inh"
        if sign=="inh" and hw<INH_HALFWIDTH_MS: continue
        if sign=="exc" and abs(z0)>COMMON_INPUT_RATIO*abs(zpk): continue
        src,tgt=(a,b) if lag>0 else (b,a)
        # target_region too: source_region alone types the presynaptic neuron, but says
        # nothing about WHERE it projects, so cross-region questions (pons->medulla,
        # reticular->thalamus) are unanswerable without it. Both ids come from the same
        # insertion's unit table, so the lookup always resolves.
        conns.append(dict(sep=sep,source=src,target=tgt,source_region=region[src],
                          target_region=region[tgt],
                          sign=sign,zpeak=zpk,lag_ms=lag,halfwidth_ms=hw))
    cdf=pd.DataFrame(conns); cdf.to_csv(cp,index=False)
    if len(cdf):
        lab=(cdf.groupby("source").apply(lambda g: pd.Series(dict(
              n_exc=int((g.sign=="exc").sum()),n_inh=int((g.sign=="inh").sum()),
              region=g.source_region.iloc[0]))).reset_index())
        lab["sep"]=sep
        lab["ei"]=np.where(lab.n_inh>lab.n_exc,"inhibitory",np.where(lab.n_exc>lab.n_inh,"excitatory","ambiguous"))
        lab.to_csv(OUT_DIR/f"{sep}_neuron_labels.csv",index=False)
    ne=int((cdf.sign=="exc").sum()) if len(cdf) else 0; ni=int((cdf.sign=="inh").sum()) if len(cdf) else 0
    print(f"  CLS {sep}: {len(cdf)} conns (exc {ne}, inh {ni})",flush=True)


if __name__=="__main__":
    if INSERTION:
        s,e,p=INSERTION.split("|"); todo=[(s,e,p)]
    else:
        c=pd.read_csv(CENSUS); c=c[c.n_brainstem_units>=MIN_CENSUS_UNITS]
        todo=[tuple(ins.rsplit("_",2)) for ins in c.insertion]
    print(f"insertions: {len(todo)} | N_JITTER={N_JITTER} (v2: corrected-prominence thresholds)",flush=True)
    T0=time.time()

    # PASS 1 — corrected prominences for all pairs
    datas={}; corrs={}
    for k,(s,e,p) in enumerate(todo):
        try:
            d=extract(s,e,p)
            if d is None: print(f"  [{k+1}/{len(todo)}] {s}_{e}_{p}: no brainstem",flush=True); continue
            r=pass1_corr(d); datas[d["sep"]]=d; corrs[d["sep"]]=r
            print(f"  [{k+1}/{len(todo)}] P1 {d['sep']}: {len(d['units'])} units, {len(r)} pairs "
                  f"({(time.time()-T0)/60:.1f}m)",flush=True)
        except Exception as ex:
            print(f"  ERROR {s}_{e}_{p}: {ex}",flush=True); import traceback; traceback.print_exc()

    # GLOBAL thresholds from pooled CORRECTED prominences (the Lozano way)
    allcorr=pd.concat(corrs.values(),ignore_index=True) if corrs else pd.DataFrame(columns=["zpk"])
    thr_pos=np.percentile(allcorr.loc[allcorr.zpk>0,"zpk"],SIG_PCTL) if (allcorr.zpk>0).any() else np.inf
    thr_neg=np.percentile(allcorr.loc[allcorr.zpk<0,"zpk"].abs(),SIG_PCTL) if (allcorr.zpk<0).any() else np.inf
    print(f"\nGLOBAL thresholds on CORRECTED peaks (pooled {len(allcorr)} pairs): "
          f"+{thr_pos:.2f} / -{thr_neg:.2f}   (Lozano ref: +7.04 / -5.0)\n",flush=True)

    # CLASSIFY
    for sep,d in datas.items():
        try: classify(d,corrs[sep],thr_pos,thr_neg)
        except Exception as ex: print(f"  CLS ERROR {sep}: {ex}",flush=True)

    # NB the glob must EXCLUDE ALL_neuron_labels.csv, which lives in the same directory
    # and matches "*_neuron_labels.csv": without this each run concatenates its own
    # previous pooled output, so the file grew a duplicate copy of every neuron per run
    # (observed 2026-09-18: 1,037 rows for 563 neurons, up to 3 copies each).
    # Restrict to the insertions THIS run classified, so a stale file from an insertion
    # that has since dropped below the census gate cannot leak in either.
    _keep = {f"{sep}_neuron_labels.csv" for sep in datas}
    labs=[pd.read_csv(f) for f in sorted(glob.glob(str(OUT_DIR/"*_neuron_labels.csv")))
          if os.path.basename(f) in _keep]
    if labs:
        alllab=pd.concat(labs,ignore_index=True); alllab.to_csv(OUT_DIR/"ALL_neuron_labels.csv",index=False)
        ne=int((alllab.ei=='excitatory').sum()); ni=int((alllab.ei=='inhibitory').sum())
        print(f"\nTOTAL: {ne} exc, {ni} inh neurons across {alllab.sep.nunique()} insertions "
              f"({100*ni/max(ne+ni,1):.0f}% inh)",flush=True)
    print(f"done in {(time.time()-T0)/60:.1f}m",flush=True)
