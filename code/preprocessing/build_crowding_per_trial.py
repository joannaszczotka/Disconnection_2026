"""Per-trial crowding = how many of this trial's neurons are BURIED.

A neuron is crowded on a trial when its own pre-stimulus firing has risen into the excursion
that same neuron uses to signal a stimulus in WAKE:

    crowded(f) <=>  prestim_trial  >=  w_base + f * (w_peak - w_base)

w_base / w_peak come from per_neuron_state.parquet (state W, same stimulus), so every neuron
is normalised by ITS OWN wake reference. The trial-level measure is the FRACTION crowded --
a count, not an average of ratios, so a few deeply crowded neurons are not washed out by
untouched ones. f = 0.25 / 0.50 / 0.75 are reported together as a robustness ladder.
"""
import glob, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")

# ARTIFACT-AWARE PATHS (2026-10-29). P and the per_neuron_state read were absolute
# literals into the RAW tree, so DISCO_ARTIFACT=masked produced raw output -- the same
# failure the 2026-09-25 path audit found elsewhere. Under DISCO_ARTIFACT=raw both
# resolve to exactly the paths they replaced, so raw output is unchanged.
# HARVESTED 2026-11-22 from manuscript/revision/build_crowding_per_trial.py. It produced
# `frac50`, the crowding predictor of Fig. 5 M3/M4 and of table S11's "Crowded fraction
# (REM)" rows, while living outside the repo -- so a main-figure predictor had no
# version-controlled producer. Logic is unchanged; the only edit is the sys.path line
# below, which was an absolute literal pointing at one checkout and is now resolved from
# this file's own location so the script runs from a clone.
import sys as _sys
from pathlib import Path as _PP
_sys.path.insert(0, str(_PP(__file__).resolve().parents[1]))   # <repo>/code
import config as _cfg
from pathlib import Path as _P

P = str(_cfg.PSTH_DIR)
SP = os.environ.get("SP", str(_P(_cfg.REVISION_OUT) / "rebuttal_cache"))
os.makedirs(SP, exist_ok=True)
PRE=(-0.200, 0.0); FR=[0.25, 0.50, 0.75]
_REF = _P(_cfg.REVISION_OUT) / "rem_ceiling" / "per_neuron_state.parquet"
print(_cfg.describe().splitlines()[0])
print(f"  psths = {P}\n  ref   = {_REF}\n  out   = {SP}")
assert _P(P).exists() and _REF.exists(), f"missing input for ARTIFACT={_cfg.ARTIFACT}"

ref=pd.read_parquet(_REF,
                    columns=["subject_expt_probe","cluster_ids","stimulus","state","baseline","evoked_pk"])
ref=ref[ref.state=="W"].drop(columns="state").rename(columns={"baseline":"w_base","evoked_pk":"w_peak"})
ref["exc"]=ref.w_peak-ref.w_base
ref=ref[ref.exc>0.05]
print(f"wake references: {len(ref):,} neuron-stimuli, {ref.subject_expt_probe.nunique()} probes", flush=True)

fs=sorted(glob.glob(f"{P}/*_perCL_trials.parquet")); out=[]
for i,f in enumerate(fs,1):
    sep=os.path.basename(f).replace("_perCL_trials.parquet","")
    r=ref[ref.subject_expt_probe==sep]
    if not len(r): continue
    d=pd.read_parquet(f, columns=["cluster_ids","trial_time","state","stimulus","bin_time","fr_hz"],
                      filters=[("bin_time",">=",PRE[0]),("bin_time","<",PRE[1])])
    d=d[d.state.astype(str).isin(["W","N","R","Arousal from N","Arousal from R"])]
    if not len(d): continue
    pre=(d.groupby(["cluster_ids","trial_time","state","stimulus"],observed=True)
           .fr_hz.mean().rename("prestim").reset_index())
    pre=pre.merge(r,on=["cluster_ids","stimulus"],how="inner")
    if not len(pre): continue
    for fr in FR: pre[f"b{int(fr*100)}"]=pre.prestim >= pre.w_base + fr*pre.exc
    # the per-neuron ratio too, for an average-of-ratios comparison
    pre["Cn"]=(pre.prestim-pre.w_base)/pre.exc
    g=(pre.groupby(["trial_time","state","stimulus"],observed=True)
         .agg(**{f"frac{int(fr*100)}":(f"b{int(fr*100)}","mean") for fr in FR},
              Cmean=("Cn","mean"), Cmed=("Cn","median"), nneu=("Cn","size")).reset_index())
    g["subject_expt_probe"]=sep; out.append(g)
    if i%50==0: print(f"  [{i}/{len(fs)}]",flush=True)
B=pd.concat(out,ignore_index=True)
B["subject"]=B.subject_expt_probe.str.split("_").str[0]
B["sess"]=B.subject_expt_probe.str.rsplit("_",n=1).str[0]
# pool probes within session: a trial's crowding is over all its recorded neurons
T=(B.groupby(["sess","subject","state","stimulus","trial_time"],observed=True)
     .apply(lambda x: pd.Series({
        **{f"frac{int(fr*100)}": np.average(x[f"frac{int(fr*100)}"], weights=x.nneu) for fr in FR},
        "Cmean": np.average(x.Cmean, weights=x.nneu), "nneu": x.nneu.sum()}))
     .reset_index())
T.to_parquet(f"{SP}/crowding_per_trial.parquet",index=False)
print(f"\nper-trial crowding: {len(T):,} trials | " +
      ", ".join(f"{s}={int(n):,}" for s,n in T.state.value_counts().items()))
print("\nfraction of neurons crowded, by state (median across trials):")
print(f"{'state':>6} " + " ".join(f"{'f='+str(fr):>9}" for fr in FR) + f" {'mean C':>9} {'neurons':>9}")
for st in ("W","N","R","Arousal from N","Arousal from R"):
    d=T[T.state==st]
    print(f"{st:>6} " + " ".join(f"{d[f'frac{int(fr*100)}'].median():9.3f}" for fr in FR)
          + f" {d.Cmean.median():9.3f} {d.nneu.median():9.0f}")
