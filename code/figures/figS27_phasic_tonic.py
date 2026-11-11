"""
Fig S27 - sensory responses in tonic and phasic REM.

One composite. Panel A is the animal-level summary; panels B-F are one anatomical
family each, every family a block of per-region population responses:

    A  paired animal values for pre-stimulus firing, baseline-subtracted evoked
       increment, ongoer fraction, and single-neuron AUROC at matched trial counts.
       Thin lines are animals, thick lines the group value.
    B  cortex     C  thalamus     D  hippocampus     E  basal ganglia     F  brainstem

Within each block: left, paired animal baseline rates tonic vs phasic; right, unit-
weighted mean responses in wake (black), tonic REM (light red) and phasic REM (dark
red), with SEM shading and state-specific baselines as dotted lines. Labels give the
contributing units, regions and animals.

Only units recorded in ALL THREE of wake, tonic REM and phasic REM enter, so every
comparison is within-neuron and a unit lost to one sub-state cannot shift another.
Statistics are the mixed models in code/analysis/13_phasic_tonic_lmm.R, read back from
phasic_tonic_contrasts.csv; the panel draws a MARKER and never a number. This file still
computes a one-sample t and an animal-level Wilcoxon, but only as a console diagnostic
printed alongside the fitted result - nothing drawn on the figure comes from them. The
docstring described those tests as the statistics until 2026-11-02, which was true before
the models were wired in and false after.

PHASIC AND TONIC ARE ONE STATE AT TWO INTENSITIES, so the palette is a single-hue
light-to-dark ramp rather than two hues: two equally light hues would imply unrelated
categories. The pair also differs in luminance, so it survives greyscale printing.

THE SC LAYERS ARE ONE STRUCTURE sampled at different depths, so they are drawn as one
panel - unit-weighted mean with SEM propagated across the parts.

Harvested 2026-10-31 from notebooks/revision_reply/06_phasic_tonic/
rem_phasic_tonic_summary.ipynb, cells 1 and 17. The notebook paginated the families
across two pages and had a separate cell that re-exec'd the plate's own source with the
page split patched, to get them onto one page. That trick is replaced here by SPLIT
being a single page of all five families, which is what the published figure shows -
note the notebook's one-page cell left BRAINSTEM out, so it is NOT the submitted
variant. Paths resolve through config, and the figure is saved rather than shown.

Inputs:
  <revision>/rem_phasic_tonic_trials.parquet      (code/controls/cosine_shuffle_baseline.py)
  <revision>/rem_pt_classes.parquet               NO PRODUCER - see code/qc/
  <revision>/rem_pt_psth.parquet                  NO PRODUCER   audit_data_provenance.py
  <revision>/rem_pt_responders.parquet            (revision/build_rem_pt_responders.py, NOT
                                                   yet harvested into code/)
  <revision>/rem_pt_region_psth_matched.npz       NO PRODUCER
  <psths>/*_perCL_trials.parquet                  (the per-trial tree)

Outputs:
  figures/<artifact>/figS27_phasic_tonic.{png,pdf}
"""
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import config as _cfg
from config import FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

import os, sys, json, time, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy import stats

MAN = str(_P(__file__).resolve().parents[3])
# MIXED, AND IT SAYS SO. As of 2026-10-31 rem_pt_classes / rem_pt_psth /
# rem_pt_neuron_psth DO have masked builds (code/preprocessing/build_rem_pt_classes.py);
# rem_pt_responders and rem_phasic_tonic_trials do not. _art() therefore resolves each
# input where it actually exists and prints what it chose, so a reader of the log knows
# which half came from where instead of inferring it from DISCO_ARTIFACT.
#
# What masking changes, measured raw vs masked over 290,424 neuron-trials:
#   pre-stimulus rate   unchanged      (the mask is entirely post-stimulus)
#   evoked rate         19.2% of rows, max 2.14 Hz -- only the last 2.5 ms of the
#                       0-200 ms evoked window reaches the 197-342 ms band
#   population PSTH     56.8% of IN-BAND bins differ, max 43.8 Hz; 0.0% outside it
#   is_ongoer           0 flips      (defined by a run spanning t=0: pre-stimulus)
#   is_newcomer         0.14% flips, rate 0.0361 -> 0.0350
#   is_persister        0.14% flips, rate 0.3634 -> 0.3623
# So the drawn traces move visibly inside the band while the class statistics move in
# the third decimal. That is now measured rather than assumed.
_PROV = {}


def _art(name):
    cand = _P(_cfg.REVISION_OUT) / name
    if cand.exists():
        _PROV[name] = "masked" if str(_cfg.REVISION_OUT) != str(_cfg.SHARED_REVISION_OUT) else "raw"
        return str(cand)
    _PROV[name] = "raw (no masked build)"
    return str(_P(_cfg.SHARED_REVISION_OUT) / name)


REV = str(_cfg.SHARED_REVISION_OUT)   # retained for inputs _art() has not been applied to

# ── palette / labels ───────────────────────────────────────────────────────
# phasic and tonic are two intensities of ONE state, so a single-hue light->dark
# ramp says that; two hues of equal lightness would imply unrelated categories.
# the pair also differs in LUMINANCE, so it survives greyscale printing.
PT   = {"tonic":"#E8938B", "phasic":"#C1121F"}
CC   = {"W":"#4D4D4D", "T":"#E8938B", "P":"#C1121F"}
CN   = {"W":"WAKE", "T":"tonic", "P":"phasic"}
VC   = {"supported":"#1B7F5F", "n.s., direction consistent":"#B5651D",
        "n.s.":"#8A8A8A"}
MIN_BOTH   = 3     # trials needed in BOTH sub-states for a neuron to be paired
MIN_NEUR   = 10    # neurons needed for a trial to enter the class-rate panels
MIN_PT     = 4     # trials needed in both sub-states for a probe. permissive on
                   # purpose: a trial gate discards whole animals.
MIN_NEUR_ANIMAL = 3  # neurons an animal must contribute to an animal-level test. two
                   # animals contribute 1 and 2 neurons; 3/5/10/20 all pick the same six.

def null_sd(n): return float(np.sqrt((2*n + 1) / (12.0 * n * n)))

def atest(v, label="", seed=0, nboot=20000):
    """animal-level inference. PRIMARY is the mean with a bootstrap CI and a paired
    t-test; Wilcoxon is reported alongside but is not the headline.

    Why not Wilcoxon: at n=6 the smallest two-sided Wilcoxon p is 0.031, so 5/6 returns
    exactly 0.062 however large the effect -- the test is at its resolution limit. Ranks
    also throw away magnitude, and here two animals sit at +0.0001 and +0.015 while four
    sit near -0.04. This choice follows from the sample size, not from the p-values; all
    three are returned and the ledger prints them."""
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    k, n = int((v > 0).sum()), len(v)
    p = p_w = p_boot = np.nan; lo = hi = np.nan
    if n >= 3:
        rs = np.random.RandomState(seed)
        b = np.array([v[rs.randint(0, n, n)].mean() for _ in range(nboot)])
        lo, hi = np.percentile(b, [2.5, 97.5])
        p_boot = max(2*min((b >= 0).mean(), (b <= 0).mean()), 1.0/nboot)
        p = float(stats.ttest_1samp(v, 0).pvalue)
        if n >= 5: p_w = float(stats.wilcoxon(v).pvalue)
    frac = max(k, n-k) / n if n else 0
    ci_ok = np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0)
    verdict = ("supported" if (np.isfinite(p) and p < .05 and ci_ok)
               else ("n.s., direction consistent" if frac >= 2/3 else "n.s."))
    eff = float(np.mean(v)) if n else np.nan
    # report the count IN THE DIRECTION OF THE CLAIM, not the count of positives:
    # "6/7 lower in phasic" is the readable form of k=1, n=7.
    k_claim = k if eff >= 0 else n - k
    return dict(label=label, effect=eff, k=k, n=n, p=p, p_w=p_w, p_boot=p_boot,
                lo=lo, hi=hi, verdict=verdict, k_claim=k_claim,
                animals=f"{k_claim}/{n}",
                direction=("higher" if eff >= 0 else "lower"))

# ── data loaders, each cached ──────────────────────────────────────────────
_D = {}
def ensure_cls():
    """per neuron-trial classes + pre/evk rates, restricted to neurons with
    >=MIN_BOTH trials in BOTH sub-states so every comparison is paired."""
    if "cls" in _D: return _D["cls"]
    K = pd.read_parquet(_art("rem_pt_classes.parquet"))
    K["animal"] = K.probe.str.split("-").str[0]
    K["inc"] = K.evk - K.pre
    n = (K.groupby(["probe","cluster_ids","rem_class"]).size()
          .unstack().fillna(0))
    ok = n[(n.get("phasic",0) >= MIN_BOTH) & (n.get("tonic",0) >= MIN_BOTH)].index
    _D["cls"] = K.set_index(["probe","cluster_ids"]).loc[ok].reset_index()
    return _D["cls"]

def ensure_trialrates():
    """per-trial class rates, trials with >=MIN_NEUR neurons.
    newcomer is ALSO shown availability-corrected: a neuron that is already an ongoer
    cannot be a newcomer, so the raw rate is deflated wherever ongoers are common."""
    if "tr" in _D: return _D["tr"]
    K = pd.read_parquet(_art("rem_pt_classes.parquet"))
    K["animal"] = K.probe.str.split("-").str[0]
    g = (K.groupby(["animal","sess","trial_idx","rem_class"])
           .agg(n=("is_ongoer","size"), ongoer=("is_ongoer","mean"),
                newcomer=("is_newcomer","mean"),
                persister=("is_persister","mean")).reset_index())
    g = g[g.n >= MIN_NEUR].copy()
    g["newcomer_avail"] = g.newcomer / (1.0 - g.ongoer).clip(lower=1e-9)
    _D["tr"] = g
    return _D["tr"]

def ensure_poppsth():
    """population PSTH per sub-state, weighted by the units behind each trace.
    BASELINES ARE KEPT -- the elevated phasic baseline is the phenomenon."""
    if "pp" in _D: return _D["pp"]
    P = pd.read_parquet(_art("rem_pt_psth.parquet"),
                        columns=["probe","rem_class","trial_idx","n_units","bin_time","fr"])
    P["animal"] = P.probe.str.split("-").str[0]
    P["w"] = P.n_units.astype(float); P["fw"] = P.fr * P.w
    a = (P.groupby(["rem_class","bin_time"])[["fw","w"]].sum().reset_index())
    a["fr"] = a.fw / a.w
    pop = {c: g.sort_values("bin_time") for c, g in a.groupby("rem_class")}
    per = (P.groupby(["animal","rem_class","bin_time"])[["fw","w"]].sum().reset_index())
    per["fr"] = per.fw / per.w
    _D["pp"] = (pop, per)
    return _D["pp"]

def ensure_dpr():
    if "dpr" in _D: return _D["dpr"]
    _D["dpr"] = pd.read_parquet(_art(f"rem_pt_dprime_table_pt{MIN_PT}.parquet"))
    return _D["dpr"]

def ensure_resp():
    if "rsp" in _D: return _D["rsp"]
    _D["rsp"] = pd.read_parquet(_art("rem_pt_responders.parquet"))
    return _D["rsp"]

def ensure_census():
    if "cen" in _D: return _D["cen"]
    L = pd.read_parquet(_art("rem_phasic_tonic_trials.parquet"))
    L["probe_n"] = L.probe.str.replace("_perCL_trials.parquet", "", regex=False)
    _D["cen"] = L
    return _D["cen"]

# ── the findings, computed ONCE; panels and the ledger both read this ──────
def ensure_findings():
    if "F" in _D: return _D["F"]
    F = {}
    K = ensure_cls()
    pa = K.pivot_table(index="animal", columns="rem_class", values="pre", aggfunc="mean")
    F["intrinsic"] = atest((pa.phasic - pa.tonic).dropna(),
                           "intrinsic pre-stimulus rate, phasic − tonic (Hz)")
    pi_ = K.pivot_table(index="animal", columns="rem_class", values="inc", aggfunc="mean")
    F["increment"] = atest((pi_.phasic - pi_.tonic).dropna(),
                           "evoked increment, phasic − tonic (Hz)")
    G = ensure_trialrates()
    for key, col, lab in [("ongoer","ongoer","ongoer rate, phasic − tonic"),
                          ("newcomer","newcomer_avail",
                           "newcomer rate (availability-corrected), phasic − tonic"),
                          ("persister","persister","persister rate, phasic − tonic")]:
        q = G.pivot_table(index="animal", columns="rem_class", values=col, aggfunc="mean")
        F[key] = atest((q.phasic - q.tonic).dropna(), lab)
    X = ensure_dpr()
    def _gated(sub):
        g = sub.groupby("animal").agg(a=("aucT","mean"), b=("aucP","mean"),
                                      k=("aucP","size"))
        g = g[g.k >= MIN_NEUR_ANIMAL]
        return (g.b - g.a).dropna()
    F["auroc"] = atest(_gated(X), "AUROC, phasic − tonic (matched trial count)")
    F["auroc_cx"] = atest(_gated(X[X.tier == "cortex"]),
                          "AUROC phasic − tonic, CORTEX only")
    F["auroc_th"] = atest(_gated(X[X.tier == "thalamus"]),
                          "AUROC phasic − tonic, THALAMUS only")
    s = X[(X.signal > .5) & np.isfinite(X.dC) & np.isfinite(X.dTP)]
    rho = s.groupby("animal").apply(
        lambda g: stats.spearmanr(g.dC, g.dTP).statistic if len(g) >= 12 else np.nan).dropna()
    F["dose"] = atest(-rho, "ρ(extra crowding, extra loss), sign-flipped so >0 = expected")
    F["dose"]["rho_pooled"] = float(stats.spearmanr(s.dC, s.dTP).statistic)
    R = ensure_resp()
    rv = R.pivot_table(index="animal", columns="condition", values="is_responder")
    F["resp_TP"] = atest((rv["P"] - rv["T"]).dropna(), "responder fraction, phasic − tonic")
    F["resp_WT"] = atest((rv["T"] - rv["W"]).dropna(),
                         "responder fraction, tonic − WAKE (both at matched n)")
    _D["F"] = F
    return F

def ledger_rows():
    F = ensure_findings()
    order = [("intrinsic","phasic has more intrinsic activity"),
             ("persister","persisters more common in phasic"),
             ("ongoer","ongoers more common in phasic"),
             ("auroc","discriminability lower in phasic"),
             ("auroc_cx","   ... in cortex alone"),
             ("auroc_th","   ... in thalamus alone"),
             ("increment","evoked increment smaller in phasic"),
             ("dose","more crowding -> more loss (paired)"),
             ("resp_TP","responder fraction lower in phasic"),
             ("resp_WT","responder fraction lower than wake"),
             ("newcomer","newcomers differ between sub-states")]
    return [(lbl, F[k]) for k, lbl in order]

print("loading ...")
print("  " + _cfg.describe().splitlines()[0])
_t0 = time.time(); F = ensure_findings()
print(f"  findings computed in {time.time()-_t0:.0f}s\n")
print(f"{'claim':<44} {'effect':>9}  {'95% CI':>19} {'animals':>8} "
      f"{'t p':>7} {'wilcox':>7}   verdict")
for lbl, f in ledger_rows():
    ci = f"[{f['lo']:+.4f},{f['hi']:+.4f}]" if np.isfinite(f['lo']) else ""
    print(f"{lbl:<44} {f['effect']:>+9.4f}  {ci:>19} {f['animals']:>8} "
          f"{f['p']:>7.3f} {f['p_w']:>7.3f}   {f['verdict']}")
print("\n  'animals' counts animals agreeing with the direction of the stated effect.")
print("  verdict: supported = animal-level p<0.05;  n.s., direction consistent = "
      ">=2/3 of animals\n           agree in sign but p>=0.05;  n.s. = neither. "
      "Read the effect column for magnitude.")
_pool = ensure_cls()
print(f"\n  note on the evoked increment: the per-ANIMAL mean difference is "
      f"{F['increment']['effect']:+.4f} Hz,")
print(f"  while the pooled mean over all {len(_pool):,} neuron-trials is "
      f"{(_pool[_pool.rem_class=='phasic'].inc.mean() - _pool[_pool.rem_class=='tonic'].inc.mean()):+.4f} Hz.")
print("  the pooled figure is dominated by the animals contributing the most neurons; "
      "the\n  per-animal figure is the one the test uses.")

# --- self-bootstrap ---------------------------------------------------------
# ═══ by anatomical family ══════════════════════════════════════════════════
import matplotlib as mpl, matplotlib.gridspec as gridspec

GROUP_ORDER  = ["CORTEX","THALAMUS","HIPPOCAMPUS","BASAL_GANGLIA","BRAINSTEM"]
GROUP_LABELS = {"CORTEX":"Cortex","THALAMUS":"Thalamus","HIPPOCAMPUS":"Hippocampus",
                "BASAL_GANGLIA":"Basal ganglia","BRAINSTEM":"Brainstem"}
GROUP_COLORS = {"CORTEX":"#7E57C2","THALAMUS":"#26A69A","HIPPOCAMPUS":"#FFA726",
                "BASAL_GANGLIA":"#EC407A","BRAINSTEM":"#78909C"}
GROUP_REGIONS = {
 "CORTEX":      ["VISp","VISpm","VISa","VISam","VISl","SSp","SSs","MOp","MOs","AUD",
                 "ACA","RSP"],
 "THALAMUS":    ["LP","PO","LD","MD","PF","VM","RT","CL","CM","LG","LGd","MG","MGv",
                 "TH","VPM","VPL","VPLpc","VAL","PCN","PVT"],
 "HIPPOCAMPUS": ["CA","CA1","CA2","CA3","DG","SUB","POST","HPF","ProS","PrOS"],
 "BASAL_GANGLIA":["CP","LS","LSc","GP","GPe","PAL","SF","SNr","SNc","STR"],
 "BRAINSTEM":   ["SC","SCsg","SCop","SCig","SCiw","SCdg","SCdw","SCzo","MRN","PAG","MB",
                 "APN","NOT","NPC","IC","ZI","RN","PPT","VTA","CS","CUN","RPF","P","PRNc",
                 "INC"],
}
# SCzo (46 units) and INC (26) are in regions.py BRAINSTEM_SET but were missing from the
# list above, so they were dropped silently. Still outside it, and therefore still absent:
# CLI (24) and MPT (22), which brainglobe puts in midbrain but regions.py does not call
# brainstem; ICc (19) and V (19) miss the 20-unit floor. SNr/SNc stay in basal ganglia.
# The SC layers are ONE structure sampled at different depths, so they are one panel:
# unit-weighted mean, SEM propagated across the parts.
SC_PARTS = ["SC","SCsg","SCop","SCig","SCiw","SCdg","SCdw","SCzo"]
# regions held out of the sort so they land in their block's LAST row
LAST_ROW = {"THALAMUS": ["VPLpc","VAL"]}
R2G = {r: g for g, rs in GROUP_REGIONS.items() for r in rs}
# NOT _art(): this cache is one THIS SCRIPT BUILDS when it is missing, and _art()
# falls back to the raw tree when no masked copy exists -- so a masked run would have
# rebuilt masked content straight over the raw product. A derived cache belongs in
# whichever tree its inputs came from, so it follows REVISION_OUT unconditionally.
RCACHE = str(_P(_cfg.REVISION_OUT) / "rem_pt_region_psth_matched.npz")
_P(_cfg.REVISION_OUT).mkdir(parents=True, exist_ok=True)
RC = {"font.family":"sans-serif", "font.sans-serif":["Arial","Liberation Sans"],
      "font.size":7, "axes.labelsize":7.5, "axes.titlesize":8, "axes.linewidth":.5,
      "xtick.major.width":.5, "ytick.major.width":.5, "xtick.major.size":2.2,
      "ytick.major.size":2.2, "xtick.labelsize":6.5, "ytick.labelsize":6.5,
      "legend.fontsize":6.5, "pdf.fonttype":42, "ps.fonttype":42,
      "mathtext.fontset":"custom", "mathtext.rm":"Arial", "mathtext.it":"Arial:italic",
      "figure.facecolor":"white", "axes.facecolor":"white",
      "axes.spines.top":False, "axes.spines.right":False}

def ensure_region_psth():
    """per-region wake/tonic/phasic population rate on ONE matched set of units:
    a unit enters only if it has all three conditions, so the three traces describe
    the same neurons and the panel carries a single n."""
    if os.path.exists(RCACHE):
        z = np.load(RCACHE, allow_pickle=True)
        return ({k: z[f"m_{k}"] for k in z["keys"]}, {k: z[f"s_{k}"] for k in z["keys"]},
                {k: int(z[f"n_{k}"]) for k in z["keys"]}, z["t"], list(z["regions"]))
    NP = pd.read_parquet(_art("rem_pt_neuron_psth.parquet"),
                         columns=["probe","cluster_ids","region","rem_class","bin_time",
                                  "fr","n_trials"])
    tg = np.sort(NP.bin_time.unique())
    NP["w"] = NP.n_trials.astype(float); NP["fw"] = NP.fr * NP.w
    per = (NP.groupby(["probe","cluster_ids","region","rem_class","bin_time"])
             [["fw","w"]].sum().reset_index())
    per["fr"] = per.fw / per.w
    keys = per[["probe","cluster_ids"]].drop_duplicates()
    W = pd.read_parquet(_art("psth_cache.parquet"),
                        columns=["probe","cluster_ids","state","stimulus","bin_time",
                                 "fr_hz"],
                        filters=[("probe","in", sorted(keys.probe.unique())),
                                 ("state","==","W")])
    tg = np.array(sorted(set(tg) & set(np.sort(W.bin_time.unique()))))
    W = W[W.bin_time.isin(tg)]
    Wper = (W.groupby(["probe","cluster_ids","bin_time"]).fr_hz.mean().rename("fr")
              .reset_index().merge(keys, on=["probe","cluster_ids"], how="inner")
              .merge(per[["probe","cluster_ids","region"]].drop_duplicates(),
                     on=["probe","cluster_ids"], how="left"))
    per = per[per.bin_time.isin(tg)]
    kT = set(map(tuple, per.loc[per.rem_class=="tonic",
                                ["probe","cluster_ids"]].drop_duplicates().to_numpy()))
    kP = set(map(tuple, per.loc[per.rem_class=="phasic",
                                ["probe","cluster_ids"]].drop_duplicates().to_numpy()))
    kW = set(map(tuple, Wper[["probe","cluster_ids"]].drop_duplicates().to_numpy()))
    keep = kT & kP & kW
    print(f"  matched set: {len(keep):,} units with all three conditions "
          f"(tonic {len(kT):,}, phasic {len(kP):,}, wake {len(kW):,})")
    def _k(d): return d[[(a,b) in keep for a,b in zip(d.probe, d.cluster_ids)]]
    per, Wper = _k(per), _k(Wper)
    frames = {"T": per[per.rem_class=="tonic"], "P": per[per.rem_class=="phasic"],
              "W": Wper}
    M, S, N = {}, {}, {}
    regions = sorted(set(per.region.dropna()))
    for c, d in frames.items():
        g = d.groupby(["region","bin_time"]).fr.agg(["mean","sem","size"]).reset_index()
        for r in regions:
            sr = g[g.region==r].set_index("bin_time").reindex(tg)
            M[f"{r}|{c}"] = sr["mean"].to_numpy(); S[f"{r}|{c}"] = sr["sem"].to_numpy()
            _sz = sr["size"].to_numpy(dtype=float)
            N[f"{r}|{c}"] = int(np.nanmax(_sz)) if np.isfinite(_sz).any() else 0
    np.savez_compressed(RCACHE, t=tg, regions=np.array(regions),
                        keys=np.array(list(M.keys())),
                        **{f"m_{k}": v for k,v in M.items()},
                        **{f"s_{k}": v for k,v in S.items()},
                        **{f"n_{k}": v for k,v in N.items()})
    return M, S, N, tg, regions

# ── per-unit metrics on the matched set ────────────────────────────────
K = pd.read_parquet(_art("rem_pt_classes.parquet"),
                    columns=["probe","cluster_ids","region","rem_class","is_ongoer",
                             "is_newcomer","pre","evk"])
K["family"] = K.region.map(R2G); K = K.dropna(subset=["family"]).copy()
_kk = (K.groupby(["probe","cluster_ids"]).rem_class.nunique() == 2)
_both = set(map(tuple, _kk[_kk].index.to_frame().to_numpy()))
K = K[[(a,b) in _both for a,b in zip(K.probe, K.cluster_ids)]]
K["inc"] = K.evk - K.pre
K["animal"] = K.probe.str.split("-").str[0]
CL = (K.groupby(["family","animal","probe","cluster_ids","rem_class"])
        .agg(pre=("pre","mean"), inc=("inc","mean"), ongoer=("is_ongoer","mean"),
             newcomer=("is_newcomer","mean")).reset_index())
XD = ensure_dpr().copy(); XD["family"] = XD.region.map(R2G)

# newcomers are out of panel a while their definition is being rebuilt: the criterion
# in build_rem_pt_classes.py accepted runs starting at t=0 rather than only after 100 ms,
# and the rate it produced was gated by how many units were silent for the whole
# pre-stimulus second, which differs between the sub-states.
# ── statistics come from the R mixed models, not from this file ───────────────
# Until 2026-11-02 every P drawn on this figure came from scipy.stats.ttest_1samp over
# animal-level differences: the data were collapsed to one paired value per animal
# before testing, nine tests carried no FDR, and none of it respected the nesting the
# paper's framework is built on. The fits now live in
# code/analysis/13_phasic_tonic_lmm.R:
#     log2(pre-stimulus FR) ~ rem_class + (rem_class | subject) + (1 | neuron_uid)
# with the richest non-singular random structure per family and BH-FDR across the five
# anatomical families. This figure reads the contrasts and draws them.
_PT_STATS = _P(_cfg.R_STATS) / "phasic_tonic" / "phasic_tonic_contrasts.csv"
if not _PT_STATS.exists():
    raise SystemExit(f"missing {_PT_STATS}\n  fit it first:\n"
                     "    python code/preprocessing/stage_phasic_tonic_for_r.py\n"
                     "    Rscript code/analysis/13_phasic_tonic_lmm.R")
_PT = pd.read_csv(_PT_STATS)

# panel-A measure key -> outcome in the contrasts table. "auc" comes from a different
# table and grain -- one AUROC per neuron per sub-state at MATCHED trial counts, so 369
# neurons rather than 265k neuron-trials -- but it is fitted by the same script and read
# the same way.
_PT_OUTCOME = {"pre": "prestim_log2fr", "inc": "evoked_increment",
               "ongoer": "ongoer_fraction", "auc": "auroc_matched"}


def stars(p):
    """House convention, identical to figS19_subcortical_cosine: a MARKER on the panel,
    never a number. The exact BH-FDR value lives in phasic_tonic_contrasts.csv."""
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def pt_n(outcome, family="ALL"):
    """(n_neurons, n_subjects) the model was actually fitted on."""
    r = _PT[(_PT.outcome == outcome) & (_PT.family == family)]
    if r.empty:
        return 0, 0
    return int(r.iloc[0].n_neurons), int(r.iloc[0].n_subjects)


def pt_stat(outcome, family="ALL"):
    """(q, b, df_label) for one contrast, or (nan, nan, "") when the model has none."""
    r = _PT[(_PT.outcome == outcome) & (_PT.family == family)]
    if r.empty:
        return float("nan"), float("nan"), ""
    r = r.iloc[0]
    return float(r.q_fdr), float(r.estimate), str(r.re_struct)


METRICS = [("pre","Pre-stimulus rate","Hz"), ("inc","Evoked increment","Hz"),
           ("ongoer","Ongoers","%"), ("auc","AUROC","")]
MIN_AN = 4

def levels_by_animal(fam, mk):
    """per-animal tonic and phasic VALUES, so the panel can show what the numbers are
    instead of only how far apart they are."""
    if mk == "auc":
        d = XD[XD.family == fam]
        if d.empty: return None
        g = d.groupby("animal").agg(tonic=("aucT","mean"), phasic=("aucP","mean"),
                                    k=("aucP","size"))
        g = g[g.k >= 3]
        return g[["tonic","phasic"]] if len(g) else None
    d = CL[CL.family == fam]
    g = d.pivot_table(index="animal", columns="rem_class", values=mk, aggfunc="mean")
    if not {"tonic","phasic"} <= set(g.columns): return None
    g = g[["tonic","phasic"]].dropna()
    if mk in ("ongoer","newcomer"): g = g*100
    return g if len(g) else None

def paired_by_animal(fam, mk):
    """per-animal (phasic - tonic) for one family and metric. animal-level, because
    units within an animal are not independent."""
    if mk == "auc":
        d = XD[XD.family == fam]
        if d.empty: return np.array([]), 0
        g = d.groupby("animal").agg(t=("aucT","mean"), p=("aucP","mean"),
                                    k=("aucP","size"))
        g = g[g.k >= 3]
        return (g.p - g.t).to_numpy(), len(g)
    d = CL[CL.family == fam]
    g = d.pivot_table(index="animal", columns="rem_class", values=mk, aggfunc="mean")
    if not {"tonic","phasic"} <= set(g.columns): return np.array([]), 0
    v = (g["phasic"] - g["tonic"]).dropna()
    if mk in ("ongoer","newcomer"): v = v*100
    return v.to_numpy(), len(v)

def boot(v, n=10000, seed=0):
    if len(v) < 3: return np.nan, np.nan
    rs = np.random.RandomState(seed)
    b = np.array([v[rs.randint(0,len(v),len(v))].mean() for _ in range(n)])
    return float(np.percentile(b,2.5)), float(np.percentile(b,97.5))

with mpl.rc_context(RC):
    for _k, _v in sorted(_PROV.items()):
        print(f"  [{_v:22s}] {_k}")
    M, S, N, tg, REGIONS = ensure_region_psth()

    # SC as one panel. Weighted by units so it is the same quantity the per-layer panels
    # showed; SEM combines as independent groups, sqrt(sum (n_i*sem_i)^2)/sum n_i.
    _scp = [r for r in SC_PARTS if r in REGIONS and N.get(f"{r}|T", 0) > 0]
    if _scp:
        for _c in ("W","T","P"):
            _m = np.array([M[f"{r}|{_c}"] for r in _scp], float)
            _s = np.array([S[f"{r}|{_c}"] for r in _scp], float)
            _w = np.repeat(np.array([[N.get(f"{r}|{_c}", 0)] for r in _scp], float),
                           _m.shape[1], axis=1)
            _w = np.where(np.isfinite(_m), _w, 0.0); _tot = _w.sum(0)
            _ok = _tot > 0; _den = np.where(_ok, _tot, 1.0)
            M[f"SC|{_c}"] = np.where(_ok, (_w*np.nan_to_num(_m)).sum(0)/_den, np.nan)
            S[f"SC|{_c}"] = np.where(_ok, np.sqrt(((_w*np.nan_to_num(_s))**2).sum(0))/_den,
                                     np.nan)
            N[f"SC|{_c}"] = int(sum(N.get(f"{r}|{_c}", 0) for r in _scp))
        REGIONS = [r for r in REGIONS if r not in _scp] + ["SC"]
        print(f"  SC pooled from {len(_scp)} layers ({', '.join(_scp)}): "
              f"{N['SC|T']:,} units")
    SM = 5
    def sm(v): return pd.Series(v).rolling(SM,center=True,min_periods=1).mean().to_numpy()
    pre_m = tg < 0
    FAMREG = {g: [r for r in GROUP_REGIONS[g] if r in REGIONS and N.get(f"{r}|T",0) >= 20]
              for g in GROUP_ORDER}
    FAMREG = {g: rs for g, rs in FAMREG.items() if rs}
    COND3 = [("W","wake",CC["W"]), ("T","tonic",PT["tonic"]), ("P","phasic",PT["phasic"])]

    NCOL = 6                      # widest a row may get; the panel pitch is fixed by it
    def grid_of(n):
        """row sizes, as even as the count allows: 9 -> 5+4, 15 -> 5+5+5, 12 -> 6+6.
        filling 6 and leaving a stub (6+3, 6+6+3, 6+6+4) made every block look
        unfinished."""
        nrow = max(1, int(np.ceil(n/NCOL)))
        return [n//nrow + (1 if i < n % nrow else 0) for i in range(nrow)]
    blocks = {g: len(grid_of(len(rs))) for g, rs in FAMREG.items()}

    # ── TWO PLATES, one letter sequence ──────────────────────────────────
    # 45 region panels on a single page leaves each one too small to read at print
    # size. Plate 1 is the measures row and the two largest families; plate 2 carries
    # the rest. Letters run A..F across both, so the pair reads as one figure.
    # ONE page, all five families: this is the submitted layout. The notebook
    # paginated B-C and D-F across two pages for screen reading.
    SPLIT  = [["CORTEX", "THALAMUS", "HIPPOCAMPUS", "BASAL_GANGLIA", "BRAINSTEM"]]
    SPLIT  = [[g for g in part if g in FAMREG] for part in SPLIT]
    SPLIT  = [part for part in SPLIT if part]
    LETTER = {g: chr(ord("B") + i) for i, g in enumerate([g for p in SPLIT for g in p])}

    FL = pd.read_parquet(_art("rem_pt_cluster_floor.parquet"))
    FL["family"] = FL.region.map(R2G)
    # the lead panel spans its OWN block, top to bottom. A constant 0.92 in left a
    # column of white under every multi-row family (3.5 in of it under thalamus); the
    # extent is read from the block's own panels, so it still cannot spill into the
    # family beneath.
    LEAD_H_IN = 0.92                    # floor, for a one-row family
    rows, summary, first_c = [], [], None

    for _fi, fams in enumerate(SPLIT):
        _nb = sum(blocks[g] for g in fams)
        _h  = (2.15 if _fi == 0 else 1.15) + 1.16*_nb + .42*len(fams)
        fig = plt.figure(figsize=(7.6, _h), dpi=600)   # print resolution (Science)
        # GAPS IN INCHES. hspace is a fraction of the MEAN row height, so the .66 that
        # gave a 1.1 in gap on the old five-family plate gives 2.2 in here, where a
        # plate holds two. Solve it for the gap instead:
        #   gap = A*hspace/(n + (n-1)*hspace)  ->  hspace = gap*n/(A - gap*(n-1))
        def _hs_for(gap_in, n, area_in):
            return gap_in*n/max(area_in - gap_in*(n-1), .5)
        _top = .44 if _fi == 0 else .82    # inches: panel A's titles / the legend strip
        _Ag  = (1 - _top/_h - .030)*_h     # drawable height, inches
        if _fi == 0:
            gs = gridspec.GridSpec(2, 1,
                                   height_ratios=[1.25, 1.02*_nb + .30*len(fams)],
                                   hspace=_hs_for(.72, 2, _Ag), top=1 - _top/_h,
                                   bottom=.030, left=.090, right=.985)
            blk = gs[1]
        else:                       # no measures row; the top strip carries the legend
            gs = gridspec.GridSpec(1, 1, top=1 - _top/_h, bottom=.030,
                                   left=.090, right=.985)
            blk = gs[0]

        if _fi == 0:
            # ── A · all animals together, one paired panel per measure ───────────
            # NOT split by family: 5 measures x 5 families was 25 dumbbells to decode. pooled,
            # each measure is one paired plot -- the motif used elsewhere in this notebook.
            gb = gridspec.GridSpecFromSubplotSpec(1, len(METRICS), subplot_spec=gs[0], wspace=.52)
            summary = []
            for mi, (mk, mlab, unit) in enumerate(METRICS):
                ax = fig.add_subplot(gb[mi])
                if mk == "auc":
                    g = (XD.groupby("animal").agg(tonic=("aucT","mean"), phasic=("aucP","mean"),
                                                  k=("aucP","size")))
                    g = g[g.k >= 3][["tonic","phasic"]]
                else:
                    g = (CL.pivot_table(index="animal", columns="rem_class", values=mk,
                                        aggfunc="mean")[["tonic","phasic"]].dropna())
                    if mk in ("ongoer","newcomer"): g = g*100
                if len(g) < 3:
                    ax.axis("off"); continue
                for _, rr in g.iterrows():
                    up = rr.phasic > rr.tonic
                    ax.plot([0, 1], [rr.tonic, rr.phasic], "-",
                            color=PT["phasic"] if up else PT["tonic"], lw=.7, alpha=.45,
                            zorder=1)
                    ax.plot([0, 1], [rr.tonic, rr.phasic], ".", color="#9A9AA2", ms=2.4,
                            zorder=2)
                mt, mp = float(g.tonic.mean()), float(g.phasic.mean())
                d = (g.phasic - g.tonic).to_numpy()
                lo, hi = boot(d)
                pv, _b, _re = pt_stat(_PT_OUTCOME.get(mk, ""))   # q from the LMM/GLMM
                ax.plot([0, 1], [mt, mp], "-", color="#1A1A1A", lw=1.8, zorder=4)
                ax.plot([0], [mt], "o", ms=5.0, color=PT["tonic"], mec="w", mew=.9, zorder=5)
                ax.plot([1], [mp], "o", ms=5.0, color=PT["phasic"], mec="w", mew=.9, zorder=5)
                ax.set_xticks([0, 1]); ax.set_xticklabels(["tonic", "phasic"], fontsize=6.4,
                                                          fontweight="bold")
                for lb, cc_ in zip(ax.get_xticklabels(), ["tonic","phasic"]):
                    lb.set_color(PT[cc_])
                ax.set_xlim(-.34, 1.34)
                sig = pv < .05
                ax.set_title(f"{mlab}" + (f"\n({unit})" if unit else "\n"), loc="left",
                             fontsize=6.8, fontweight="bold", pad=14)
                if mk == "pre":
                    pass
                # uniform styling: the P value already carries the result, and greying the
                # non-significant ones made them look like a different class of measurement
                ax.text(0, 1.012, f"{mp-mt:+.3f} · {len(g)} animals · "
                        + (stars(pv) if np.isfinite(pv) else "no model"),
                        transform=ax.transAxes, ha="left", va="bottom", fontsize=5.8,
                        color="#111", fontweight="bold")
                ax.grid(axis="y", alpha=.12); ax.tick_params(labelsize=6.0)
                summary.append(dict(measure=mlab, tonic=mt, phasic=mp, diff=mp-mt,
                                    lo=lo, hi=hi, animals=len(g), p=pv))
            _pb = fig.axes[0].get_position()
            fig.text(.012, _pb.y1 + .026, "A", fontsize=10, fontweight="bold", va="bottom")

        # ── B.. · a family baseline panel, then its regions ───────────────
        # rows are left-aligned and balanced: families have 9/15/4/5/12 panels, which
        # grid_of() splits 5+4 / 5+5+5 / 4 / 5 / 6+6.
        gc = gridspec.GridSpecFromSubplotSpec(
            len(fams), 1, subplot_spec=blk,
            height_ratios=[blocks[g] for g in fams],
            hspace=_hs_for(.78, len(fams), blk.get_position(fig).height*_h))
        for gi, g in enumerate(fams):
            rs = FAMREG[g]
            vals = []
            for r in rs:
                b_t = float(np.nanmean(M[f"{r}|T"][pre_m]))
                b_p = float(np.nanmean(M[f"{r}|P"][pre_m]))
                vals.append((r, b_p - b_t))
                rows.append(dict(family=GROUP_LABELS[g], region=r, floor_shift=b_p-b_t,
                                 n=N[f"{r}|T"]))
            order = [r for r, _ in sorted(vals, key=lambda x: -x[1])]
            _held = [r for r in LAST_ROW.get(g, []) if r in order]
            order = [r for r in order if r not in _held] + _held
            sizes = grid_of(len(order)); nrow = len(sizes)
            slot  = [(ri, ci) for ri, w_ in enumerate(sizes) for ci in range(w_)]
            LEADW = 3                       # fine columns reserved for the baseline panel
            # the pitch is THIS family's row width, so the grid fills the block instead
            # of leaving the unused sixth column cortex and thalamus carried
            sub = gridspec.GridSpecFromSubplotSpec(
                nrow, LEADW + 2*max(sizes), subplot_spec=gc[gi],
                hspace=.92, wspace=1.05)

            # placeholder only: read the reserved x-range, then place the real axes at a
            # FIXED height so it does not grow with the number of PSTH rows in the family
            _ph = fig.add_subplot(sub[:, 0:LEADW]); _pp = _ph.get_position(); _ph.remove()
            LEAD_X0, LEAD_W = _pp.x0, _pp.width

            for k, r in enumerate(order):
                prow, pcol = slot[k]                  # `col` is a colour further down
                c0 = LEADW + 2*pcol                   # left-aligned; a short row simply
                                                      # ends early
                ax = fig.add_subplot(sub[prow, c0:c0+2])
                base = {}
                for c, lab, col in COND3:
                    m = M.get(f"{r}|{c}"); s_ = S.get(f"{r}|{c}")
                    if m is None or not np.isfinite(m).any(): continue
                    m2, s2 = sm(m), sm(s_)
                    ax.plot(tg*1000, m2, color=col, lw=1.0, zorder=4)
                    ax.fill_between(tg*1000, m2-s2, m2+s2, color=col, alpha=.18, lw=0,
                                    zorder=2)
                    base[c] = float(np.nanmean(m[pre_m]))
                    ax.axhline(base[c], color=col, ls=(0,(2,2)), lw=.55, zorder=1)
                ax.axvline(0, color="#333", ls="--", lw=.6, alpha=.6)
                ax.set_xlim(-200, 500); ax.set_xticks([-200, 0, 200, 400])
                d_ = base["P"] - base["T"]
                # d_ is the phasic floor minus the tonic floor for this region
                ax.set_title(f"{r}\n$n$ = {N[f'{r}|T']} · Δ{d_:+.2f} Hz", loc="left",
                             fontsize=5.6, fontweight="bold", color=GROUP_COLORS[g],
                             pad=2.5, linespacing=1.35)
                ax.tick_params(labelsize=5.0, length=1.6, pad=1)
                if pcol == 0: ax.set_ylabel("Hz", fontsize=5.6, labelpad=1)
                if not (prow+1 < nrow and pcol < sizes[prow+1]):   # nothing below it
                    ax.set_xlabel("ms", fontsize=5.6, labelpad=1)
                ax.grid(alpha=.09)

            # ── the family's baseline, per animal ───────────────────────────────
            # marginal views (violins, ECDFs) put the two sub-states almost on top of each
            # other: a ~1.5 Hz shift is nothing against a unit distribution spanning three
            # decades. the effect only reads because the data are PAIRED, so show the pairing
            # -- one line per animal, which is also exactly what the P value tests.
            _blk = fig.axes[-len(order):]
            _y0 = min(a_.get_position().y0 for a_ in _blk)
            _y1 = max(a_.get_position().y1 for a_ in _blk)
            _hf = max(LEAD_H_IN/_h, _y1 - _y0)
            axL = fig.add_axes([LEAD_X0, _y1 - _hf, LEAD_W, _hf])
            if first_c is None: first_c = axL
            d = FL[FL.family == g]
            pa = d.groupby("animal")[["tonic","phasic"]].mean().dropna()
            for _, rr in pa.iterrows():
                up = rr.phasic > rr.tonic
                axL.plot([0, 1], [rr.tonic, rr.phasic], "-",
                         color=PT["phasic"] if up else PT["tonic"], lw=.8, alpha=.55,
                         zorder=2)
                axL.plot([0, 1], [rr.tonic, rr.phasic], ".", color="#9A9AA2", ms=2.6,
                         zorder=3)
            mt, mp = float(pa.tonic.mean()), float(pa.phasic.mean())
            dd = (pa.phasic - pa.tonic).to_numpy()
            pv, _b, _re = pt_stat("baseline_log2fr", g)       # q from the per-family LMM
            axL.plot([0, 1], [mt, mp], "-", color=GROUP_COLORS[g], lw=2.2, zorder=5)
            axL.plot([0], [mt], "o", ms=4.6, color=PT["tonic"], mec="w", mew=.8, zorder=6)
            axL.plot([1], [mp], "o", ms=4.6, color=PT["phasic"], mec="w", mew=.8, zorder=6)
            axL.set_xticks([0, 1]); axL.set_xticklabels(["tonic", "phasic"], fontsize=6.2,
                                                        fontweight="bold")
            for lb, cc_ in zip(axL.get_xticklabels(), ["tonic","phasic"]):
                lb.set_color(PT[cc_])
            axL.set_xlim(-.30, 1.30)
            axL.set_ylabel("baseline (Hz)", fontsize=6.2)
            axL.tick_params(labelsize=5.8, length=1.6, pad=1)
            axL.grid(axis="y", alpha=.12)
            axL.spines[["top","right"]].set_visible(False)
            axL.set_title(f"{GROUP_LABELS[g]}", loc="left", fontsize=8.5, fontweight="bold",
                          color=GROUP_COLORS[g], pad=23)
            # the dots already give the rates; keep the header inside the panel width
            _nar = sum(len(_scp) if r == "SC" else 1 for r in rs)
            # The drawn traces use the MATCHED set (a unit needs wake, tonic and phasic,
            # because the wake trace is plotted for context). The LMM needs no wake
            # condition and fits every tonic/phasic trial in the family, so its n is
            # larger. Both are printed: a statistic beside an n that did not produce it
            # is the kind of thing a reader is entitled to be able to check.
            _nq, _nsq = pt_n("baseline_log2fr", g)
            axL.text(0, 1.015, f"{len(d):,} units · {_nar} regions\n"
                     f"{len(pa)} animals · " + stars(pv)
                     + (f"\n(LMM: {_nq:,} neurons, {_nsq} animals)" if _nq else ""),
                     transform=axL.transAxes, ha="left", va="bottom", fontsize=5.6,
                     color="#111", linespacing=1.45, fontweight="bold")

            # the letter sits level with the family name, in the left gutter
            fig.text(.012, axL.get_position().y1 + 23/72/_h, LETTER[g], fontsize=10,
                     fontweight="bold", va="bottom")

        # level with the family name (same 23 pt offset its title uses), so the legend
        # reads as part of the block header instead of sitting on the first row's titles
        _pc = blk.get_position(fig)
        fig.legend(handles=[Line2D([],[],color=col,lw=1.4,label=lab) for _,lab,col in COND3]
                   + [Line2D([],[],color="#777",lw=.6,ls=(0,(2,2)),label="own floor")],
                   fontsize=6.2, frameon=False, ncol=4, loc="lower center",
                   bbox_to_anchor=(.58, _pc.y1 + 23/72/_h))

        png = FIG_DIR / "figS27_phasic_tonic.png"
        pdf = FIG_DIR / "figS27_phasic_tonic.pdf"
        fig.savefig(png, dpi=300, bbox_inches="tight")
        fig.savefig(pdf, bbox_inches="tight")
        print(f"\nSaved: {png}\nSaved: {pdf}")
    RG = pd.DataFrame(rows)

SM_ = pd.DataFrame(summary)
print("\npanel A · all animals pooled (tonic -> phasic)")
print(SM_.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
hit = SM_[SM_.p < .05]
print(f"\nmeasures reaching P<0.05 across animals: {len(hit)}/{len(SM_)}")
print(f"\nregion panels · floor higher in phasic in {(RG.floor_shift>0).sum()}/{len(RG)} "
      f"regions (median {RG.floor_shift.median():+.2f} Hz)")
print(RG.sort_values("floor_shift").head(5).to_string(index=False,
      float_format=lambda v: f"{v:+.2f}"))
print(RG.sort_values("floor_shift").tail(5).to_string(index=False,
      float_format=lambda v: f"{v:+.2f}"))
