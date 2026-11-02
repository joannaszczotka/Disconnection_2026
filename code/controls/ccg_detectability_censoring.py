#!/usr/bin/env python
# %% ═══ CONTROL — is the brainstem E/I balance a trough-detectability artifact? ═══
"""Detectability control for the brainstem E/I CCG classification.

Supersedes the decimation control (ccg_rate_decimation.py) as the primary answer to the
reviewer's rate-bias concern. See THE PROBLEM WITH DECIMATION below for why.

THE CONCERN (raised in review). P(labelled inhibitory) climbs from 1.1% in the slowest
wake-rate decile to 92% in the fastest. If a fast unit is simply easier to call
inhibitory, the inhibitory majority is a property of the detector, not of the brainstem.

THE MECHANISM, STATED EXACTLY. A CCG bin counts coincidences, so it is bounded below by
zero. Write

    lambda = n_a * n_b * BIN / T          # expected coincidences per 1 ms bin

for an independent pair over a recording of length T. A trough can remove at most lambda
counts from a bin, and the flank SD is of order sqrt(lambda), so the deepest trough any
pair can express is of order -sqrt(lambda) in z. A pair with sqrt(lambda) < thr_neg
therefore CANNOT yield an inhibitory label whatever its biology, while a peak has no
ceiling and is never censored this way. That asymmetry is the bias, and it is a function
of spike count -- i.e. of firing rate.

  The -sqrt(lambda) envelope is an approximation, not a law: subsampling and burstiness
  make the flanks sub-Poisson, which shrinks the SD and inflates z. Measured on the
  production peaks it holds for 96% of negative peaks. It is used here only to define the
  sufficiency cut, never to reject an individual pair.

THE PROBLEM WITH DECIMATION. Equalising spike counts downward (TARGET=5000) drives
lambda to ~2.7, i.e. BELOW the censoring point for every pair in the dataset, so that
control returns ~5% inhibitory on any input and answers nothing. Keeping lambda above the
floor while decimating is possible but needs TARGET ~ 35,000, which retains only the
already-fast units -- the very population in question. Conditioning is the better
instrument, so this script conditions.

WHAT IT DOES. Three analyses, all pure reads of products that already exist (the cached
spike trains and the stored pass-1 peaks). No CCG is recomputed and nothing is launched.

  D0  Censoring diagnostic. lambda per pair; the fraction of pairs that cannot reach
      thr_neg, overall, per insertion and per source region. The excitatory comparison is
      reported alongside to show the asymmetry.

  A1  Composition on the uncensored subset. Restrict to pairs with lambda >= thr_neg**2,
      refit the 99th-percentile thresholds WITHIN that subset, and reclassify through the
      unchanged classify() from the producer. This estimates the inhibitory fraction in a
      regime where both signs are physically reachable.

  A2  Does source firing rate still predict connection sign once detectability is
      conditioned on? Logistic regression of sign on log(rate_source) and log(lambda),
      with SEs clustered by insertion. A rate coefficient that survives conditioning on
      lambda is biological; one that collapses was detectability.

  python code/controls/ccg_detectability_censoring.py

Writes: <SHARED_REVISION_OUT>/brainstem_ei_censoring/
"""
import os, sys, glob, pickle, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]              # code/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "preprocessing"))
import config as _cfg
import build_ei_labels_ccg as B

OUT_DIR = Path(os.environ.get("EI_CENSOR_OUT_DIR",
                _cfg.SHARED_REVISION_OUT / "brainstem_ei_censoring"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# production thresholds, as stated in the producer header and the Methods paragraph
THR_POS = float(os.environ.get("THR_POS", "19.44"))
THR_NEG = float(os.environ.get("THR_NEG", "9.68"))
SRC_DIR = Path(os.environ.get("EI_OUT_DIR",
                _cfg.SHARED_REVISION_OUT / "brainstem_ei_lozano_v2"))
_SUFFIX = f"_spikes_{B._REGKEY}.pkl"
T0 = time.time()


def unit_table():
    """Per-unit spike count, region, depth and recording length, from the caches.

    The spike trains themselves are not retained: only counts are needed downstream, and
    holding 77 insertions of them at once is several GB for no reason.
    """
    cen = pd.read_csv(B.CENSUS)
    keep = set(cen.loc[cen.n_brainstem_units >= B.MIN_CENSUS_UNITS, "insertion"])
    rows, meta = [], {}
    for c in sorted(Path(B.CACHE_DIR).glob(f"*{_SUFFIX}")):
        sep = c.name.replace(_SUFFIX, "")
        if sep not in keep:
            continue
        d = pickle.load(open(c, "rb"))
        allt = np.concatenate([v for v in d["units"].values()])
        T = float(allt.max() - allt.min())
        for cid, ts in d["units"].items():
            rows.append((sep, cid, len(ts), T, d["region"][cid]))
        meta[sep] = dict(sep=sep, region=d["region"], T=T)
    u = pd.DataFrame(rows, columns=["sep", "cid", "n", "T", "region"])
    u["rate_hz"] = u.n / u["T"]
    return u, meta


def pair_table(u):
    """Stored pass-1 peaks joined to lambda and to the SOURCE neuron's rate.

    Source/target follow the producer's own convention (lag > 0 => a drives b), so the
    rate tested here is the rate of the neuron whose label is at stake.
    """
    n = {(r.sep, r.cid): r.n for r in u.itertuples()}
    rt = {(r.sep, r.cid): r.rate_hz for r in u.itertuples()}
    rg = {(r.sep, r.cid): r.region for r in u.itertuples()}
    Tm = u.groupby("sep")["T"].first().to_dict()
    frames = []
    for f in sorted(glob.glob(str(SRC_DIR / f"*_corr_{B._REGKEY}.parquet"))):
        sep = Path(f).name.replace(f"_corr_{B._REGKEY}.parquet", "")
        if sep not in Tm:
            continue
        x = pd.read_parquet(f)
        if not len(x):
            continue
        x["sep"] = sep
        na = np.array([n.get((sep, a), 0) for a in x.a], float)
        nb = np.array([n.get((sep, b), 0) for b in x.b], float)
        x["lam"] = na * nb * B.BIN / Tm[sep]
        src = np.where(x.lag > 0, x.a, x.b)
        x["source"] = src
        x["rate_src"] = [rt.get((sep, s), np.nan) for s in src]
        x["region_src"] = [rg.get((sep, s), "?") for s in src]
        frames.append(x)
    return pd.concat(frames, ignore_index=True)


def d0(p):
    print("\n" + "=" * 78)
    print("D0  CENSORING DIAGNOSTIC")
    print("=" * 78)
    p = p.copy()
    p["can_inh"] = np.sqrt(p.lam) >= THR_NEG
    tot = len(p)
    print(f"  pairs {tot:,} | lambda  p25 {p.lam.quantile(.25):.1f}  "
          f"median {p.lam.median():.1f}  p75 {p.lam.quantile(.75):.1f}")
    print(f"  inhibition-censored (sqrt(lambda) < thr_neg={THR_NEG}): "
          f"{100*(~p.can_inh).mean():.1f}% of pairs")
    print(f"  excitation-censored: 0.0% -- a peak has no ceiling (this is the asymmetry)")

    print("\n  by SOURCE region (>=200 pairs):")
    g = (p.groupby("region_src")
           .agg(pairs=("lam", "size"), med_lam=("lam", "median"),
                censored=("can_inh", lambda s: 100 * (~s).mean()))
           .query("pairs >= 200").sort_values("censored"))
    for r, row in g.iterrows():
        print(f"    {r:<10} n={int(row.pairs):>7,}  median lambda {row.med_lam:>8.1f}  "
              f"censored {row.censored:>5.1f}%")

    ins = (p.groupby("sep")["can_inh"].apply(lambda s: 100 * (~s).mean())
             .sort_values(ascending=False))
    print(f"\n  per insertion: censored% ranges {ins.min():.0f}% - {ins.max():.0f}% "
          f"(median {ins.median():.0f}%); {int((ins > 99).sum())} of {len(ins)} "
          f"insertions are >99% censored")
    p.to_parquet(OUT_DIR / "pairs_with_lambda.parquet")
    g.to_csv(OUT_DIR / "D0_censoring_by_region.csv")
    return p


def a1(p, meta):
    print("\n" + "=" * 78)
    print("A1  COMPOSITION ON THE UNCENSORED SUBSET")
    print("=" * 78)
    cut = THR_NEG ** 2
    sub = p[p.lam >= cut]
    print(f"  sufficiency cut lambda >= thr_neg^2 = {cut:.1f}  ->  "
          f"{len(sub):,} of {len(p):,} pairs ({100*len(sub)/len(p):.1f}%)")
    if not len(sub):
        print("  nothing passes the cut; A1 cannot be estimated"); return None
    tp = np.percentile(sub.loc[sub.zpk > 0, "zpk"], B.SIG_PCTL)
    tn = np.percentile(sub.loc[sub.zpk < 0, "zpk"].abs(), B.SIG_PCTL)
    print(f"  thresholds refit WITHIN the subset: +{tp:.2f} / -{tn:.2f}   "
          f"(production +{THR_POS} / -{THR_NEG})")

    sub_dir = OUT_DIR / "uncensored_labels"; sub_dir.mkdir(exist_ok=True)
    saved, B.OUT_DIR = B.OUT_DIR, sub_dir
    try:
        for sep, grp in sub.groupby("sep"):
            try:
                B.classify(meta[sep], grp, tp, tn)
            except Exception as ex:
                print(f"    CLS ERROR {sep}: {ex}")
    finally:
        B.OUT_DIR = saved

    labs = [pd.read_csv(f) for f in sorted(glob.glob(str(sub_dir / "*_neuron_labels.csv")))]
    labs = [d for d in labs if len(d)]
    if not labs:
        print("  no labels produced"); return None
    A = pd.concat(labs, ignore_index=True).drop_duplicates(["sep", "source"])
    ne = int((A.ei == "excitatory").sum()); ni = int((A.ei == "inhibitory").sum())
    print(f"\n  UNCENSORED:  {ne} exc / {ni} inh / {int((A.ei=='ambiguous').sum())} amb"
          f"  =  {100*ni/max(ne+ni,1):.1f}% inhibitory")
    print(f"  production:  394 exc / 574 inh                  =  59.3% inhibitory")
    print("\n  by region (>=15 labelled):")
    for r, g in A.groupby("region"):
        n_i = int((g.ei == "inhibitory").sum()); n_e = int((g.ei == "excitatory").sum())
        if n_i + n_e >= 15:
            print(f"    {r:<10} n={n_i+n_e:>4}  {100*n_i/(n_i+n_e):>5.1f}% inh")
    A.to_csv(OUT_DIR / "A1_uncensored_neuron_labels.csv", index=False)
    return A


def a2(p):
    print("\n" + "=" * 78)
    print("A2  DOES SOURCE RATE STILL PREDICT SIGN, GIVEN DETECTABILITY?")
    print("=" * 78)
    sig = p[(p.zpk >= THR_POS) | (p.zpk <= -THR_NEG)].copy()
    sig["inh"] = (sig.zpk < 0).astype(int)
    sig = sig[(sig.rate_src > 0) & (sig.lam > 0)].dropna(subset=["rate_src", "lam"])
    print(f"  significant connections: {len(sig):,} "
          f"({int(sig.inh.sum()):,} inhibitory)")
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        print("  statsmodels unavailable; skipping"); return None
    sig["log_rate"] = np.log10(sig.rate_src)
    sig["log_lam"] = np.log10(sig.lam)
    out = {}
    for name, formula in [("rate alone", "inh ~ log_rate"),
                          ("rate + detectability", "inh ~ log_rate + log_lam")]:
        try:
            m = smf.logit(formula, data=sig).fit(disp=0, cov_type="cluster",
                                                 cov_kwds={"groups": sig.sep})
            b, se, pv = m.params["log_rate"], m.bse["log_rate"], m.pvalues["log_rate"]
            out[name] = (b, se, pv)
            print(f"  {name:<22} log_rate beta = {b:+.3f} (SE {se:.3f}, p={pv:.2g})"
                  f"   OR per 10x rate = {np.exp(b):.2f}")
        except Exception as ex:
            print(f"  {name:<22} failed: {ex}")
    if len(out) == 2:
        b0 = out["rate alone"][0]; b1 = out["rate + detectability"][0]
        print(f"\n  rate coefficient retained after conditioning: {100*b1/b0:.0f}% "
              f"({b0:+.3f} -> {b1:+.3f})")

    # ── stratified version ──────────────────────────────────────────────────────
    # The linear term above is not clean: lambda = n_a*n_b*BIN/T CONTAINS the source
    # neuron's own spike count, so log_lam and log_rate share a term and the adjusted
    # coefficient is pulled past zero by collinearity rather than by the data. Binning
    # on lambda and testing rate WITHIN bins compares like with like and does not put
    # the shared term on the right-hand side.
    print("\n  stratified by lambda decile (rate split at the within-stratum median):")
    sig["lam_bin"] = pd.qcut(sig.log_lam, 10, labels=False, duplicates="drop")
    rows, num, den = [], 0.0, 0.0
    for b, g in sig.groupby("lam_bin"):
        if len(g) < 40:
            continue
        hi = g.rate_src > g.rate_src.median()
        a, bb = int(g.inh[hi].sum()), int((~g.inh.astype(bool))[hi].sum())
        c, d = int(g.inh[~hi].sum()), int((~g.inh.astype(bool))[~hi].sum())
        n = a + bb + c + d
        if min(a + bb, c + d) == 0:
            continue
        p_hi, p_lo = a / max(a + bb, 1), c / max(c + d, 1)
        num += a * d / n; den += bb * c / n            # Mantel-Haenszel accumulators
        rows.append((b, n, g.lam.median(), p_lo, p_hi))
        print(f"    lam decile {int(b)}  n={n:>5}  median lambda {g.lam.median():>9.1f}  "
              f"P(inh) slow {p_lo:.2f} -> fast {p_hi:.2f}")
    if den > 0:
        mh = num / den
        print(f"\n  Mantel-Haenszel common OR (fast vs slow source, lambda held): {mh:.2f}")
        print(f"  unstratified OR for the same split: "
              f"{np.exp(out['rate alone'][0]):.2f} per 10x rate")
        print("  -> an OR near 1 means the rate association was detectability, not biology")
        pd.DataFrame(rows, columns=["lam_bin", "n", "median_lambda",
                                    "P_inh_slow", "P_inh_fast"]).to_csv(
            OUT_DIR / "A2_stratified.csv", index=False)
    sig.to_parquet(OUT_DIR / "A2_significant_with_rate.parquet")
    return out


def main():
    print(f"reading caches and stored peaks from {SRC_DIR}", flush=True)
    u, meta = unit_table()
    print(f"  units {len(u):,} across {u.sep.nunique()} insertions "
          f"({(time.time()-T0)/60:.1f}m)", flush=True)
    p = pair_table(u)
    print(f"  pairs {len(p):,} ({(time.time()-T0)/60:.1f}m)", flush=True)
    p = d0(p)
    a1(p, meta)
    a2(p)
    print(f"\nwrote {OUT_DIR}")
    print(f"done in {(time.time()-T0)/60:.1f}m")


if __name__ == "__main__":
    main()
