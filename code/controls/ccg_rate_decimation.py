#!/usr/bin/env python
# %% ═══ CONTROL — is the brainstem E/I balance a spike-count detection bias? ═══
"""Detection-bias control for the brainstem E/I CCG classification.

HARVESTED INTO THE REPO. Provenance: revision/rev_B_ccg_decimate_control.py.

THE CONCERN (raised in review). Inhibitory neurons fire ~16x faster than excitatory ones
in our labelled set, and P(labelled inhibitory) climbs from 1.1% in the slowest wake-rate
decile to 92% in the fastest. A fast unit contributes more spike coincidences, so it may
simply be easier to detect a significant CCG trough for it. If so, the 58/40 inhibitory
majority is a property of the detector, not of the brainstem.

THE TEST. Equalise the thing that drives detectability -- spike count -- and redo the
classification unchanged. Every unit with >= TARGET spikes is randomly decimated to
EXACTLY TARGET spikes; units below are dropped. Spike count is then constant across the
population by construction, so any residual rate dependence of the labels cannot come
from differences in the number of coincidences available.

Everything else is identical to build_ei_labels_ccg.py -- the same cached spike trains,
pair rules, jitter correction, prominence, percentile thresholds and Lozano exclusions
are imported from that module rather than re-implemented, so the two runs differ in the
decimation step and nothing else.

Thresholds are recomputed on the decimated distribution: the 99th-percentile rule fixes
the FRACTION of pairs that pass, so the question this answers is WHICH pairs pass, and
whether that still tracks firing rate.

TWO BUGS FIXED ON HARVEST (2026-10-30). The scratch version imported the stale scratch
copy of the producer, and globbed the PRE-REGKEY spike cache `*_spikes.pkl`. Those
pickles were written before superior colliculus and the pontine/medullary nuclei were
added to BRAINSTEM_SET, so the "control" ran on a materially different and smaller unit
set than the result it controls -- Krapotkin day2 alone goes 10 -> 140 units between the
two cache generations. Its claim that "the two runs differ in the decimation step and
nothing else" was therefore false as written. It now imports the repo producer and keys
the cache the same way the producer does, and refuses to run on a stale cache rather than
silently mixing generations.

  CONSEQUENCE: the existing brainstem_ei_decimate_T5000 / _T25000 outputs predate this
  fix and are NOT comparable to the current labels. They need a rerun before they can be
  cited. (T5000 also only ever completed 2 of the eligible insertions.)

  python code/controls/ccg_rate_decimation.py                      # TARGET=5000, all
  TARGET=2000 N_INSERTIONS=20 python code/controls/ccg_rate_decimation.py   # cheaper

Writes: <SHARED_REVISION_OUT>/brainstem_ei_decimate_T<TARGET>/
"""
import os, sys, glob, time, pickle
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]              # code/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "preprocessing"))
import config as _cfg
import build_ei_labels_ccg as B          # the repo producer, not the scratch copy

TARGET   = int(os.environ.get("TARGET", "5000"))
N_INSERT = int(os.environ.get("N_INSERTIONS", "0"))     # 0 = all
SEED     = int(os.environ.get("SEED", "0"))
OUT_DIR  = Path(os.environ.get("EI_DECIMATE_OUT_DIR",
                 _cfg.SHARED_REVISION_OUT / f"brainstem_ei_decimate_T{TARGET}"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
T0 = time.time()

_SUFFIX = f"_spikes_{B._REGKEY}.pkl"    # same key the producer writes under


def decimate(units, rng):
    """Random subsample without replacement to exactly TARGET spikes; drop units below."""
    out = {}
    for cid, ts in units.items():
        if len(ts) < TARGET:
            continue
        idx = rng.choice(len(ts), TARGET, replace=False)
        out[cid] = np.sort(ts[idx])
    return out


def main():
    cen = pd.read_csv(B.CENSUS)
    keep = set(cen.loc[cen.n_brainstem_units >= B.MIN_CENSUS_UNITS, "insertion"])
    caches = sorted(Path(B.CACHE_DIR).glob(f"*{_SUFFIX}"))
    caches = [c for c in caches if c.name.replace(_SUFFIX, "") in keep]
    if not caches:
        raise SystemExit(
            f"no spike caches matched *{_SUFFIX} in {B.CACHE_DIR}.\n"
            f"The region set changed, so the cache key changed with it. Run the producer "
            f"first (python code/preprocessing/build_ei_labels_ccg.py) -- do NOT fall back "
            f"to the unkeyed *_spikes.pkl pickles, which hold the pre-SC unit set.")

    # biggest insertions first: they dominate both the pair count and the runtime
    sizes = [(cen.loc[cen.insertion == c.name.replace(_SUFFIX, ""),
                      "n_brainstem_units"].max(), c) for c in caches]
    caches = [c for _, c in sorted(sizes, key=lambda t: -t[0])]
    if N_INSERT:
        caches = caches[:N_INSERT]
    print(f"TARGET={TARGET} spikes/unit | {len(caches)} insertions | regkey {B._REGKEY} | "
          f"workers={B.N_WORKERS}\n", flush=True)

    rng = np.random.default_rng(SEED)
    corrs, datas, stats = {}, {}, []
    for i, c in enumerate(caches, 1):
        sep = c.name.replace(_SUFFIX, "")
        cp = OUT_DIR / f"{sep}_corr_{B._REGKEY}.parquet"
        data = pickle.load(open(c, "rb"))
        n_before = len(data["units"])
        data["units"] = decimate(data["units"], rng)
        data["sep"] = sep
        datas[sep] = data
        if cp.exists():
            corrs[sep] = pd.read_parquet(cp)
        else:
            saved, B.OUT_DIR = B.OUT_DIR, OUT_DIR      # steer pass1's write target
            try:
                corrs[sep] = B.pass1_corr(data)
            finally:
                B.OUT_DIR = saved
        stats.append(dict(sep=sep, units_before=n_before, units_after=len(data["units"]),
                          pairs=len(corrs[sep])))
        print(f"  [{i}/{len(caches)}] {sep}: {n_before}->{len(data['units'])} units, "
              f"{len(corrs[sep])} pairs  ({(time.time()-T0)/60:.1f}m)", flush=True)

    allc = pd.concat(corrs.values(), ignore_index=True)
    tp = np.percentile(allc.loc[allc.zpk > 0, "zpk"], B.SIG_PCTL)
    tn = np.percentile(allc.loc[allc.zpk < 0, "zpk"].abs(), B.SIG_PCTL)
    print(f"\nthresholds on DECIMATED corrected peaks (pooled {len(allc):,}): "
          f"+{tp:.2f} / -{tn:.2f}   (undecimated: +19.44 / -9.68)\n", flush=True)

    saved, B.OUT_DIR = B.OUT_DIR, OUT_DIR
    try:
        for sep, d in datas.items():
            try:
                B.classify(d, corrs[sep], tp, tn)
            except Exception as ex:
                print(f"  CLS ERROR {sep}: {ex}", flush=True)
    finally:
        B.OUT_DIR = saved

    # Restrict to the insertions THIS run classified, for the same reason the producer
    # does: a stale per-sep file from an earlier TARGET or an insertion that has since
    # dropped below the census gate must not leak into the pooled file.
    _keep = {f"{sep}_neuron_labels.csv" for sep in datas}
    labs = [pd.read_csv(f) for f in sorted(glob.glob(str(OUT_DIR / "*_neuron_labels.csv")))
            if os.path.basename(f) in _keep]
    pd.DataFrame(stats).to_csv(OUT_DIR / "decimation_stats.csv", index=False)
    if labs:
        A = pd.concat(labs, ignore_index=True)
        A.to_csv(OUT_DIR / "ALL_neuron_labels.csv", index=False)
        ne = int((A.ei == "excitatory").sum()); ni = int((A.ei == "inhibitory").sum())
        print(f"TOTAL (decimated): {ne} exc, {ni} inh "
              f"({100*ni/max(ne+ni,1):.0f}% inh)   [undecimated: 394/574 = 58% inh]")
    print(f"done in {(time.time()-T0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
