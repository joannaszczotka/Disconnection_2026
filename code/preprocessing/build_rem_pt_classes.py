#!/usr/bin/env python
"""
Per-trial unit classes AND population PSTHs for phasic/tonic-labelled REM trials.

WHY NOT REUSE population_classes_v14? Its `trial_idx` is POSITIONAL (0-based within a
group) while `rem_phasic_tonic_trials.parquet` carries the trial_info global index. The
two sets do not overlap at all (checked: 0 shared indices in every session), and popclass
also covers a SUBSET of trials (e.g. Madoc 18 of 51), so the mapping cannot be recovered
by ordering either. Classes are therefore recomputed here, on the same definitions, keyed
by the global index.

Definitions (matching the v14 "200 ms" grain):
    threshold  per neuron, from its REM pre-stimulus rates POOLED ACROSS TRIALS,
               median + 1*MAD  (a per-trial threshold would let a run inflate the
               threshold that defines it)
    ongoer     supra-threshold run SPANNING t=0        (active before the stimulus)
    newcomer   run starting in [0.10, 0.50) with nothing above threshold before it,
               i.e. silent through the pre-stimulus second AND through [0, 0.10)
    persister  supra-threshold in both pre and post windows
Two outputs:
    rem_pt_classes.parquet   one row per neuron x labelled trial, with the flags
    rem_pt_psth.parquet      population mean fr_hz per (region, trial, bin) so PSTHs can
                             be drawn per class WITH the baseline visible
    rem_pt_neuron_psth.parquet  PER-CLUSTER mean trace per class. fig3 averages across
                             CLUSTERS and splits responders solid / non-responders dashed,
                             which a population mean cannot support -- hence this grain.
                             Restricted to [-0.3, 0.55) s to keep it manageable.
Run:  DISCO_ARTIFACT=masked OMP_NUM_THREADS=4 nice -n 10 \\
        python code/preprocessing/build_rem_pt_classes.py
      SESSION_LIMIT=2 ...   # pilot, two sessions

HARVESTED INTO THE REPO 2026-10-31 from revision/build_rem_pt_classes.py.

Changes on the way in, all about WHERE things are read and written, none about what is
computed:

  * PSTH resolves through config.PSTH_SIBLINGS, which follows DISCO_ARTIFACT. The
    original hardcoded the raw tree, which is why no phasic/tonic product has ever had
    a masked build -- the producer could not express one.
  * OUT resolves through config.REVISION_OUT, which forks to artifact_masked/ under
    DISCO_ARTIFACT=masked, so a masked run cannot overwrite the raw products.
  * LAB resolves through config.SHARED_REVISION_OUT, deliberately NOT forked:
    rem_phasic_tonic_trials.parquet holds the phasic/tonic TRIAL LABELS, which come
    from the behavioural scoring files (trial_time, rem_class, scoring_file, quality)
    and contain no firing rates. The stimulus-offset mask cannot reach them.

WHY A MASKED BUILD MATTERS HERE. The evoked windows these products feed (fig S26 draws
-200 to +500 ms) overlap the edited 197-342 ms band, so the raw products carry the
stimulus-offset artifact straight into the phasic/tonic comparison. Nothing downstream
could detect that, because no masked twin existed to compare against.
"""
from pathlib import Path
import sys, glob, os, json, time
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as _cfg

PSTH = Path(_cfg.PSTH_DIR)                   # artifact-aware: raw or psths_post_artifact.
                                             # NOT PSTH_SIBLINGS -- that one is pinned to the
                                             # raw tree on purpose (it serves products that
                                             # only exist there), so using it here silently
                                             # produces a RAW build under DISCO_ARTIFACT=masked.
OUT  = Path(_cfg.REVISION_OUT)               # forks to artifact_masked/ under the mask
LAB  = _cfg.SHARED_REVISION_OUT / "rem_phasic_tonic_trials.parquet"   # labels: invariant
OUT.mkdir(parents=True, exist_ok=True)
print(f"  psths : {PSTH}\n  out   : {OUT}\n  labels: {LAB}")
WIN, PRE_W, RESP_W = (-1.0, 0.55), (-1.0, 0.0), (0.0, 0.20)
# A newcomer is a unit that goes above baseline ONLY after 100 ms and not before. That
# needs its own onset window: the previous code accepted any run starting in RESP_W,
# i.e. from t=0, so short-latency evoked responses were being counted as newcomers.
# EARLY_W is the stretch that must stay quiet for "not before" to hold, alongside PRE_W.
NEW_W, EARLY_W = (0.10, 0.50), (0.0, 0.10)
K_MAD, MIN_RUN_BINS = 1.0, 2
USECOLS = ["trial_idx","cluster_ids","bin_time","fr_hz","state","stimulus",
           "region_base","subject_expt_probe"]


def log(m): print(m, flush=True)


def runs_2d(M):
    Z = np.zeros((M.shape[0], 1), np.int8)
    D = np.diff(np.concatenate([Z, M.astype(np.int8), Z], axis=1), axis=1)
    su, sb = np.nonzero(D == 1); eu, eb = np.nonzero(D == -1)
    return su, sb, eb


def main():
    if not LAB.exists():
        log("FATAL: run revision/build_rem_phasic_tonic.py first"); return 1
    L = pd.read_parquet(LAB)
    L = L[(L.quality != "EXCLUDE") & L.rem_class.isin(["phasic","tonic"])]
    want = {}
    for s, g in L.groupby("sess"):
        want[s] = g[["stimulus","trial_idx","rem_class"]].drop_duplicates()
    log(f"{len(L):,} labelled trials across {len(want)} sessions")
    files = sorted(glob.glob(str(PSTH / "*_perCL_trials.parquet")))
    keep_sess = sorted(want)
    lim = os.environ.get("SESSION_LIMIT")
    if lim: keep_sess = keep_sess[:int(lim)]
    todo = [(s, f) for f in files
            for s in keep_sess if os.path.basename(f).startswith(s + "_")]
    log(f"reading {len(todo)} probe files")
    cls_rows, psth_rows, npsth_rows, t0 = [], [], [], time.time()
    for i, (sess, fp) in enumerate(todo, 1):
        try:
            d = pd.read_parquet(fp, columns=USECOLS)
            d["state"] = d.state.astype(str).str.strip()
            d = d[(d.state == "R") & (d.bin_time >= WIN[0]) & (d.bin_time < WIN[1])]
            if d.empty: continue
            d["stimulus"] = d.stimulus.astype(str).str.strip().str.lower()
            d = d.merge(want[sess], on=["stimulus","trial_idx"], how="inner")
            if d.empty: continue
            probe = str(d.subject_expt_probe.iloc[0])
            d["region_base"] = d.region_base.astype(str)
            bt = np.sort(d.bin_time.unique())
            bi = {round(float(v),6): k for k,v in enumerate(bt)}
            d["bi"] = d.bin_time.round(6).map(bi)
            i_pre  = np.where((bt >= PRE_W[0]) & (bt < PRE_W[1]))[0]
            i_resp = np.where((bt >= RESP_W[0]) & (bt < RESP_W[1]))[0]
            i_new   = np.where((bt >= NEW_W[0]) & (bt < NEW_W[1]))[0]
            i_early = np.where((bt >= EARLY_W[0]) & (bt < EARLY_W[1]))[0]
            i_zero = int(np.searchsorted(bt, 0.0))
            for stim, gg in d.groupby("stimulus", observed=True):
                trials = np.sort(gg.trial_idx.unique())
                t2i = {t:k for k,t in enumerate(trials)}
                units = np.sort(gg.cluster_ids.unique())
                u2i = {u:k for k,u in enumerate(units)}
                A = np.zeros((len(units), len(trials), len(bt)), np.float32)
                A[gg.cluster_ids.map(u2i).values, gg.trial_idx.map(t2i).values,
                  gg.bi.values.astype(int)] = gg.fr_hz.values
                ureg = gg.groupby("cluster_ids", observed=True).region_base.first()
                cls  = gg.groupby("trial_idx", observed=True).rem_class.first()
                # threshold: pooled across the labelled REM trials, robust
                pool = A[:, :, i_pre].reshape(len(units), -1)
                med = np.median(pool, axis=1)
                mad = np.median(np.abs(pool - med[:,None]), axis=1) * 1.4826
                thr = med + K_MAD * np.maximum(mad, 0.1)
                for tr, tidx in enumerate(trials):
                    above = A[:, tr, :] > thr[:, None]
                    pre_any   = above[:, i_pre].any(axis=1)
                    resp_any  = above[:, i_resp].any(axis=1)
                    early_any = above[:, i_early].any(axis=1)
                    su, sb, eb = runs_2d(above)
                    keep = (eb - sb) >= MIN_RUN_BINS
                    ong = np.zeros(len(units), bool)
                    new = np.zeros(len(units), bool)
                    for k in np.nonzero(keep)[0]:
                        u, a, b = su[k], sb[k], eb[k]
                        if a < i_zero <= b: ong[u] = True
                        elif (i_new[0] <= a <= i_new[-1] and not pre_any[u]
                              and not early_any[u]): new[u] = True
                    cls_rows.append(pd.DataFrame(dict(
                        probe=probe, sess=sess, stimulus=stim, trial_idx=int(tidx),
                        rem_class=cls.get(tidx), cluster_ids=units,
                        region=[ureg.get(u,"?") for u in units],
                        is_ongoer=ong, is_newcomer=new,
                        is_persister=pre_any & resp_any,
                        pre=A[:, tr, i_pre].mean(axis=1),
                        evk=A[:, tr, i_resp].mean(axis=1))))
                # PER-CLUSTER mean trace per class, for fig3-style panels
                i_keep = np.where((bt >= -0.30) & (bt < 0.55))[0]
                cls_arr = np.array([cls.get(t, "?") for t in trials])
                for c_ in ("phasic", "tonic"):
                    m = cls_arr == c_
                    if m.sum() < 2: continue
                    NP = A[:, m, :][:, :, i_keep].mean(axis=1)      # (units, bins)
                    npsth_rows.append(pd.DataFrame(dict(
                        probe=probe, sess=sess, stimulus=stim, rem_class=c_,
                        cluster_ids=np.repeat(units, len(i_keep)),
                        region=np.repeat([ureg.get(u,"?") for u in units], len(i_keep)),
                        bin_time=np.tile(bt[i_keep], len(units)),
                        fr=NP.ravel(), n_trials=int(m.sum()))))
                # population PSTH per region for this trial (baseline kept, NOT subtracted)
                for reg, uu in ureg.groupby(ureg).groups.items():
                    idx = [u2i[u] for u in uu if u in u2i]
                    if len(idx) < 3: continue
                    P = A[idx].mean(axis=0)                    # (trials, bins)
                    for tr, tidx in enumerate(trials):
                        psth_rows.append(pd.DataFrame(dict(
                            probe=probe, sess=sess, region=reg, stimulus=stim,
                            trial_idx=int(tidx), rem_class=cls.get(tidx),
                            n_units=len(idx), bin_time=bt, fr=P[tr])))
            if i % 10 == 0 or i == len(todo):
                log(f"  [{i:>3}/{len(todo)}] {time.time()-t0:.0f}s")
        except Exception as e:
            log(f"  !! {os.path.basename(fp)}: {e!r}")
    if not cls_rows:
        log("FATAL: nothing collected"); return 1
    C = pd.concat(cls_rows, ignore_index=True)
    P = pd.concat(psth_rows, ignore_index=True)
    NPS = pd.concat(npsth_rows, ignore_index=True) if npsth_rows else pd.DataFrame()
    for df, nm in ((C,"rem_pt_classes"), (P,"rem_pt_psth"), (NPS,"rem_pt_neuron_psth")):
        if not len(df): continue
        tmp = OUT/f"{nm}.parquet.tmp"
        df.to_parquet(tmp, index=False, compression="zstd"); tmp.replace(OUT/f"{nm}.parquet")
        log(f"  wrote {nm}.parquet  {len(df):,} rows")
    log("\nclass rates by REM sub-state (per neuron-trial):")
    for c in ("phasic","tonic"):
        x = C[C.rem_class == c]
        log(f"  {c:<7} n={len(x):>8,} | ongoer {x.is_ongoer.mean():.3f} | "
            f"newcomer {x.is_newcomer.mean():.3f} | persister {x.is_persister.mean():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
