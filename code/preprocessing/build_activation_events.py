#!/usr/bin/env python
"""
Thalamic precedence for cortical activation events — ONGOERS and NEWCOMERS.

THE IDEA. Treat each cortical activation-run onset as a "fake stimulus" and ask whether
thalamic firing rises BEFORE it. Two event classes, and the difference between them is the
whole point:

  ONGOER   a supra-threshold run that SPANS t=0, so its onset lies in the PRE-stimulus
           window. This is a genuinely SPONTANEOUS activation event -- the kind that
           occludes the sensory response in REM. No continuous-data detector is needed
           because the per-trial parquets already span -1 s.
  NEWCOMER a run that STARTS in the late post-stimulus window with nothing in the early
           window. This is EVOKED late recruitment.

Contrasting the two with the identical thalamic readout separates "thalamus drives
spontaneous activation" from "thalamus drives evoked recruitment".

CIRCULARITY TRAP (handled). A neuron active across t=0 inflates its own pre-stimulus
baseline, so a per-trial threshold would partly define the event out of existence. The
threshold here comes from that neuron's pre-stimulus rates POOLED ACROSS TRIALS, and uses
median + k*MAD rather than mean + k*SD so the minority of trials carrying runs cannot
drag it up.

NULL. Every event gets a random onset drawn from the SAME window (pre-stimulus for
ongoers, late post-stimulus for newcomers), so the comparison controls for whatever
slow envelope that window has.

Thalamic readout is the baseline-subtracted population rate per nucleus, split
first-order/relay (FO) vs higher-order/intralaminar (HO) -- the differential prediction:
HO should lead, FO should not.

SESSION-LEVEL, NOT PROBE-LEVEL. Cortex and thalamus generally sit on DIFFERENT probes of
the same session (e.g. Julius day1: imec1 has 11 cortical / 0 thalamic units, imec2 has 1 /
95). Requiring both on one probe -- as an earlier draft did -- keeps only 76 of 179 probes.
Pooling probes within a session keeps 37 of 41 sessions, 8,509 cortical and 7,177 thalamic
units. Trials are matched across probes by `trial_idx`, which is the stable per-session key.

Source: POST-fix *_perCL_trials.parquet (prep_PSTHs).
Run:  OMP_NUM_THREADS=4 nice -n 10 python code/preprocessing/build_activation_events.py
      PROBE_LIMIT=4 python ...      # quick pilot
"""
from pathlib import Path
import os, sys, glob, json, re, time
import numpy as np
import pandas as pd

import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import PSTH_DIR, PSTH_SIBLINGS, REVISION_OUT   # DISCO_ARTIFACT switches these

DATA_ROOT = Path(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3"))

# parents[2] is Disconnection/, which created a stray Disconnection/revision/.
# The real revision tree is a SIBLING of Disconnection, i.e. parents[3].
OUT_DIR   = REVISION_OUT / "activation_events"
STATES    = ["W", "N", "R"]
EXCLUDE_STIMS   = {"movie", "usv"}
CORTEX_BASES = {"VISp","VISpm","VISa","VISam","VISl","SSp","SSs","MOp","MOs","AUD",
                "ACA","RSP"}
FO_THAL = {"VPM","VPL","LGd","LGv","MG","MGv","MGm","MGd"}          # first-order relay
HO_THAL = {"LP","MD","VAL","PO","PF","CL","CM","VM","LD","PCN","PVT","RT"}  # higher-order
ALL_THAL = FO_THAL | HO_THAL

WIN          = (-1.0, 0.70)      # analysis window
BASE_WIN     = (-1.0, 0.00)      # pre-stimulus, where ongoer onsets live
EARLY_END_S  = 0.100
LATE_START_S = 0.100
LATE_END_S   = 0.500
K_MAD        = 1.0               # threshold = median + K_MAD * 1.4826 * MAD
BRIDGE_BINS  = 1
MIN_RUN_BINS = 4                 # 20 ms at 5 ms bins
ALIGN_PRE    = 40                # 200 ms each side of the onset
ALIGN_POST   = 40
MIN_CX_UNITS = 5
MIN_TRIALS   = 5
N_NULL = 8   # null onsets averaged per event. With ONE draw the null was unstable --
             # re-drawing moved the REM HO null from -0.274 to -0.048 and the excess from
             # +0.514 to +0.288 on the same events. Averaging kills that variance.
LAGS = {"lag_100_50": (-20, -10), "lag_50_20": (-10, -4), "lag_20_0": (-4, 0)}
USECOLS = ["trial_idx","cluster_ids","bin_time","fr_hz","state","stimulus",
           "histology","subject_expt_probe"]


def log(m): print(m, flush=True)


def _strip(label):
    if not isinstance(label, str): return None
    s = label.split(",")[0].strip().split("-")[0].strip()
    s = re.sub(r"_(infra|supra)$", "", s)
    return re.sub(r"\d+[/\da-z]*$", "", s)


def cx_of(label):
    s = _strip(label)
    if not s: return None
    if s in CORTEX_BASES: return s
    for b in sorted(CORTEX_BASES, key=len, reverse=True):
        if s.startswith(b): return b
    return None


def thal_of(label):
    s = _strip(label)
    if not s: return None
    if s in ALL_THAL: return s
    for n in sorted(ALL_THAL, key=len, reverse=True):
        if s.startswith(n): return n
    return None


def runs_2d(M, bridge_bins=1):
    """All supra-threshold runs for a (units x bins) boolean matrix, vectorised.
    Returns (unit_idx, start, end) arrays. Replaces a per-unit Python loop that cost
    ~1027 s/session on probes with ~550 cortical units."""
    if bridge_bins >= 1:                      # close gaps of exactly `bridge_bins` zeros
        pad = np.zeros((M.shape[0], 1), bool)
        for _ in range(bridge_bins):
            left  = np.concatenate([pad, M[:, :-1]], axis=1)
            right = np.concatenate([M[:, 1:], pad], axis=1)
            M = M | (left & right)
    Z = np.zeros((M.shape[0], 1), np.int8)
    D = np.diff(np.concatenate([Z, M.astype(np.int8), Z], axis=1), axis=1)
    su, sb = np.nonzero(D == 1)
    eu, eb = np.nonzero(D == -1)
    return su, sb, eb                         # same order: one start pairs with one end


def bridge(mask, nb):
    """reference implementation, kept only for the equivalence test against runs_2d.
    A gap is bridged ONLY when flanked by runs on both sides -- an earlier version also
    filled gaps at the array edges, which invents activity before any run exists."""
    if nb <= 0: return mask
    a = mask.astype(np.uint8).copy(); i = 0; n = len(a)
    while i < n:
        while i < n and a[i]: i += 1
        j = i
        while j < n and not a[j]: j += 1
        if 0 < j - i <= nb and i > 0 and j < n: a[i:j] = 1
        i = j
    return a.astype(bool)


def runs_of(mask):
    out = []; i = 0; n = len(mask)
    while i < n:
        if not mask[i]: i += 1; continue
        j = i
        while j < n and mask[j]: j += 1
        out.append((i, j)); i = j
    return out


def _read_reduced(fp):
    """read one probe, keep only the window/states/stimuli and only cortical or thalamic
    units, and tag units with a session-unique id (cluster_ids repeat across probes)"""
    d = pd.read_parquet(fp, columns=USECOLS)
    # keep these as CATEGORICAL, never object-str: a big session is ~60M rows and casting
    # to str made hundreds of millions of Python string objects (RSS reached 143 GB)
    d["state"] = d.state.astype("category")
    d["stimulus"] = d.stimulus.astype(str).str.strip().str.lower().astype("category")
    d = d[(d.bin_time >= WIN[0]) & (d.bin_time < WIN[1])]
    d = d[d.stimulus.isin([x for x in d.stimulus.cat.categories
                           if x not in EXCLUDE_STIMS])]
    d = d[d.state.isin(STATES)]
    if d.empty: return None
    hist = d.groupby("cluster_ids", observed=True).histology.first().astype(str)
    keep = {u: h for u, h in hist.items() if cx_of(h) or thal_of(h)}
    if not keep: return None
    d = d[d.cluster_ids.isin(keep)]
    probe_tag = str(d.subject_expt_probe.iloc[0]).rsplit("_", 1)[-1]
    # integer uid, unique within the session (cluster_ids restart on every probe)
    off = abs(hash(probe_tag)) % 1000 * 100000
    d = d[["trial_idx","cluster_ids","bin_time","fr_hz","state","stimulus"]].copy()
    d["uid"] = (d.cluster_ids.astype(np.int64) + off).astype(np.int64)
    lut = {int(u) + off: h for u, h in keep.items()}
    return d, lut


def one_session(sess, fps):
    got = [x for x in (_read_reduced(fp) for fp in fps) if x is not None]
    if not got: return None, f"{sess}: nothing readable"
    d = pd.concat([g[0] for g in got], ignore_index=True)
    lut = {}
    for g in got: lut.update(g[1])
    sep = sess
    cx_u = {u: cx_of(h) for u, h in lut.items() if cx_of(h)}
    th_u = {u: thal_of(h) for u, h in lut.items() if thal_of(h)}
    if len(cx_u) < MIN_CX_UNITS or not th_u:
        return None, f"{sep}: {len(cx_u)} cx / {len(th_u)} thal units"
    bt = np.sort(d.bin_time.unique()); dt = float(np.median(np.diff(bt)))
    ti = {round(float(v), 6): k for k, v in enumerate(bt)}
    d["bi"] = d.bin_time.round(6).map(ti)
    i_base  = np.where((bt >= BASE_WIN[0]) & (bt < BASE_WIN[1]))[0]
    i_early = np.where((bt >= 0) & (bt < EARLY_END_S))[0]
    i_zero  = int(np.searchsorted(bt, 0.0))
    i_late0 = int(np.searchsorted(bt, LATE_START_S))
    i_late1 = int(np.searchsorted(bt, LATE_END_S))
    nucs = sorted(set(th_u.values()))
    ev_rows, snips = [], []
    for (state, stim), g in d.groupby(["state", "stimulus"], observed=True):
        trials = np.sort(g.trial_idx.unique())
        if len(trials) < MIN_TRIALS: continue
        t2i = {t: k for k, t in enumerate(trials)}
        cx_ids = sorted(cx_u); c2i = {u: k for k, u in enumerate(cx_ids)}
        CX = np.zeros((len(cx_ids), len(trials), len(bt)), np.float32)
        gc_ = g[g.uid.isin(c2i)]
        CX[gc_.uid.map(c2i).values, gc_.trial_idx.map(t2i).values,
           gc_.bi.values.astype(int)] = gc_.fr_hz.values
        # POP[nuc] is (trials x bins), baseline-subtracted, computed ONCE. The previous
        # version recomputed A[:, tr, :].mean(0) inside the event loop for every event and
        # every nucleus -- the same array, thousands of times over.
        POP, NUNITS = {}, {}
        for nuc in nucs:
            ids = sorted([u for u, n_ in th_u.items() if n_ == nuc])
            n2i = {u: k for k, u in enumerate(ids)}
            A = np.zeros((len(ids), len(trials), len(bt)), np.float32)
            gt = g[g.uid.isin(n2i)]
            A[gt.uid.map(n2i).values, gt.trial_idx.map(t2i).values,
              gt.bi.values.astype(int)] = gt.fr_hz.values
            P_ = A.mean(axis=0)                                  # (trials, bins)
            POP[nuc] = P_ - P_[:, i_base].mean(axis=1, keepdims=True)
            NUNITS[nuc] = len(ids)
            del A
        # threshold from the POOLED across-trial pre-stimulus distribution, robust stats,
        # so a neuron's own run cannot inflate the threshold that defines it
        pool = CX[:, :, i_base].reshape(len(cx_ids), -1)
        med = np.median(pool, axis=1)
        mad = np.median(np.abs(pool - med[:, None]), axis=1) * 1.4826
        thr = med + K_MAD * np.maximum(mad, 0.1)
        rng = np.random.default_rng(abs(hash((sep, state, stim))) % (2**32))
        for tr in range(len(trials)):
            above = CX[:, tr, :] > thr[:, None]
            has_early = above[:, i_early].any(axis=1)         # per unit, once
            ru, rs, re_ = runs_2d(above, BRIDGE_BINS)
            keep = (re_ - rs) >= MIN_RUN_BINS
            is_ong = keep & (rs < i_zero) & (re_ >= i_zero)
            is_new = keep & (rs >= i_late0) & (rs < i_late1) & ~has_early[ru]
            sel = np.nonzero(is_ong | is_new)[0]
            for si in sel:
                ui, a, b = int(ru[si]), int(rs[si]), int(re_[si])
                if is_ong[si]:
                    kind, onset = "ongoer", a
                    lo, hi = i_base[0] + ALIGN_PRE, i_zero
                else:
                    kind, onset = "newcomer", a
                    lo, hi = i_late0, i_late1
                if True:
                    if onset - ALIGN_PRE < 0 or onset + ALIGN_POST > len(bt): continue
                    if hi - lo < 2: continue
                    _n0, _n1 = max(lo, ALIGN_PRE), min(hi, len(bt) - ALIGN_POST)
                    if _n1 <= _n0: continue
                    null_ons = rng.integers(_n0, _n1, size=N_NULL)
                    for nuc in nucs:
                        pop = POP[nuc][tr]
                        row = dict(probe=sep, state=state, stimulus=stim,
                                   trial_idx=int(trials[tr]), uid=str(cx_ids[ui]),
                                   cx_region=cx_u[cx_ids[ui]], kind=kind,
                                   onset_s=float(bt[onset]),
                                   run_ms=float((b - a) * dt * 1000),
                                   nucleus=nuc,
                                   thal_class="fo" if nuc in FO_THAL else "ho",
                                   n_thal_units=NUNITS[nuc])
                        for nm, (o0, o1) in LAGS.items():
                            row[nm]         = float(pop[onset+o0:onset+o1].mean())
                            row["null_"+nm] = float(np.mean(
                                [pop[n_+o0:n_+o1].mean() for n_ in null_ons]))
                        ev_rows.append(row)
                        snips.append((row, pop[onset-ALIGN_PRE:onset+ALIGN_POST].copy(),
                                      np.mean([pop[n_-ALIGN_PRE:n_+ALIGN_POST]
                                               for n_ in null_ons], axis=0)))
    if not ev_rows: return None, f"{sep}: no events"
    # write this session's shard immediately -- accumulating everything in memory grew RSS
    # to 53 GB by session 6, and a crash at session 30 would have lost 1-29
    SH = OUT_DIR / "shards"; SH.mkdir(parents=True, exist_ok=True)
    tag = sess.replace("/", "_")
    pd.DataFrame(ev_rows).to_parquet(SH / f"{tag}_events.parquet", index=False,
                                     compression="zstd")
    pd.DataFrame([x[0] for x in snips]).to_parquet(SH / f"{tag}_snip_meta.parquet",
                                                   index=False, compression="zstd")
    np.save(SH / f"{tag}_snip_real.npy", np.stack([x[1] for x in snips]).astype(np.float32))
    np.save(SH / f"{tag}_snip_null.npy", np.stack([x[2] for x in snips]).astype(np.float32))
    return (len(ev_rows), len(snips)), None


def main():
    files = sorted(glob.glob(str(PSTH_DIR / "*_perCL_trials.parquet")))
    sess_map = {}
    for fp in files:
        sess = Path(fp).name.replace("_perCL_trials.parquet", "").rsplit("_", 1)[0]
        sess_map.setdefault(sess, []).append(fp)
    items = sorted(sess_map.items())
    only = os.environ.get("SESSION_MATCH")
    if only: items = [x for x in items if only in x[0]]
    lim = os.environ.get("SESSION_LIMIT") or os.environ.get("PROBE_LIMIT")
    if lim: items = items[:int(lim)]
    if not files:
        log(f"FATAL: no per-trial parquets under {PSTH_DIR}"); return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"activation events from {len(items)} sessions ({len(files)} probes)")
    log(f"  ONGOER  = run spanning t=0   (onset in {BASE_WIN}, SPONTANEOUS)")
    log(f"  NEWCOMER= run starting in [{LATE_START_S},{LATE_END_S}) with early window empty")
    parts, snip_all, skipped, failed, t0 = [], [], [], [], time.time()
    for i, (sess, fps) in enumerate(items, 1):
        try:
            res, why = one_session(sess, fps)
            if res is None:
                skipped.append(why)
            else:
                parts.append(res[0]); snip_all.append(res[1])
        except Exception as e:
            failed.append((sess, repr(e))); log(f"  !! {sess}: {e!r}")
        if i % 3 == 0 or i == len(items):
            log(f"  [{i:>3}/{len(items)}] {sum(parts):>9,} event-rows "
                f"({time.time()-t0:.0f}s)")
    if not parts:
        log("FATAL: no events collected"); return 1
    SH = OUT_DIR / "shards"
    log("\nassembling shards...")
    EV = pd.concat([pd.read_parquet(f) for f in sorted(SH.glob("*_events.parquet"))],
                   ignore_index=True)
    tmp = OUT_DIR / "events.parquet.tmp"
    EV.to_parquet(tmp, index=False, compression="zstd"); tmp.replace(OUT_DIR/"events.parquet")
    meta = pd.concat([pd.read_parquet(f) for f in sorted(SH.glob("*_snip_meta.parquet"))],
                     ignore_index=True)
    meta.to_parquet(OUT_DIR / "snip_meta.parquet", index=False, compression="zstd")
    for nm in ("real", "null"):
        fs = sorted(SH.glob(f"*_snip_{nm}.npy"))
        np.save(OUT_DIR / f"snip_{nm}.npy",
                np.concatenate([np.load(f, mmap_mode="r") for f in fs]).astype(np.float32))
    snip_all = [len(meta)]
    log(f"\nwrote {OUT_DIR}")
    log(f"  events.parquet   {len(EV):,} rows")
    log(f"  snip_real/null   {len(meta):,} x {ALIGN_PRE+ALIGN_POST} bins")
    for k in ("ongoer", "newcomer"):
        x = EV[EV.kind == k]
        if not len(x): continue
        log(f"\n  {k.upper()}: {len(x):,} rows | "
            f"{x.groupby(['probe','state','stimulus','trial_idx','uid']).ngroups:,} events")
        for st in STATES:
            y = x[x.state == st]
            if not len(y): continue
            log(f"    {st}: " + "  ".join(
                f"{tc.upper()} lead {y[y.thal_class==tc].lag_50_20.mean():+.3f} vs null "
                f"{y[y.thal_class==tc].null_lag_50_20.mean():+.3f}"
                for tc in ("ho", "fo") if (y.thal_class == tc).any()))
    (OUT_DIR / "manifest.json").write_text(json.dumps(
        {"n_sessions": len(items), "n_files": len(files), "n_skipped": len(skipped), "skipped": skipped[:40],
         "n_failed": len(failed), "failed": failed, "rows": int(len(EV)),
         "params": {"WIN": WIN, "BASE_WIN": BASE_WIN, "K_MAD": K_MAD,
                    "MIN_RUN_BINS": MIN_RUN_BINS, "ALIGN": [ALIGN_PRE, ALIGN_POST],
                    "LAGS": {k: list(v) for k, v in LAGS.items()}}}, indent=2))
    if failed:
        log(f"\n{len(failed)} probe(s) FAILED"); return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
