#!/usr/bin/env python
"""Ambient REM cortical activation — the reference distribution panel B never had.

WHY THIS EXISTS
  R1 panel B asks whether the stimulus clock was blind to brain state. NREM has a free
  reference: slow-oscillation phase is uniform over all time BY CONSTRUCTION, so phase at
  onset vs uniform is a real test. Activation has no such reference, and every earlier
  draft of the REM panel quietly assumed one:

    comparing activation at onset against a fixed earlier lag (-1.0 to -0.8 s) only tests
    for a RAMP. Both windows sit inside the same stimulus-locked epoch, and activation is
    autocorrelated over seconds, so a clock that favoured high-activation moments would put
    BOTH windows high and the comparison would still look flat.

  The fix is to sample REM at times the stimulus clock did not choose. That is what this
  script builds: the same activation measure, at random times inside REM, away from stimuli.
  Onset vs ambient is then a genuine coverage test — did stimuli sample activation in
  proportion to how often each level occurs?

WHY IT NEEDS SPIKES
  Every derived product in the tree is stimulus-locked (trial_idx + bin_time, +/-1 s), so
  there is no data at an arbitrary REM timestamp. The measure has to be rebuilt from spike
  trains. Sleep scoring is also per-trial (sscoring.csv is `trial,state,arousal`, no
  timestamps) and a true hypnogram exists for only 2 of 26 REM animals, so REM intervals are
  defined from the scoring that does exist — see below.

REM INTERVALS, AND WHY THEY ARE NOT CIRCULAR
  An interval is the span between two CONSECUTIVE R-scored stimuli, trimmed by MARGIN at
  each end. Both endpoints are confirmed REM, so the interior is REM barring a brief
  excursion (which would only add noise, never create a spurious difference). Crucially the
  interval is bounded by stimuli but the DRAW inside it is uniform and independent of the
  clock, which is the whole point — we are sampling when the clock was not firing.
  MARGIN = 2 s keeps draws clear of the evoked response (<1 s) at both ends.

MEASURE — IDENTICAL TO build_prestim_activity.py, OR THE COMPARISON IS MEANINGLESS
  Cortical units only (same CORTEX set), 5 ms bins, causal half-Gaussian sigma = 25 ms with
  no edge normalisation (prep_PSTHs.causal_half_gaussian_kernel), window = the last WIN_S
  before the reference time — WIN_S = 0.10 matches the window the R1 panel actually
  averages over (`bin_time >= -0.10 & < 0`).
    fr_mean  mean fr_hz over (unit x 5 ms bin)   THRESHOLD-FREE, primary
    af       fraction of those above ACT_HZ      secondary, threshold is a choice
  fr_mean is the primary measure here for the same reason build_prestim_activity gives: the
  0.5 Hz threshold is a convention borrowed from the OFF analyses, not a result.

VALIDATION — THE REASON TO TRUST THE AMBIENT NUMBERS
  The same routine is run at the ACTUAL stimulus onsets and written alongside. Those values
  must reproduce prestim_activity.parquet, which was built by a different code path from the
  per-CL parquets. If onset-from-spikes matches onset-from-parquets, the ambient values are
  computed correctly too. Check it before using the output; --validate-only stops there.

Outputs:
    REVISION_OUT/rem_ambient_activity.parquet
        subject, experiment, kind{ambient,onset}, t_ref, fr_mean, af, n_units, n_rows
    REVISION_OUT/rem_ambient_activity.meta.json

Run:  python code/preprocessing/build_rem_ambient_activity.py
      DISCO_AMB_SUBJECTS=ANPIX44-Bert ... --validate-only       # one animal, check first
"""
import os, sys, json, time, glob, re, argparse, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lfilter

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import REVISION_OUT, ARTIFACT, PSTH_DIR   # noqa: E402
import cohort                                      # noqa: E402

DATA_ROOT = Path(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3"))
OUT_DIR   = Path(REVISION_OUT)
OUT_PATH  = OUT_DIR / "rem_ambient_activity.parquet"
META_PATH = OUT_DIR / "rem_ambient_activity.meta.json"

# Same cortical set as build_prestim_activity.py. Must not drift.
CORTEX = {"VISp", "VISpm", "VISa", "VISam", "VISl", "VISrl", "SSp", "SSs",
          "MOp", "MOs", "AUD", "ACA", "RSP"}
ACT_HZ    = float(os.environ.get("DISCO_PRESTIM_ACT_HZ", "0.5"))
BIN       = 0.005                      # prep_PSTHs.BIN_SIZE
SIG       = 0.025                      # prep_PSTHs.KR_SIG, causal half-Gaussian
WIN_S     = float(os.environ.get("DISCO_AMB_WIN", "0.10"))
MARGIN    = float(os.environ.get("DISCO_AMB_MARGIN", "2.0"))
MIN_UNITS = int(os.environ.get("DISCO_PRESTIM_MIN_UNITS", "5"))
ISI_LO, ISI_HI = 12.0, 18.0            # the jittered 14-17 s schedule, as the R1 panel bounds it
N_PER_TRIAL = int(os.environ.get("DISCO_AMB_PER_TRIAL", "10"))
N_MIN, N_MAX = 500, 5000
SEED      = 20260930


def log(m):
    print(m, flush=True)


def causal_kernel(sigma_s=SIG, bin_s=BIN, cutoff=5.0):
    """prep_PSTHs.causal_half_gaussian_kernel, verbatim."""
    sb = sigma_s / bin_s
    k = np.arange(0, int(np.ceil(cutoff * sb)) + 1, dtype=float)
    ker = np.exp(-0.5 * (k / sb) ** 2)
    return ker / ker.sum()


KER   = causal_kernel()
NWARM = len(KER) - 1                   # bins of warm-up the causal kernel needs
NWIN  = int(round(WIN_S / BIN))        # bins actually averaged
NTOT  = NWARM + NWIN


def base_region(r):
    """Histology label -> region_base, matching the per-CL parquets' region_base."""
    if not isinstance(r, str):
        return None
    b = r.strip().split("-")[0]
    b = re.sub(r"_(infra|supra)$", "", b)
    b = re.sub(r"\d+[/\da-z]*$", "", b)
    if b in CORTEX:
        return b
    for cb in sorted(CORTEX, key=len, reverse=True):
        if b.startswith(cb):
            return cb
    return None


def load_boundaries(p):
    d = pd.read_csv(p)
    d.columns = d.columns.str.strip()
    for c in d.select_dtypes(include="object").columns:
        d[c] = d[c].map(lambda x: x.strip() if isinstance(x, str) else x)
    return d


def assign(depth, b):
    for _, iv in b.iterrows():
        if iv["lo"] <= depth < iv["hi"]:
            return iv["label"]
    return b["label"].iloc[0 if depth < b["lo"].iloc[0] else -1]


def rem_intervals(ti):
    """Usable REM spans: between CONSECUTIVE R-scored stimuli, trimmed by MARGIN.

    Returns (lo, hi) arrays. Pairs outside the 12-18 s schedule are dropped -- a longer gap
    means an unscored stretch we cannot vouch for, not a long REM bout.
    """
    t = ti.sort_values("ephys_time")
    tm, st = t.ephys_time.values, t.state.astype(str).values
    isR = st == "R"
    pair = isR[:-1] & isR[1:]
    gap = np.diff(tm)
    ok = pair & (gap >= ISI_LO) & (gap <= ISI_HI)
    lo = tm[:-1][ok] + MARGIN
    hi = tm[1:][ok] - MARGIN
    keep = hi > lo
    return lo[keep], hi[keep]


def measure_at(times, units):
    """fr_mean / af over the WIN_S ending at each t, pooled across cortical units.

    Mirrors build_prestim_activity: both quantities are plain means over (unit x 5 ms bin),
    so the 25 ms re-binning it does is immaterial to the window average.
    """
    times = np.asarray(times, float)
    D = times.size
    if D == 0 or not units:
        return None
    edges = times[:, None] - NTOT * BIN + BIN * np.arange(NTOT + 1)[None, :]
    fr_sum = np.zeros(D)
    act    = np.zeros(D)
    nrows  = 0
    for ts in units.values():
        idx = np.searchsorted(ts, edges.ravel()).reshape(D, NTOT + 1)
        cnt = np.diff(idx, axis=1).astype(float)          # (D, NTOT) spike counts
        fr  = lfilter(KER, 1.0, cnt / BIN, axis=1)[:, NWARM:]   # causal, no edge norm
        fr_sum += fr.sum(axis=1)
        act    += (fr > ACT_HZ).sum(axis=1)
        nrows  += NWIN
    return pd.DataFrame(dict(t_ref=times, fr_mean=fr_sum / nrows, af=act / nrows,
                             n_units=len(units), n_rows=nrows))


def parquet_cortical_ids(subject, experiment):
    """{probe: {cluster_ids}} for the cortical units the per-CL parquets actually contain.

    The unit set MUST come from the parquets, not from re-deriving it off the sortings.
    prep_PSTHs filters far harder than `quality=good & fr>0.05` -- on Julius the parquets
    hold 19 cortical units where refine_clusters returns 342 on imec0 alone. Re-deriving
    gave a ~14x larger set and inflated fr_mean by ~90%, which is exactly the kind of
    silent mismatch the validation pass exists to catch. Taking the ids from the parquets
    makes the two unit sets identical by construction.
    """
    import pyarrow.parquet as pq
    out = {}
    for f in sorted(glob.glob(str(PSTH_DIR / f"{subject}_{experiment}_*_perCL_trials.parquet"))):
        probe = Path(f).name.replace("_perCL_trials.parquet", "").split("_")[-1]
        ids = set()
        for b in pq.ParquetFile(f).iter_batches(
                batch_size=2_000_000, columns=["cluster_ids", "region_base"]):
            d = b.to_pandas()
            d["region_base"] = d.region_base.astype(str).str.strip()
            ids |= set(d.loc[d.region_base.isin(CORTEX), "cluster_ids"].unique().tolist())
        if ids:
            out[probe] = ids
    return out


def cortical_units(subject, experiment):
    """Spike trains for exactly the cortical units the parquets contain.

    {(probe, cluster_id): spike_times}
    """
    import wisc_ecephys_tools as wet
    from ecephys.wne.sglx.utils import load_singleprobe_sorting
    want = parquet_cortical_ids(subject, experiment)
    if not want:
        return {}
    s3 = wet.get_sglx_project("shared")
    sub = wet.get_sglx_subject(subject)
    out = {}
    for probe, ids in want.items():
        try:
            sk = load_singleprobe_sorting(
                sglxSortingProject=s3, sglxSubject=sub, experiment=experiment, probe=probe,
                alias="full", sorting="sorting", postprocessing="postpro",
                wneAnatomyProject=s3, allow_no_sync_file=True)
            vec = sk.get_spike_vector(return_times=True)
            st, sc = vec[0], vec[2][vec[1]]
            o = np.argsort(st); st, sc = st[o], sc[o]
            got = 0
            for cid in sorted(int(c) for c in ids):
                ts = np.sort(st[sc == cid])
                if ts.size:
                    out[(probe, cid)] = ts.astype(np.float64); got += 1
            if got < len(ids):
                log(f"      {probe}: {got}/{len(ids)} parquet units found in the sorting")
        except Exception as e:                       # one bad probe must not kill a session
            log(f"      !! {probe}: {e!r}")
    return out


def one_session(subject, experiment, rng):
    f = DATA_ROOT / experiment / subject / "trial_info.csv"
    if not f.exists():
        return None
    ti = pd.read_csv(f)
    if "state" not in ti or not (ti.state.astype(str) == "R").any():
        return None
    lo, hi = rem_intervals(ti)
    if lo.size == 0:
        return None
    onsets = ti.loc[ti.state.astype(str) == "R", "ephys_time"].values
    total = float((hi - lo).sum())
    log(f"    {len(lo)} REM intervals, {total:.0f}s usable, {len(onsets)} R onsets")

    units = cortical_units(subject, experiment)
    if len(units) < MIN_UNITS:
        log(f"    only {len(units)} cortical units -- skipped")
        return None
    log(f"    {len(units)} cortical units")

    n_draw = int(np.clip(N_PER_TRIAL * len(onsets), N_MIN, N_MAX))
    w = (hi - lo) / total                              # uniform over TIME, not over intervals
    pick = rng.choice(len(lo), size=n_draw, p=w)
    tdraw = lo[pick] + rng.random(n_draw) * (hi - lo)[pick]

    amb = measure_at(tdraw, units)
    ons = measure_at(onsets, units)
    if amb is None or ons is None:
        return None
    amb["kind"] = "ambient"; ons["kind"] = "onset"
    d = pd.concat([amb, ons], ignore_index=True)
    d["subject"], d["experiment"] = subject, experiment
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate-only", action="store_true",
                    help="compute, compare onset-from-spikes against prestim_activity, stop")
    args = ap.parse_args()

    env = os.environ.get("DISCO_AMB_SUBJECTS")
    subs = [s.strip() for s in env.split(",")] if env else list(cohort.SUBJECTS)
    subs = [s for s in subs if s not in set(cohort.FAST_ISI)]   # jittered schedule only
    log(f"DISCO_ARTIFACT={ARTIFACT}  |  {len(subs)} subjects  |  out {OUT_DIR}")
    log(f"  win {WIN_S*1000:.0f} ms, {NWIN} bins, {NWARM} warm-up, margin {MARGIN}s, "
        f"ACT_HZ {ACT_HZ}, seed {SEED}")

    rng = np.random.default_rng(SEED)
    parts, t0 = [], time.time()
    for i, s in enumerate(subs, 1):
        for e in ("discoflow-day1", "discoflow-day2"):
            if not (DATA_ROOT / e / s).is_dir():
                continue
            log(f"  [{i}/{len(subs)}] {s} {e}")
            try:
                d = one_session(s, e, rng)
            except Exception as ex:
                log(f"    !! {ex!r}"); continue
            if d is not None:
                parts.append(d)
    if not parts:
        log("FATAL: nothing collected"); return 1
    D = pd.concat(parts, ignore_index=True)
    log(f"\n{len(D):,} rows, {D.subject.nunique()} animals, {time.time()-t0:.0f}s")

    # ── validation: onset-from-spikes must reproduce prestim_activity ────────────────
    ref = Path(REVISION_OUT) / "prestim_activity.parquet"
    if ref.exists():
        pa = pd.read_parquet(ref)
        pa = (pa[(pa.state == "R") & (pa.bin_time >= -WIN_S) & (pa.bin_time < 0)]
                .groupby(["subject", "experiment"], observed=True)[["af", "fr_mean"]].mean())
        mine = D[D.kind == "onset"].groupby(["subject", "experiment"])[["af", "fr_mean"]].mean()
        j = mine.join(pa, how="inner", lsuffix="_spk", rsuffix="_pq").dropna()
        if len(j):
            for c in ("fr_mean", "af"):
                r = np.corrcoef(j[f"{c}_spk"], j[f"{c}_pq"])[0, 1]
                md = float(np.median(np.abs(j[f"{c}_spk"] - j[f"{c}_pq"])))
                rel = md / max(float(j[f"{c}_pq"].median()), 1e-12)
                log(f"  VALIDATE {c:8s} r={r:.4f}  median|diff|={md:.4f}  ({rel*100:.1f}% of median)")
            log(f"  compared on {len(j)} sessions")
        else:
            log("  VALIDATE: no overlapping sessions")
    else:
        log(f"  VALIDATE: {ref} absent, skipped")
    if args.validate_only:
        log("  --validate-only: not writing"); return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    D.to_parquet(OUT_PATH, index=False, compression="zstd")
    META_PATH.write_text(json.dumps(
        {"artifact": ARTIFACT, "win_s": WIN_S, "bin_s": BIN, "sigma_s": SIG,
         "act_hz": ACT_HZ, "margin_s": MARGIN, "isi_bounds": [ISI_LO, ISI_HI],
         "n_per_trial": N_PER_TRIAL, "seed": SEED, "cortex": sorted(CORTEX),
         "rows": int(len(D)), "animals": int(D.subject.nunique())}, indent=2))
    log(f"  wrote {OUT_PATH} ({OUT_PATH.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
