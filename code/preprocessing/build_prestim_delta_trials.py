#!/usr/bin/env python
"""Pre-stimulus delta power per NREM trial -- the PRODUCER for prestim_delta_abs_rel.

WHY THIS EXISTS. `revision/outputs/rebuttal_cache/prestim_delta_abs_rel.parquet`
(13,016 trials, 37 sessions, 21 animals, built 2026-09-23) is the trial list AND the
arousal label behind model M5 of table S11 (fig 5), and it had NO PRODUCER anywhere in
the tree. It also exists only in the RAW tree, so the masked provenance file reported M5
as cleanly "masked" while its root input was not. This script reconstructs it from first
principles; `--validate` checks the reconstruction against the surviving file.

THE RECIPE, recovered from the oracle (see RECOVERY NOTES at the bottom for how each
piece was pinned down, and what it costs):

  trial list   LEGACY positional merge of  <data_root>/<day>/<subject>/
                 ephys_stimulus_times.csv  (onset + stimulus)   <- PRE-correction times
                 sscoring.csv              (state + arousal)
               truncated to min(len), keep  state == "N"  and  stimulus in
               {flash, click, puff}.
  arousal      1 if the sscoring `arousal` cell == "Y", else 0.
  trial_time   the legacy ephys_time, NOT the corrected trial_info.csv ephys_time.
  signal       <nobak>/<day>/<subject>/scoring_lfp.zarr, the `signal` whose name
               contains "Deep" (deep-layer cortical; site varies by animal), falling
               back to index 0 -- audited 2026-09-23, the fallback never fires.
  window       (-1.0, -0.05) s relative to onset  ==  0.95 s.   <-- SEE THE WARNING
  abs_delta    integrated 0.5-4 Hz power (welch, nperseg = len(seg), trapz)
  rel_delta    abs_delta / integrated 0.5-40 Hz power

*** THE 0.95 s WINDOW IS THE SHORT ONE, AND M5 RESTS ON IT. ***
scoring_lfp.zarr is 100 Hz, so welch with nperseg = len(seg) on 0.95 s gives ~1.05 Hz
spacing: NOTHING below ~1.05 Hz is resolved, and the 0.5-1 Hz slow oscillation is simply
absent from a band nominally defined as 0.5-4 Hz. Per the project's own prestim-delta
memo this FLIPS the sign of the absolute-delta -> arousal relationship (Q1->Q4 rises at
0.95 s, flat at 2 s, falls at 4 s; only the 4 s answer matches the independently
published direction). `--windows w1,w4` computes both so the dependence stays visible;
w1 reproduces the oracle, w4 is the one to trust. This is reported, not silently fixed:
repointing is a decision for the authors, not for this script.

Reproduces the oracle to 13,016 / 13,016 rows, 0 rows either side, arousal exact and
abs/rel to < 1e-12 relative. Run with --validate to re-check.

Writes (NEW names; nothing existing is touched):
  <REVISION_OUT>/rebuttal_cache/prestim_delta_trials__<cohort>__<source>.parquet
  <REVISION_OUT>/rebuttal_cache/prestim_delta_trials__<cohort>__<source>.meta.json
  shards: .../_shards__prestim_delta_trials__<cohort>__<source>/<sess>.parquet

Env: DISCO_ARTIFACT, DISCO_COHORT, DISCOFLOW_DATA_ROOT, DISCOFLOW_NOBAK_ROOT.

  python code/preprocessing/build_prestim_delta_trials.py --sessions ANPIX33-Arvid_discoflow-day1
  python code/preprocessing/build_prestim_delta_trials.py --validate
"""
import argparse
import glob
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # put code/ on path
import config as _cfg
import cohort as _co

# The scoring LFP lives on a DIFFERENT NFS root from the per-CL PSTHs.
NOBAK = Path(os.environ.get("DISCOFLOW_NOBAK_ROOT", "/Volumes/npx_nfs/nobak/discoflow"))
DATA_ROOT = Path(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3"))

# REVISION_OUT, never SHARED_REVISION_OUT: the latter is pinned to the raw tree on
# purpose, so writing there under DISCO_ARTIFACT=masked would label a raw build masked.
OUT_DIR = Path(_cfg.REVISION_OUT) / "rebuttal_cache"

WINDOWS = {"w1": (-1.0, -0.05), "w2": (-2.0, -0.05), "w4": (-4.0, -0.05)}
DELTA_BAND, TOTAL_BAND = (0.5, 4.0), (0.5, 40.0)
STATE = "N"
STIMULI = ("flash", "click", "puff")
MIN_SAMPLES = 32

# Sessions whose legacy ephys_stimulus_times.csv is KNOWN-WRONG (code/cohort.py and
# code/session_stim_policy.csv). The oracle used that CSV, so these defects are inside
# M5 today; they are carried here for fidelity and reported rather than silently fixed.
LEGACY_DEFECTS = {
    "ANPIX36-Russell_discoflow-day2":
        "154/159 click rows carry an earlier click's onset (median 62 s early); "
        "flash and puff unaffected",
    "ANPIX41-Pipsqueak_discoflow-day1":
        "3 spurious double-detections 0.206 s after a real stimulus, each with its own "
        "scoring row",
    "ANPIX48-Theo_discoflow-day1":
        "1 spurious click 0.208 s after a real one, with its own scoring row",
}


def _norm_cols(df):
    df.columns = [str(c).strip().lstrip("﻿").lower() for c in df.columns]
    return df


def legacy_trials(subject, day):
    """The oracle's trial list for one session, or None if the inputs are absent.

    DELIBERATELY does NOT strip whitespace from `state` or `arousal`. The oracle compares
    the raw cell against "N" / "Y", and two sessions depend on it: Joker day2 has two
    rows scored 'N ' (excluded -> 388 not 390) and Humphrey day2 has one 'Y ' (arousal 0
    not 1). Stripping here silently adds 3 trials that M5 never saw.
    """
    d = DATA_ROOT / day / subject
    est, sc = d / "ephys_stimulus_times.csv", d / "sscoring.csv"
    if not (est.exists() and sc.exists()):
        return None
    E = pd.read_csv(est)
    if "ephys_time" not in E.columns:          # layout is  ,stimulus,ephys_time
        E = pd.read_csv(est, index_col=0)
    if "ephys_time" not in E.columns:
        return None
    S = _norm_cols(pd.read_csv(sc))
    if "state" not in S.columns or "arousal" not in S.columns:
        return None
    n = min(len(E), len(S))                    # positional merge, truncate to the shorter
    T = pd.DataFrame({
        "trial_time": E["ephys_time"].to_numpy()[:n].astype(float),
        "stimulus": E["stimulus"].to_numpy()[:n],
        "_state": S["state"].to_numpy()[:n],
        "_arousal": S["arousal"].to_numpy()[:n],
    })
    T = T[(T._state == STATE) & (T.stimulus.isin(STIMULI))].copy()
    T["arousal"] = (T._arousal == "Y").astype(int)
    return T[["trial_time", "stimulus", "arousal"]].reset_index(drop=True)


def corrected_trials(subject, day):
    """Same selection, but onsets from trial_info.csv (the CORRECTED export).

    Only for the --source trial_info comparison that answers "would M5 move". Here the
    arousal flag is trial_info's own, and 'Arousal from N' is the arousal-marked N state.
    """
    p = DATA_ROOT / day / subject / "trial_info.csv"
    if not p.exists():
        return None
    ti = pd.read_csv(p)
    base = ti.state.astype(str).str.replace(r"^Arousal from\s+", "", regex=True).str.strip()
    stim = ti.stimulus.astype(str).str.strip().str.lower()
    keep = (base == STATE) & stim.isin(STIMULI)
    return pd.DataFrame({
        "trial_time": ti.ephys_time.to_numpy()[keep.to_numpy()].astype(float),
        "stimulus": stim.to_numpy()[keep.to_numpy()],
        "arousal": ti.arousal.to_numpy()[keep.to_numpy()].astype(int),
    }).reset_index(drop=True)


def scoring_lfp(subject, day):
    """(signal, timestamps, fs, channel_name) from the deep-layer scoring LFP."""
    import xarray as xr
    hits = glob.glob(str(NOBAK / day / subject / "scoring_lfp.zarr"))
    if not hits:
        return None
    s = xr.open_zarr(hits[0])
    names = list(s["signal"].values)
    ci = next((i for i, n in enumerate(names) if "Deep" in str(n)), 0)
    da = s["lfp"] if "lfp" in s else s[list(s.data_vars)[0]]
    x = (da[ci].values if da.dims[0] == "signal" else da[:, ci].values).astype(np.float64)
    ts = s["time"].values.astype(np.float64)
    fs = 1.0 / np.median(np.diff(ts[:1000]))
    return x, ts, fs, str(names[ci])


def band_power(seg, fs):
    """(delta, total) integrated power, or (nan, nan) if the segment is unusable."""
    from scipy.signal import welch
    if len(seg) < MIN_SAMPLES or not np.isfinite(seg).all():
        return np.nan, np.nan
    f, p = welch(seg, fs=fs, nperseg=len(seg))
    dm = (f >= DELTA_BAND[0]) & (f < DELTA_BAND[1])
    tm = (f >= TOTAL_BAND[0]) & (f < TOTAL_BAND[1])
    d, tot = np.trapz(p[dm], f[dm]), np.trapz(p[tm], f[tm])
    if not (np.isfinite(d) and np.isfinite(tot) and tot > 0):
        return np.nan, np.nan
    return d, tot


def one_session(sess, source, wins):
    subject, day = sess.rsplit("_", 1)
    T = (legacy_trials if source == "legacy" else corrected_trials)(subject, day)
    if T is None or not len(T):
        return None, "no trial list"
    lfp = scoring_lfp(subject, day)
    if lfp is None:
        return None, "no scoring_lfp.zarr"
    x, ts, fs, chan = lfp

    cols = {k: ([], []) for k in wins}
    for tt in T.trial_time.to_numpy():
        for k in wins:
            a, b = WINDOWS[k]
            seg = x[np.searchsorted(ts, tt + a):np.searchsorted(ts, tt + b)]
            d, tot = band_power(seg, fs)
            cols[k][0].append(d)
            cols[k][1].append(np.nan if not np.isfinite(d) else d / tot)

    R = T.copy()
    R.insert(0, "sess", sess)
    R.insert(1, "subject", subject)
    R.insert(2, "day", day)
    for k in wins:
        # w1 carries the oracle's column names so a consumer can swap files unchanged.
        ab, re_ = ("abs_delta", "rel_delta") if k == "w1" else (f"abs_{k}", f"rel_{k}")
        R[ab], R[re_] = cols[k][0], cols[k][1]
    primary = "abs_delta" if "w1" in wins else f"abs_{sorted(wins)[0]}"
    R = R[np.isfinite(R[primary])].reset_index(drop=True)
    R.attrs["channel"] = chan
    R.attrs["fs"] = fs
    return R, chan


def sessions_for_cohort():
    """Every (subject, day) in DISCO_COHORT that has the inputs on disk."""
    out = []
    for sub in _co.SUBJECTS:
        for day in _co.EXPERIMENTS:
            if (DATA_ROOT / day / sub).is_dir():
                out.append(f"{sub}_{day}")
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", help="comma-separated sess keys; default = the cohort")
    ap.add_argument("--source", choices=["legacy", "trial_info"], default="legacy",
                    help="legacy = the oracle's pre-correction onsets (default)")
    ap.add_argument("--windows", default="w1",
                    help="comma-separated from w1,w2,w4 (w1 = the oracle's 0.95 s)")
    ap.add_argument("--validate", action="store_true",
                    help="outer-join the result against the oracle and report both directions")
    ap.add_argument("--rebuild", action="store_true", help="ignore existing shards")
    args = ap.parse_args()

    wins = [w.strip() for w in args.windows.split(",") if w.strip()]
    bad = [w for w in wins if w not in WINDOWS]
    if bad:
        raise SystemExit(f"unknown window(s) {bad}; expected from {sorted(WINDOWS)}")

    print(_cfg.describe())
    # COHORT in the shard AND the output name. A --sessions run is a PARTIAL build and
    # says so in the filename too: a file called ...__extended__... that actually holds
    # four sessions is exactly how a cohort leaks into a manifest that then records a
    # coverage the file does not have.
    tag = f"{_co.COHORT}__{args.source}"
    if args.sessions:
        n_req = len([x for x in args.sessions.split(",") if x.strip()])
        tag += f"__partial{n_req}"
    shard_dir = OUT_DIR / f"_shards__prestim_delta_trials__{tag}"
    out = OUT_DIR / f"prestim_delta_trials__{tag}.parquet"
    meta = OUT_DIR / f"prestim_delta_trials__{tag}.meta.json"
    shard_dir.mkdir(parents=True, exist_ok=True)

    if out.exists() and not args.validate:
        raise SystemExit(f"REFUSING to overwrite an existing product: {out}\n"
                         "Move it aside yourself if a rebuild is genuinely wanted.")

    sess_list = ([s.strip() for s in args.sessions.split(",") if s.strip()]
                 if args.sessions else sessions_for_cohort())
    if "w1" in wins:
        print("\n*** window w1 = (-1.0, -0.05) s = 0.95 s. At 100 Hz this resolves "
              "nothing below ~1.05 Hz,\n    so the 0.5-1 Hz slow oscillation is absent "
              "from the 0.5-4 Hz band. It is what the\n    oracle (and therefore M5) "
              "used. Add w4 for the trustworthy number. ***")
    print(f"\n{len(sess_list)} session(s) | source={args.source} | windows={wins}\n")

    frames, skipped, channels = [], {}, {}
    for i, sess in enumerate(sess_list, 1):
        shard = shard_dir / f"{sess}__{'-'.join(wins)}.parquet"
        if shard.exists() and not args.rebuild:
            frames.append(pd.read_parquet(shard))
            print(f"  [{i}/{len(sess_list)}] {sess:40s} cached")
            continue
        R, note = one_session(sess, args.source, wins)
        if R is None:
            skipped[sess] = note
            print(f"  [{i}/{len(sess_list)}] {sess:40s} SKIP ({note})")
            continue
        channels[sess] = note
        R.to_parquet(shard, index=False)        # shard first: a kill costs one session
        frames.append(R)
        flag = "  <- LEGACY DEFECT" if sess in LEGACY_DEFECTS else ""
        print(f"  [{i}/{len(sess_list)}] {sess:40s} {len(R):>6,} trials{flag}", flush=True)

    if not frames:
        raise SystemExit("nothing built")
    A = pd.concat(frames, ignore_index=True)
    print(f"\n{len(A):,} trials | {A.sess.nunique()} sessions | "
          f"{A.subject.nunique()} animals | {int(A.arousal.sum()):,} arousal "
          f"({A.arousal.mean():.0%})")
    defects = sorted(set(A.sess.unique()) & set(LEGACY_DEFECTS))
    if defects and args.source == "legacy":
        print("\nKNOWN-WRONG legacy onsets present in this build "
              "(code/session_stim_policy.csv):")
        for s in defects:
            print(f"  {s}: {LEGACY_DEFECTS[s]}")

    if args.validate:
        validate(A, wins)
        return

    A.to_parquet(out, index=False)
    meta.write_text(json.dumps({
        "artifact": _cfg.ARTIFACT, "cohort": _co.COHORT, "source": args.source,
        "partial_build": bool(args.sessions),
        "sessions_requested": (sess_list if args.sessions else "full cohort"),
        "windows": {k: list(WINDOWS[k]) for k in wins},
        "delta_band_hz": list(DELTA_BAND), "total_band_hz": list(TOTAL_BAND),
        "state": STATE, "stimuli": list(STIMULI),
        "lfp_root": str(NOBAK), "data_root": str(DATA_ROOT),
        "channels": channels, "skipped": skipped,
        "n_trials": int(len(A)), "n_sessions": int(A.sess.nunique()),
        "n_animals": int(A.subject.nunique()),
        "legacy_defects_present": {s: LEGACY_DEFECTS[s] for s in defects},
        "short_window_warning": (
            "w1 = 0.95 s at 100 Hz resolves nothing below ~1.05 Hz; the 0.5-1 Hz slow "
            "oscillation is absent from the nominal 0.5-4 Hz band and the sign of the "
            "absolute-delta -> arousal relationship flips. M5 uses w1."),
    }, indent=2))
    print(f"\nwrote {out}\nwrote {meta}")


def validate(A, wins):
    """Outer join against the oracle. BOTH directions, with an indicator -- an inner
    join hides every row invented and every row missed."""
    oracle = (Path(_cfg.SHARED_REVISION_OUT) / "rebuttal_cache" /
              "prestim_delta_abs_rel.parquet")
    O = pd.read_parquet(oracle)
    O = O[O.sess.isin(A.sess.unique())].copy()
    # Join on a 6-decimal key. trial_time reaches the two files by different routes
    # (CSV text -> float here, parquet float64 there) and one Arvid onset differs by a
    # single ULP, 4.5e-13 s. Trials are seconds apart, so 1 us cannot collide two of
    # them; an exact float key would report that ULP as a row invented AND a row missed.
    Av, Ov = A.copy(), O
    Av["_k"] = Av.trial_time.round(6)
    Ov["_k"] = Ov.trial_time.round(6)
    key = ["sess", "_k"]
    m = Av.merge(Ov, on=key, how="outer", indicator=True, suffixes=("_mine", "_oracle"))
    n_both = int((m._merge == "both").sum())
    only_mine = int((m._merge == "left_only").sum())
    only_oracle = int((m._merge == "right_only").sum())
    print(f"\n--- VALIDATION vs {oracle.name} (restricted to the sessions built) ---")
    print(f"  rows mine {len(A):,} | rows oracle {len(O):,}")
    print(f"  matched {n_both:,} | only-in-mine {only_mine} | only-in-oracle {only_oracle}")
    b = m[m._merge == "both"]
    ar = (b.arousal_mine.to_numpy() == b.arousal_oracle.to_numpy())
    print(f"  arousal exact: {ar.sum():,}/{len(b):,} ({ar.mean():.6f})")
    for mine in ("abs_delta", "rel_delta"):
        if f"{mine}_mine" not in b.columns:
            print(f"  {mine}: not built (windows={wins}) -- nothing to compare")
            continue
        x, y = b[f"{mine}_mine"].to_numpy(), b[f"{mine}_oracle"].to_numpy()
        rel = np.abs(x - y) / np.maximum(np.abs(y), 1e-300)
        print(f"  {mine}: max rel diff {np.nanmax(rel):.3e} | "
              f"exact(rtol=1e-12) {int(np.isclose(x, y, rtol=1e-12).sum()):,}/{len(b):,}")
    if only_mine or only_oracle:
        print("\n  unmatched rows by session:")
        print(m[m._merge != "both"].groupby(["sess", "_merge"], observed=True)
              .size().to_string())


# ── RECOVERY NOTES ───────────────────────────────────────────────────────────────
# How each piece was pinned down, so the next person does not repeat it.
#
# 1. WINDOW AND BANDS. prestim_delta_windows.parquet (the sibling product, which DOES
#    have a producer and recomputes delta on the same trials over 1/2/4 s) matches the
#    oracle's abs_delta/rel_delta BIT FOR BIT in its abs_w1/rel_w1 columns, on all
#    13,016 rows; w2 and w4 correlate only 0.68 / 0.63. That identifies the window as
#    (-1.0, -0.05) with no ambiguity. revision/outputs/build_delta_abs_rel.log -- the
#    lost producer's own log -- states it in the first line and confirms the bands.
#
# 2. TRIAL SOURCE IS THE LEGACY CSV, NOT trial_info.csv. Nearest-neighbour matching
#    against today's trial_info.csv matches 100% on exactly four sessions (Arvid day1,
#    Marcus day1, Bert day2, Goudacris day1) and 0% everywhere else, with median offsets
#    of -10 .. +37 ms. Those four are precisely the sessions TRIAL_INFO.md lists as
#    needing no stimulus-time correction (Bert day2 because it has no corrected export
#    at all). That is a VINTAGE signature, not a recipe mismatch -- and it localises the
#    source to the pre-correction ephys_stimulus_times.csv, which matches 1.000 on all
#    37 sessions. Those legacy CSVs have not been touched since 2023/2024, so the
#    reconstruction is exact rather than approximately-right.
#
# 3. STATE/STIMULUS FILTER. Krapotkin is the only oracle animal carrying a `movie`
#    stimulus, and its dropped trials are exactly and only its movie trials
#    (426 -> 304 day1, 579 -> 411 day2). Hence stimulus in {flash, click, puff}.
#
# 4. THE RAW-STRING COMPARE. Three residual rows were explained by whitespace:
#    Joker day2 has two rows scored 'N ' and Humphrey day2 one cell 'Y '. The oracle
#    excludes the former and scores the latter 0, i.e. it compares the raw cell. See
#    legacy_trials().
#
# 5. THE 38th SESSION. The log reports a 13,272-trial / 38-session input list against a
#    13,016 / 37 output. The input is delta_trials.parquet (13,272 rows, 38 sessions,
#    3,919 arousal -- itself undocumented); the extra session is ANPIX49-Rambo day1
#    (256 trials, 180 arousal), which was dropped from the cohort on 2026-09-15 and
#    whose scoring files no longer exist. So the oracle's 37 sessions are what remains,
#    and this script reaches them from the cohort list without needing delta_trials.
#
# 6. WHAT IS STILL WRONG INSIDE M5. The legacy CSV is flagged in code/cohort.py as an
#    alignment reference only, known-wrong for several sessions. One of them, Russell
#    day2, is in the oracle: 154 of its 159 click rows carry an earlier click's onset,
#    median 62 s early. ~57 of M5's 13,016 trials therefore have their pre-stimulus
#    window measured in the wrong place. Correct onsets exist (trial_info.csv);
#    --source trial_info builds with them.

if __name__ == "__main__":
    main()
