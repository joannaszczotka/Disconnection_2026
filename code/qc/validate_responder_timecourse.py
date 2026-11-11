#!/usr/bin/env python
"""Does build_responder_timecourse.py reproduce the files it was reverse-engineered from?

The two fig. S23 inputs all_animals_responder_tc.parquet (NREM) and
all_animals_wake_resp_tc.parquet (wake) have no producer: they are an August 2026 build
whose script is lost. build_responder_timecourse.py is the reconstruction, so the
question is not whether its output looks reasonable but whether it IS those files.

This script answers that on the shared keys (sess, region_base, stimulus, trial_time,
bin_time), reporting for each state: how many keys are in one file and not the other, the
exact-match rate for n and for nact, and max|diff| plus the correlation for s.

READ-ONLY on the targets. It never writes to revision/outputs/*.parquet.

WHICH SESSIONS. The targets predate the 2026-09-02 stimulus-time correction, so on most
sessions every trial_time has since moved by milliseconds and a key merge finds
near-matches rather than matches. --audit prints the per-session shift so the comparison
can be read honestly; the default session list is the two whose trial times did not move,
which is where the recipe itself is actually under test.

Usage (sessions must already be built, e.g.
       SESSIONS=... python code/preprocessing/build_responder_timecourse.py):
    python code/qc/validate_responder_timecourse.py
    python code/qc/validate_responder_timecourse.py --audit
    python code/qc/validate_responder_timecourse.py SESS1,SESS2
    python code/qc/validate_responder_timecourse.py SESS1 --nearest   # shifted sessions
"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # put code/ on path
import config as _cfg
from config import PSTH_DIR, REVISION_OUT

# The targets live in the RAW revision tree only; they were never built for `masked`.
TGT = {"N": _cfg.SHARED_REVISION_OUT / "all_animals_responder_tc.parquet",
       "W": _cfg.SHARED_REVISION_OUT / "all_animals_wake_resp_tc.parquet"}
NAMES = {"N": ("s", "n", "nact"), "W": ("sr", "nr", "nactr")}
MINE = {"N": "responder_timecourse_nrem", "W": "responder_timecourse_wake"}

# Trial times unchanged since the targets were built (--audit reproduces this list).
CLEAN = ["ANPIX33-Arvid_discoflow-day1", "ANPIX44-Bert_discoflow-day2"]
KEY = ["sess", "region_base", "stimulus", "tt", "bt"]


def _k(d):
    d = d.copy()
    d["tt"] = d.trial_time.astype(float).round(4)
    d["bt"] = d.bin_time.astype(float).round(4)
    return d


def audit():
    """Per session: how far the current trial times have moved from the targets'."""
    T = pd.read_parquet(TGT["N"], columns=["sess", "trial_time"]).drop_duplicates()
    print(f"{'session':36s} {'median |dt|':>12s} {'max |dt|':>12s}  trials")
    for sess, g in T.groupby("sess"):
        fs = sorted(glob.glob(str(PSTH_DIR / f"{sess}_imec*_perCL_trials.parquet")))
        if not fs:
            print(f"{sess:36s} {'-':>12s} {'-':>12s}  NOT IN PSTH_DIR"); continue
        d = pd.read_parquet(fs[0], columns=["trial_time", "state", "bin_time"],
                            filters=[("state", "==", "N"), ("bin_time", ">", 0.0),
                                     ("bin_time", "<", 0.006)])
        cur = np.sort(d.trial_time.unique()); tgt = np.sort(g.trial_time.unique())
        if not len(cur):
            print(f"{sess:36s} {'-':>12s} {'-':>12s}  NO NREM"); continue
        i = np.clip(np.searchsorted(cur, tgt), 1, len(cur) - 1)
        dt = np.minimum(np.abs(tgt - cur[i - 1]), np.abs(tgt - cur[i]))
        print(f"{sess:36s} {np.median(dt):12.3e} {dt.max():12.3e}  {len(tgt)}")


def _realign(M, T):
    """Map each target trial_time to the NEAREST trial_time in the build, per session x
    stimulus, when the two differ by less than half the smallest inter-trial gap.

    Only for sessions the stimulus-time correction moved: there an exact key merge shares
    no keys at all, and this says how big the remaining difference is once that known,
    deliberate shift is taken out. It is a diagnostic, NOT a pass criterion -- a tolerance
    on the key is exactly the kind of near-match this script exists to refuse to call a
    match."""
    out = []
    for (sess, stim), t in T.groupby(["sess", "stimulus"], observed=True):
        m = np.sort(M[(M.sess == sess) & (M.stimulus == stim)].tt.unique())
        if not len(m):
            continue
        tt = np.sort(t.tt.unique())
        i = np.clip(np.searchsorted(m, tt), 1, len(m) - 1)
        near = np.where(np.abs(tt - m[i - 1]) <= np.abs(tt - m[i]), m[i - 1], m[i])
        tol = (np.diff(m).min() / 2 if len(m) > 1 else np.inf)
        ok = np.abs(tt - near) < tol
        t = t.copy()
        t["tt"] = t.tt.map(dict(zip(tt[ok], near[ok])))
        out.append(t.dropna(subset=["tt"]))
    return pd.concat(out, ignore_index=True) if out else T.iloc[:0]


def compare(sessions, nearest=False):
    for state in ("N", "W"):
        s_, n_, a_ = NAMES[state]
        d = Path(REVISION_OUT) / "responder_timecourse"
        # Prefer the FULL build. The old key sorted "_subset" FIRST, so a leftover
        # 2-session validation file would be re-validated after a 218-probe run and
        # print a perfect score that said nothing about the build just finished.
        cand = sorted(d.glob(f"{MINE[state]}*.parquet"),
                      key=lambda p: ("_subset" in p.name, p.name))
        if not cand:
            raise SystemExit(f"no build found in {d} -- run "
                             f"code/preprocessing/build_responder_timecourse.py first")
        mine_path = cand[0]
        M = _k(pd.read_parquet(mine_path).rename(columns={s_: "s", n_: "n", a_: "nact"}))
        M = M[M.sess.isin(sessions)]
        T = _k(pd.read_parquet(TGT[state]).rename(columns={s_: "s", n_: "n", a_: "nact"}))
        T = T[T.sess.isin(sessions)]
        if nearest:
            T = _realign(M, T)
        J = M.merge(T[KEY + ["s", "n", "nact"]], on=KEY, suffixes=("", "_t"),
                    how="outer", indicator=True)
        both = J[J._merge == "both"]
        print(f"\n=== state {state}  ({mine_path.name} vs {TGT[state].name})"
              f"{'  [trial times REALIGNED to nearest]' if nearest else ''} ===")
        print(f"  sessions            {sorted(sessions)}")
        print(f"  keys shared         {len(both):,}")
        print(f"  keys only in mine   {(J._merge == 'left_only').sum():,}")
        print(f"  keys only in target {(J._merge == 'right_only').sum():,}")
        if not len(both):
            continue
        ds = (both.s.astype(float) - both.s_t.astype(float)).abs()
        print(f"  n    exact match    {100 * (both.n == both.n_t).mean():.4f} %")
        print(f"  nact exact match    {100 * (both.nact == both.nact_t).mean():.4f} %")
        print(f"  s    max |diff|     {ds.max():.3e}")
        print(f"  s    correlation    {np.corrcoef(both.s.astype(float), both.s_t.astype(float))[0, 1]:.10f}")
        for c in ("n", "nact"):
            bad = both[both[c] != both[c + "_t"]]
            if len(bad):
                print(f"  {c} mismatching groups: "
                      f"{bad.groupby(['sess', 'region_base', 'stimulus']).size().to_dict()}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    if "--audit" in args:
        audit(); sys.exit(0)
    nearest = "--nearest" in args
    sess = [s for a in args if not a.startswith("--") for s in a.split(",") if s] or CLEAN
    print(_cfg.describe().splitlines()[0])
    compare(sess, nearest)
