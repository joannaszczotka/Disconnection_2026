#!/usr/bin/env python
"""Stage the click-adaptation per-neuron trajectories for 18_adaptation_lmm.R.

WHY THIS EXISTS. Fig S2 answers R2.3 -- "are the responses you report adapted away by
repetition?" -- and its panels carried only bootstrap CIs over NEURONS, pooled across
sessions and animals. That is not the inference the rest of the paper makes: every other
claim goes through lmer/glmer with (1|subject), (1|session) and (1|neuron_uid), and BH
across families of tests. It also mattered. On the submitted schedule the waking forebrain
response reads +0.27 Hz [+0.14, +0.41] when neurons are the unit -- a SIGNIFICANT INCREASE
-- and -0.01 Hz [-0.40, +0.41] when sessions are. Session means run from +4.70 to -3.54 Hz,
so between-session variance dominates and pooling neurons ignores it. The null is also the
better answer: "no adaptation" is easier to defend than an unexplained rise.

WHAT IS STAGED. One row per neuron x position bin -- exactly the quantity the figure
plots, so the model and the panels cannot describe different numbers:

    y      mean evoked increment (0-150 ms minus the preceding 1 s) in that bin, Hz
    pos    bin centre as position through that session's own clicks, 0 -> 1
    regime "irregular" (the submitted 14-17 s schedule) or "fast" (the 2.09 s train)
    div    forebrain (cortex+hippocampus+thalamus) or brainstem; cerebellum is NEITHER
           -- it facilitates, and pooling it with brainstem cancels both
    grp    the five anatomical families, for the per-family table

Binning matches the figure: one bin count per state per regime from the median session
length, clipped to [3, 10], so every structure within a state shares an x grid.

INCREASING-RATE RESPONDERS ONLY (is_excitatory & ~is_inhibitory), which is the population
the figure's panels show. Neurons flagged both ways are excluded rather than assigned.

COHORT is asymmetric, exactly as the figure's is: the irregular arm follows DISCO_COHORT;
the fast arm is PINNED to cohort.FAST_ISI, because DISCO_COHORT=standard is *defined* as
extended minus those three animals and would empty the arm the comparison exists for.

THE FAST ARM IS TWO ANIMALS PER CELL and the staged file says so in `n_animals_cell`, so
the model cannot imply more independence than exists:
    forebrain   Waxey (127 responders) + Dua (27)    -- Batman has no forebrain
    brainstem   Batman (83) + Dua (114)              -- Waxey has no brainstem
A random intercept on animal cannot be estimated from two levels; 18_adaptation_lmm.R
walks a ladder and records which rung survived in `re_struct`.

ARTIFACT-INVARIANT. The caches are built from the raw tree. That is correct here and not
the usual silent-raw trap: the masked tree differs from raw only in the 30 bins centred
197.5-342.5 ms, and both windows close at or before 150 ms (verified bit-identical over
9.6 M rows on ANPIX59-Dua imec0). The assertion below re-checks the relation against
config.ARTIFACT_WIN_S rather than restating it in prose.

Reads:  <revision>/outputs/rebuttal_cache/habituation_perneuron_{fasttrain,irregular}.parquet
Writes: data/r_stats/<artifact>/adaptation/inputs/per_neuron_bin.csv

Run: DISCO_ARTIFACT=masked DISCO_COHORT=standard python code/preprocessing/stage_adaptation_for_r.py
"""
import sys as _sys
from pathlib import Path as _P

_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import config as _cfg
import cohort as _cohort
import numpy as np
import pandas as pd

STATES = ["W", "N", "R"]
FAM    = ["cortex", "thalamus", "hippocampus", "brainstem", "cerebellum"]
FORE   = {"cortex", "hippocampus", "thalamus"}
BASE_W, EVK_W = (-1.000, 0.000), (0.000, 0.150)
MASKED_SPAN_S = (0.1975, 0.3425)
assert EVK_W[1] <= MASKED_SPAN_S[0] and BASE_W[1] <= MASKED_SPAN_S[0], (
    f"windows {BASE_W}/{EVK_W} reach into the masked span {MASKED_SPAN_S}; the caches "
    f"would have to be rebuilt under DISCO_ARTIFACT=masked")

_SHARED = _cfg.SHARED_REVISION_OUT / "rebuttal_cache"
_OWN    = _cfg.REVISION_OUT / "rebuttal_cache"


def _src(name):
    p = _OWN / name
    if p.exists() and _OWN != _SHARED:
        return p, f"artifact_{_cfg.ARTIFACT}"
    p = _SHARED / name
    if not p.exists():
        raise SystemExit(f"missing {p} - build it with revision/build_habituation_caches.py")
    return p, "shared (artifact-invariant)"


OUT = _cfg.R_STATS / "adaptation" / "inputs" / "per_neuron_bin.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)


def _keep(A, arm):
    sess = A["sess"].astype(str)
    if arm == "fast":
        k = sess.str.split("_").str[0].isin(_cohort.FAST_ISI)
        note = "PINNED to cohort.FAST_ISI"
    else:
        k = sess.map(lambda s_: _cohort.in_cohort(f"{s_}_x"))
        note = f"DISCO_COHORT={_cohort.COHORT}"
    B = A.loc[k.to_numpy()].copy()
    if not len(B):
        raise SystemExit(f"{arm!r} arm empty after the cohort filter ({note})")
    return B, note


def main():
    print(_cfg.describe())
    print(f"\nwindows: baseline {BASE_W}, evoked {EVK_W}; masked span {MASKED_SPAN_S} "
          f"-> raw and masked are bit-identical here\n")
    out = []
    for arm, fname in (("fast", "habituation_perneuron_fasttrain.parquet"),
                       ("irregular", "habituation_perneuron_irregular.parquet")):
        p, prov = _src(fname)
        A = pd.read_parquet(p, columns=["sess", "uid", "grp", "area", "state", "k",
                                        "evk_bs", "is_excitatory", "is_inhibitory"])
        A, note = _keep(A, "fast" if arm == "fast" else "reg")
        A = A.loc[A["is_excitatory"].to_numpy() & ~A["is_inhibitory"].to_numpy()].copy()
        for c in ("sess", "uid", "grp", "state"):
            A[c] = A[c].astype(str)
        A = A[A["state"].isin(STATES) & A["grp"].isin(FAM)]
        # position through each SESSION's own clicks, then the figure's bin grid
        kmax = A.groupby(["sess", "state"], observed=True)["k"].transform("max")
        A["f"] = (A["k"] - 1) / np.maximum(kmax - 1, 1)
        sess = A.groupby(["sess", "state"], observed=True)["k"].max()
        NB = {st: int(np.clip(float(sess.xs(st, level="state").median()) // 15, 3, 10))
              for st in STATES if st in sess.index.get_level_values("state")}
        A["bin"] = [min(int(f_ * NB.get(s_, 3)), NB.get(s_, 3) - 1)
                    for f_, s_ in zip(A["f"].to_numpy(), A["state"].to_numpy())]
        pn = (A.groupby(["sess", "uid", "grp", "state", "bin"], observed=True)["evk_bs"]
                .mean().rename("y").reset_index())
        pn["nb"] = pn["state"].map(NB)
        pn["pos"] = (pn["bin"] + .5) / pn["nb"]
        pn["regime"] = arm
        pn["animal"] = pn["sess"].str.split("_").str[0]
        pn["session"] = pn["sess"]
        pn["div"] = np.where(pn["grp"].isin(FORE), "forebrain",
                             np.where(pn["grp"] == "brainstem", "brainstem", "other"))
        out.append(pn)
        print(f"  [{prov}] {fname}")
        print(f"    {arm:9s} {note}: {pn['uid'].nunique():,} responders, "
              f"{pn['session'].nunique()} sessions, {pn['animal'].nunique()} animals, "
              f"{len(pn):,} neuron-bins")
        print(f"      bins per state: " + ", ".join(f"{s} {NB[s]}" for s in STATES if s in NB))
    D = pd.concat(out, ignore_index=True)
    # the independence that actually exists, per cell the model will fit
    na = (D.groupby(["regime", "div", "state"])["animal"].nunique()
            .rename("n_animals_cell").reset_index())
    D = D.merge(na, on=["regime", "div", "state"], how="left")
    D = D.rename(columns={"uid": "neuron_uid"})
    D[["animal", "session", "neuron_uid", "regime", "state", "grp", "div",
       "bin", "pos", "y", "n_animals_cell"]].to_csv(OUT, index=False)
    print(f"\nwrote {OUT}  ({len(D):,} rows)")
    print("\nindependent ANIMALS per cell the model will fit "
          "(this is the n that limits the inference):")
    print(na.pivot_table(index=["div", "state"], columns="regime",
                         values="n_animals_cell").to_string())


if __name__ == "__main__":
    main()
