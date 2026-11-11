"""Stage pre-stimulus cortical firing on REM arousal trials for the R mixed models.

WHY THIS EXISTS. fig S28 drew asterisks from scipy.stats.mannwhitneyu computed inside
the figure: ten tests for the per-area panel and up to thirty for the area x stimulus
grid, none corrected, none respecting that trials nest within probes within animals.
That is the last figure in the paper doing its own inference. The fits now live in
code/analysis/14_arousal_prestim_lmm.R and the figure reads the contrasts back.

Panel A is NOT staged here and needs no model: arousal probability by modality within
REM is already Table S1 panel B, fitted as a binomial GLMM with BH-FDR. The figure
should cite that rather than recompute a chi-square.

GRAIN. One row per (probe, region, trial). `pre_pop` is already a population mean over
the units of that region on that probe, so the row is the natural observation; probes
are NOT averaged within animal first, as the figure does for plotting, because the
model carries that level as a random effect instead.

Reads:  <revision>/rebuttal_cache/arousal_from_r_trials.parquet   NO PRODUCER - see
                                                   code/qc/audit_data_provenance.py
Writes: data/r_stats/<artifact>/arousal_prestim/inputs/per_trial_region.csv

READING THAT FILE FROM SHARED_REVISION_OUT (THE RAW TREE) IS CORRECT -- DO NOT "FIX" IT.
The only column any consumer takes from it is `pre_pop`, a PRE-stimulus population rate.
The stimulus-offset mask edits fr_hz over [0.1975, 0.3425] s AFTER the stimulus
(ARTIFACT_WIN_S = 0.195-0.220 s plus the causal kernel's forward reach), so nothing it
touches can reach a pre-stimulus window. `pre_pop` is therefore artifact-invariant by
construction, exactly like the d' inputs in build_empirical_dprime.py, and a raw read is
the right read rather than a leak. The file's `evk_inc` column IS post-stimulus and would
NOT be invariant -- but no consumer reads it (verified 2026-11-02 across
stage_arousal_prestim_for_r.py, build_fig5_for_r.py and figS28_prestim_arousal_rem.py).
If a future consumer starts using evk_inc, this reasoning expires and the input must fork
on the artifact.

The open issue with this file is REPRODUCIBILITY, not provenance: it has no producer, so
a reviewer cannot regenerate it. That is tracked separately.

Run: python code/preprocessing/stage_arousal_prestim_for_r.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as _cfg

FLOOR = 0.01
# the nine cortical areas fig S28 panels B and C show, in the figure's own order
CTX = ["VISp", "VISl", "VISam", "VISa", "VISpm", "SSp", "MOp", "MOs", "ACA", "RSP"]
# Panel B pools EVERY stimulus, including movie: the comparison is about what preceded
# an arousal, not about which stimulus followed. Restricting to the three standard
# stimuli changes SSp from +21% to -18% -- i.e. it flips the sign of a published cell --
# so the pooled panel must keep them. Panel C is a flash/click/puff grid and the R
# script filters to PANEL_C_STIMS itself.
PANEL_C_STIMS = ["flash", "click", "puff"]


def main():
    src = _cfg.SHARED_REVISION_OUT / "rebuttal_cache" / "arousal_from_r_trials.parquet"
    d = pd.read_parquet(src)
    print(f"read {len(d):,} rows from {src.name}")

    for c in ("sep", "region", "stim", "state"):
        d[c] = d[c].astype(str)

    # FAMILY for panel D, derived from the Allen hierarchy exactly as the figure does:
    # cortex and brainstem from regions.py, thalamus as anything under TH except the
    # habenula, and EXCLUDE_REGIONS_ALWAYS (AT) dropped. Derived, not hand-listed: a
    # hand-written thalamic list once wrongly included AT and halved the apparent effect.
    import regions as _R
    try:
        from brainglobe_atlasapi import BrainGlobeAtlas as _BGA
    except ImportError:
        from bg_atlasapi import BrainGlobeAtlas as _BGA
    _atlas = _BGA("allen_mouse_25um")
    _OUT = getattr(_R, "EXCLUDE_REGIONS_ALWAYS", set())
    _HAB = {"MH", "LH"}

    def _under(a, par):
        try:
            return par in _atlas.get_structure_ancestors(str(a))
        except Exception:
            return False

    def _fam(r):
        r = str(r)
        if r in _OUT:
            return None
        if r in _R.CORTEX_SET:
            return "cortex"
        if r in _R.BRAINSTEM_SET:
            return "brainstem"
        if r not in _HAB and _under(r, "TH"):
            return "thalamus"
        return None

    d["family"] = d.region.map(_fam)
    print("  families:", d.family.value_counts(dropna=False).to_dict())
    # panels B and C are cortical AREAS; panel D is the three families
    d["in_panel_bc"] = d.region.isin(CTX).astype(int)
    d = d[d.family.notna()].copy()
    d = d[d.state.isin(["R", "Arousal from R"])]

    # outcome: arousal vs maintained sleep. "R" is the reference (stayed asleep).
    d["outcome"] = np.where(d.state == "Arousal from R", "arousal", "asleep")
    d["animal"] = d.sep.str.split("_discoflow").str[0]
    d["session"] = d.sep.str.rsplit("_", n=1).str[0]
    d["log2_pre"] = np.log2(d.pre_pop.astype(float).clip(lower=FLOOR))

    # 0/1, never True/False: R reads Python booleans as character and then
    # `d$x & ...` fails. Same trap as the phasic/tonic staging.
    d["in_panel_c"] = d.stim.isin(PANEL_C_STIMS).astype(int)

    cols = ["animal", "session", "sep", "region", "family", "stim", "in_panel_bc",
            "in_panel_c", "outcome", "log2_pre",
            "pre_pop", "n_units", "trial_time"]
    out_dir = _cfg.R_STATS / "arousal_prestim" / "inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "per_trial_region.csv"
    d[cols].to_csv(out, index=False)

    print(f"wrote {out}")
    print(f"  {len(d):,} rows | {d.animal.nunique()} animals | {d.sep.nunique()} probes | "
          f"{d.region.nunique()} areas")
    print("\narousal trials per area (the panels with too few are the grey cells):")
    t = d.pivot_table(index="region", columns="outcome", values="log2_pre",
                      aggfunc="size").fillna(0).astype(int)
    print(t.reindex(CTX).to_string())


if __name__ == "__main__":
    main()
