"""Stage the SNr spontaneous-rate table, split by each unit's REM direction (Fig. S28).

Fig. S28 splits substantia-nigra-pars-reticulata units by the SIGN of their spontaneous
rate change in REM relative to Wake, and then asks how many of each group ALSO go down in
NREM. This script produces the one per-unit table that both the model
(code/analysis/16_snr_rem_direction_lmm.R) and the figure
(code/figures/figS28_snr_rem_direction.py) read, so the group assignment is defined
exactly once.

RATE DEFINITION -- reused, not reinvented. The spontaneous rate is whatever
build_brainstem_baseline_fr.py wrote: the unweighted mean of `fr_hz` over the
pre-stimulus window [-1, 0) s per (unit, state), pooled over stimuli, from
PSTH_DIR/*_perCL_avg.parquet. That is the Fig. S8 definition (export_spont_fr.py) applied
to the brainstem region set, and SNr is inside regions.BRAINSTEM_SET (midbrain; see the
regions.py header, which also says to report it separately from the reticular nuclei).

ARTIFACT INVARIANCE. The stimulus-offset mask edits 197.5-342.5 ms POST onset, and the
baseline window ends at 0 s, so it cannot reach these rates. Verified, not assumed: the
raw and masked copies of brainstem_baseline_fr.parquet are byte-identical
(md5 2e8a9b5bd36c29944b141a8f432b9138). The path still resolves through config, so a
masked run reads the masked tree and a future rebuild cannot silently cross the streams.

COHORT. This respects DISCO_COHORT like every other staged product. The published
Fig. S28 counts are the `published` (24-animal) cohort: SNr was recorded in 7 of those
animals over 11 insertions, and the added revision animals contribute 67 more units that
were not in the submitted figure. Running under `extended` or `standard` is legitimate
and gives different n's; the script prints the caption targets next to what it got so a
mismatch is visible rather than silent.

THE ONE CAPTION NUMBER THAT DOES NOT ROUND THE SAME WAY. All four counts (122 / 105 /
106 / 41) and five of the six medians reproduce exactly. The sixth, the NREM median of
the REM-down group, is 2.2498 Hz here against 4.6 / 2.3 / 0.9 in the caption -- it sits
0.0002 Hz BELOW the 2.25 rounding boundary. That is the 2026-09-01/02 prep_PSTHs
regeneration, not a different analysis: rebuilding this table from the archived
pre-regeneration cache (data/archive/baseline_prestimfix_2026-09-01/processed/psth_cache/
subcort/group_SNr.parquet) gives 2.2517 -> 2.3 and reproduces ALL SIX published medians,
with the counts unchanged at 122 / 105 / 106 / 41. The regeneration moved the SNr NREM
rates by ~0.002 Hz at the median (the pooled median NREM/Wake ratio went 0.797 -> 0.798),
which is the residual build_brainstem_baseline_fr.py already documents. So the figure is
reproduced; one median crosses a rounding boundary on current PSTHs and prints as 2.2.

PROVENANCE OF THE RECONSTRUCTION. figure_map.csv recorded S28 as PRODUCER LOST. The data
prep in fact survives in manuscript/FIGURES/SNr.ipynb (copy: manuscript/github/notebooks/
figures/main/SNr.ipynb), which the source search missed. That notebook reads the old
per-probe *_perCL_avg.CSV tree with a hand-written histology->region mapper, has no
cohort filter (the tree held only the published animals when it ran), and prints
"227 neurons matched across all 3 states" -- the same 227 this script selects. Its four
cells plot a k-means split (Pop 1 n=70 / Pop 2 n=157), NOT the REM-direction split, so
the published S28 panel itself is still not in it; what it confirms is the unit set and
the rate definition. Its other printed diagnostics land within the regeneration residual
(Wake>=1 Hz 167 vs 167 here; median NREM/Wake 0.849 vs 0.798; k-means 70/157 vs 71/156).

DIRECTION LABELS
    rem_dir   "down" if REM < Wake else "up"     <- defines the two groups of the figure
    nrem_dir  "down" if NREM < Wake else "up"    <- the overlap the caption reports
Exact ties are dropped (there are none in the published cohort; the count is printed).

Reads:  <revision>/brainstem_baseline_fr.parquet   (build_brainstem_baseline_fr.py)
Writes: <r_stats>/snr_rem_direction.csv            long, one row per unit x state
        <r_stats>/snr_rem_direction.meta.json

Run:    DISCO_ARTIFACT=masked DISCO_COHORT=published \
            python code/preprocessing/stage_snr_rem_direction.py
"""
import json
import sys as _sys
import time
from pathlib import Path as _P

import numpy as np
import pandas as pd

_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
import config as _cfg                                          # noqa: E402
import cohort as _cohort                                       # noqa: E402

REGION   = "SNr"
STATES   = ["W", "N", "R"]
FR_FLOOR = 1e-4            # same floor as export_spont_fr.py / the S28 source notebook

IN_PATH   = _cfg.REVISION_OUT / "brainstem_baseline_fr.parquet"
OUT_PATH  = _cfg.R_STATS / "snr_rem_direction.csv"
META_PATH = _cfg.R_STATS / "snr_rem_direction.meta.json"

# Published caption, for the honest-reporting block at the end.
TARGETS = {
    "n_rem_down": 122, "n_rem_up": 105,
    "n_down_also_nrem_down": 106, "n_up_also_nrem_down": 41,
    "med_down": (4.6, 2.3, 0.9), "med_up": (3.7, 4.0, 8.3),
}


def build():
    if not IN_PATH.exists():
        raise SystemExit(f"missing {IN_PATH}\n  run code/preprocessing/"
                         f"build_brainstem_baseline_fr.py first")
    d = pd.read_parquet(IN_PATH)
    d = d[d["region"].astype(str).str.strip() == REGION]
    d = d[d["state"].astype(str).str.strip().isin(STATES)]
    if d.empty:
        raise SystemExit(f"no {REGION} rows in {IN_PATH}")

    wide = (d.pivot_table(index=["subject_expt_probe", "cluster_ids"],
                          columns="state", values="fr")
             .reset_index())
    n_any = len(wide)
    wide = wide.dropna(subset=STATES)                 # matched across all three states
    n_matched_all = len(wide)
    wide = _cfg.select_cohort(wide)                   # DISCO_COHORT, read-time
    wide[STATES] = wide[STATES].clip(lower=FR_FLOOR)

    ties = int((wide["R"] == wide["W"]).sum())
    if ties:
        wide = wide[wide["R"] != wide["W"]].copy()
    wide["rem_dir"]  = np.where(wide["R"] < wide["W"], "down", "up")
    wide["nrem_dir"] = np.where(wide["N"] < wide["W"], "down", "up")

    wide["subject"]    = wide["subject_expt_probe"].astype(str).str.split("_").str[0]
    wide["neuron_uid"] = (wide["subject_expt_probe"].astype(str) + "_"
                          + wide["cluster_ids"].astype(str))

    long = wide.melt(id_vars=["subject", "subject_expt_probe", "neuron_uid",
                              "rem_dir", "nrem_dir"],
                     value_vars=STATES, var_name="state", value_name="firing_rate")
    long.insert(3, "region", REGION)
    long = long.rename(columns={"subject_expt_probe": "session"})
    long["state"] = pd.Categorical(long["state"], categories=STATES, ordered=True)
    long = long.sort_values(["neuron_uid", "state"]).reset_index(drop=True)
    return wide, long, dict(n_any=n_any, n_matched_all=n_matched_all, ties=ties)


def report(wide, counts):
    """Print achieved vs the published caption, one line per target."""
    g = {k: v for k, v in wide.groupby("rem_dir")}
    dn, up = g.get("down", wide.iloc[:0]), g.get("up", wide.iloc[:0])
    got = {
        "n_rem_down": len(dn), "n_rem_up": len(up),
        "n_down_also_nrem_down": int((dn["nrem_dir"] == "down").sum()),
        "n_up_also_nrem_down":   int((up["nrem_dir"] == "down").sum()),
        "med_down": tuple(round(float(dn[s].median()), 1) for s in STATES),
        "med_up":   tuple(round(float(up[s].median()), 1) for s in STATES),
    }
    print(f"\n{'target (caption)':<34}{'achieved':<22}")
    for k in TARGETS:
        ok = "OK " if got[k] == TARGETS[k] else "MISS"
        print(f"  {ok} {k:<28}{str(TARGETS[k]):<20} -> {got[k]}")
    print(f"\n  units with any state      {counts['n_any']}")
    print(f"  matched across W/N/R      {counts['n_matched_all']}")
    print(f"  after DISCO_COHORT={_cohort.COHORT:<10}{len(wide)}")
    print(f"  exact REM==Wake ties dropped  {counts['ties']}")
    print(f"  insertions {wide.subject_expt_probe.nunique()} | animals {wide.subject.nunique()}")
    top = wide.subject.value_counts()
    print(f"  most units from one animal: {top.iloc[0]} / {len(wide)} "
          f"({100 * top.iloc[0] / len(wide):.0f}%) -- hence the subject random effect")
    print("\n  unrounded medians (W / N / R):")
    print(f"    REM-down  {'  '.join(f'{dn[s].median():.4f}' for s in STATES)}")
    print(f"    REM-up    {'  '.join(f'{up[s].median():.4f}' for s in STATES)}")
    return got


def main():
    wide, long, counts = build()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(OUT_PATH, index=False)
    got = report(wide, counts)

    META_PATH.write_text(json.dumps({
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": str(IN_PATH),
        "rate_definition": "mean fr_hz over [-1, 0) s pre-stimulus, pooled over stimuli "
                           "(build_brainstem_baseline_fr.py; Fig. S8 definition)",
        "region": REGION, "states": STATES, "fr_floor": FR_FLOOR,
        "variant": _cfg.VARIANT, "artifact": _cfg.ARTIFACT, "cohort": _cohort.COHORT,
        "n_units": int(len(wide)),
        "n_insertions": int(wide.subject_expt_probe.nunique()),
        "n_subjects": int(wide.subject.nunique()),
        "ties_dropped": counts["ties"],
        "caption_targets": {k: list(v) if isinstance(v, tuple) else v
                            for k, v in TARGETS.items()},
        "achieved": {k: list(v) if isinstance(v, tuple) else v for k, v in got.items()},
    }, indent=2))
    print(f"\nwrote {len(long):,} unit x state rows -> {OUT_PATH}")
    print(f"meta -> {META_PATH}")


if __name__ == "__main__":
    main()
