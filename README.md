# Sensory disconnection in sleep — code & figures

This repository contains the analysis code, figures, and tables accompanying:

> **Neuronal mechanisms of sensory disconnection in sleep**
> Joanna Szczotka, Graham Findlay, Tess Durham, William Marshall, Chiara Cirelli, Giulio Tononi
> *(in preparation / under review)*

The study characterizes how sensory responsiveness changes across NREM and REM sleep using high-density Neuropixels recordings from > 31,000 neurons across > 50 brain regions in mice, exposed to flash, click, and air-puff stimuli during natural sleep–wake cycles.

## Repository layout

```
Disconnection/
├── code/
│   ├── preprocessing/   Build/export scripts: parquet caches + R-ready CSVs
│   ├── analysis/        R (and one Python) mixed-model scripts → stats CSVs
│   ├── figures/         Scripts that render each main and supplementary figure
│   └── tables/          DOCX renderers for the supplementary tables
├── data/                Local-only — see "Data" below. NOT in the GitHub repo.
│   ├── processed/       Parquet caches (PSTHs, responders, baselines, LFPs, ...)
│   └── r_stats/         CSVs of mixed-model contrasts and emmeans
├── figures/             Rendered PNG + PDF outputs — regenerated locally, NOT in the GitHub repo
└── tables/              Rendered CSV + DOCX outputs — regenerated locally, NOT in the GitHub repo
```

## Data

Raw and processed data are hosted on **G-Node Infrastructure (GIN)**:

- https://gin.g-node.org/joannaszczotka/disconnection-data

After cloning, place the contents of the data archive into `Disconnection/data/` so that `data/processed/` and `data/r_stats/` sit alongside `code/` and `figures/`. Scripts locate data relative to the repository root (`Path(__file__).resolve().parents[2]` in Python, `here::here()` in R), so no path editing is needed.

To rebuild processed caches from raw recordings (slow, requires lab data access), override the raw-data root with:

```bash
export DISCOFLOW_DATA_ROOT=/path/to/raw/data
```

## Pipeline

The pipeline runs **preprocessing → analysis → figures/tables**. Preprocessing
turns raw recordings into the parquet caches and R-ready CSVs under `data/`; the
R scripts in `analysis/` fit the mixed models and write contrast/emmeans CSVs to
`data/r_stats/`; the `figures/` and `tables/` scripts then read those outputs.

### 1. Preprocessing (`code/preprocessing/`)

Rebuilds `data/processed/` and the R-ready CSVs from raw recordings (requires
lab data access). Roughly:

```bash
python code/preprocessing/prep_PSTHs.py                 # stimulus-locked PETHs per cluster
python code/preprocessing/detect_responders.py          # responder detection (MWU + BH-FDR)
python code/preprocessing/build_psth_cache.py           # per-region PSTH parquet caches
python code/preprocessing/build_responder_dataframe.py  # responder + histology dataframe
python code/preprocessing/build_trial_dataframe.py      # trial-level dataframe
python code/preprocessing/build_baselines_dataframe.py  # baseline firing-rate frames
python code/preprocessing/export_arousal_inclusion.py   # arousal-inclusion model inputs (DISCO_VARIANT=arousal)
python code/preprocessing/extract_evoked_lfps.py        # evoked LFPs from raw recordings
python code/preprocessing/build_lfp_cache.py            # processed evoked-LFP parquet
python code/preprocessing/build_cos_for_r.py            # cosine-similarity CSVs for R
python code/preprocessing/build_popclass_for_R.py       # population-class data for the GLMM
# export_* helpers produce the per-analysis R-ready CSVs (counts, latencies, spont FR, ...)
```

### 2. Analysis — mixed models (`code/analysis/`)

R scripts that fit the GLMM/LMM models and write contrast/emmeans CSVs to
`data/r_stats/`. Numbered by analysis step; the gaps (7) are retired steps.

```bash
Rscript code/analysis/1_arousal_glmm.R             # Fig 1H  / Table S2  — stimulus-evoked arousal
Rscript code/analysis/2_responders_glmm.R          # Fig 2   / Table S3  — neuron-level responders
Rscript code/analysis/3_trialcountA_glmm.R         # Fig S8A / Table S4A — trial-count covariate
Rscript code/analysis/3_trialcountB_glmm.R         # Fig S8B / Table S4B — matched-power subset
Rscript code/analysis/4_spont_fr_lmm.R             # Fig S10 / Table S5  — baseline firing rate
Rscript code/analysis/5_baselineslog_lmm.R         # Fig S11 / Table S6  — responder vs non-responder FR
Rscript code/analysis/6_latency_lmm.R              # Fig S17b/ Table S7  — response latencies
Rscript code/analysis/8_unit_classes_glmm.R        # Fig 4   / Table S8  — population-class membership
Rscript code/analysis/9_cosinesimilarity_lmm.R     # Fig 4   / Table S9  — cortex cosine retention
Rscript code/analysis/10_subcx_cos_lmm.R           # Fig S19             — subcortical cosine
Rscript code/analysis/11_OFF_class_BH_slope_lmm.R  #           Table S10 — OFF-period effects, NREM cortex
Rscript code/analysis/12_fig5_mechanism_lmm.R      # Fig 5   / Table S11 — the mechanism models
Rscript code/analysis/13_phasic_tonic_lmm.R        # Fig S27 / Table S14 — phasic vs tonic REM
Rscript code/analysis/14_arousal_prestim_lmm.R     # Fig S28 / Table S15 — pre-stimulus firing on arousal trials
Rscript code/analysis/15_crowding_lmm.R            # Fig S25 / Table S13 — REM crowding and discriminability
Rscript code/analysis/16_snr_rem_direction_lmm.R   # Fig S29             — SNr by REM rate direction
Rscript code/analysis/17_brainstem_ei_lmm.R        # Fig S26 / Table S12 — brainstem E/I firing by state
Rscript code/analysis/18_adaptation_lmm.R          # Fig S2  / Table S1  — adaptation across a session
Rscript code/analysis/19_arousal_inclusion_glmm.R  # Fig S9              — arousal as covariate, not exclusion
```

Figure and table numbers above follow `code/qc/figure_map.csv` and the table filenames.
Some of these scripts' own header comments still quote pre-revision numbers; the mapping
here is the current one.

### 3. Figures (`code/figures/`)

Each script reads the processed parquets / `r_stats` CSVs and writes PNG + PDF to
`figures/`. **Every script is named for the figure it draws**; the authority for that
mapping is `code/qc/figure_map.csv`, which also records confidence per figure and the
panels that are Blender renders with no script (fig 1 A-G, S5 A-C, S10a, S17a).

```bash
# Main figures
python code/figures/fig1_arousalf_glmm.py              # Fig 1H  — arousal rate by state x modality (GLMM)
python code/figures/fig2_brainwide_responders_glmm.py  # Fig 2   — brain-wide responders
python code/figures/fig3_psth.py                       # Fig 3   — PSTH + evoked LFP per region
python code/figures/fig3_main_regions.py               # Fig 3   — eight representative regions by division
python code/figures/fig4_cosine.py                     # Fig 4   — cortex cosine retention
python code/figures/fig4_popclass.py                   # Fig 4   — population-class violins
python code/figures/fig5_mechanism.py                  # Fig 5   — OFF timing and REM crowding (see NOTE below)
python code/figures/fig5_summary.py                    # Fig 5   — the summary schematics only

# Supplementary figures
python code/figures/figS1_exogeneity.py                # S1   — stimulus delivery is not contingent on brain state
python code/figures/figS2_click_adaptation.py          # S2a/b — the submitted click schedule does not habituate
python code/figures/figS3_recording_coverage.py        # S3b  — region coverage      (DISCO_COHORT=extended)
python code/figures/figS4_incr_decrFR.py               # S4   — increased / decreased FR responses
python code/figures/figS4b_crossmodal_suppressed.py    # S4b  — cross-modal suppressed units
python code/figures/figS6_S7_S9_modality_supplements.py  # S6, S7 — per-modality supplements (also draws S9 A,B)
python code/figures/figS9_arousal_inclusion.py           # S9   — arousal-inclusion controls, 7 panels
python code/figures/figS8_trials.py                    # S8   — trial count does not explain REM suppression
python code/figures/figS10b_spontaneousFRtables.py     # S10b — baseline firing rates
python code/figures/figS11_baseline_responders_vs_nonresponders.py  # S11 — responder vs non-responder baseline FR
python code/figures/figS17b_latencytables.py           # S17b — response-latency heatmaps
python code/figures/figS18_crossmodal_tuning.py        # S18  — cross-modal identity overlap
python code/figures/figS19_subcortical_cosine.py       # S19  — subcortical cosine retention
python code/figures/figS20_cortex_cosine_composite.py  # S20  — cortical cosine composite
python code/figures/figS20a_cosine_split_by_cortices.py  # S20a — cosine by region x stimulus
python code/figures/figS20b_v2_cos_by_OFF_stratum.py   # S20b — cosine trajectory by OFF stratum
python code/figures/figS21_OFFonset_popclass.py        # S21  — OFF-onset class composition
python code/figures/figS22_cosine_controls.py          # S22  — cosine similarity controls
python code/figures/figS23_cortical_spread_off_strata.py  # S23 — cortical spread by OFF stratum
python code/figures/figS24_cortex_arousal.py           # S24  — A cortical PSTHs by trial outcome + B-E arousal predictors (joined)
python code/figures/figS25_rem_headroom.py             # S25  — REM firing-rate headroom and discriminability (A-E)
python code/figures/figS26_brainstem_ei_states.py      # S26  — CCG-typed brainstem neurons across states
python code/figures/figS27_phasic_tonic.py             # S27  — tonic vs phasic REM
python code/figures/figS28_prestim_arousal_rem.py      # S28  — pre-stimulus firing on REM arousal trials
python code/figures/figS29_snr_rem_direction.py        # S29  — SNr units by REM rate direction (DISCO_COHORT=published)
```

Two scripts in `code/figures/` are **not** in the list above and do not ship a figure:
`figS20b_cos_by_OFF_onset.py` and `figS21_v2_OFFstratum_popclass.py` are superseded
variants, kept because they are the producers of intermediates the shipping versions
read. A third, `figS23_modality_mechanism.py`, draws the same mechanism evidence for
flash and click. Resolved 2026-11-22: it is the producer of the published S23 and
holds the `S23` row in `figure_map.csv`; `figS23_cortical_spread_off_strata.py` is
its predecessor and holds an `S23-prev` row at confidence `superseded`. The two are
not interchangeable — only the predecessor carries the `DISCO_S22_TC` switch. Figure 5
has the same pair: `fig5_mechanism.py` (row `5`) and `fig5_summary.py` (row `5-prev`).

**NOTE — cohort.** `figS29` requires `DISCO_COHORT=published` (24 animals); `standard`
gives 130/139 instead of the published 122/105, and `FIG_DIR` does not fork on cohort,
so a blanket re-render under `standard` overwrites it with no error. `figS3` is the
mirror case and needs `DISCO_COHORT=extended` (31 animals).

**NOTE — fig 5.** `fig5_mechanism.py` runs under `DISCO_ARTIFACT=masked`. Its loaders and
panel renderers were vendored into `code/figures/_fig5/` on 2026-11-03, so the script is
self-contained with respect to the notebooks; the three `allen_brain_percolation.ipynb`
reads that remain in it are cold-kernel fallbacks, guarded on names the script itself
defines earlier, and do not execute when it is run as a script.

**NOTE — staged intermediates.** Fourteen scripts (`fig5_mechanism.py` and the `figS1`,
`figS2`, `figS3`, `figS23`, `figS24`–`figS28` producers) read staged intermediates from
`manuscript/revision/outputs/`, a working tree outside this repository. Moving those
products under `data/` and resolving them through `code/config.py` — so the whole figure
layer reads one documented root — is the remaining step before a fresh clone reproduces
every panel. `code/qc/audit_data_provenance.py` reports the current state per product.

### 4. Supplementary tables (`code/tables/`)

DOCX + CSV renderers; each reads its `r_stats` CSV and writes to `tables/`.

```bash
python code/tables/s1_table_adaptation.py        # S1  — adaptation of the evoked response across a session
python code/tables/s2_table_glmm_arousal.py      # S2  — stimulus-evoked arousal (binomial GLMM)
python code/tables/s3_table_glmm_responders.py   # S3  — region-level responder GLMM
python code/tables/s4_table_trialcount.py        # S4  — trial-count controls
python code/tables/s5_table_spont_fr.py          # S5  — region-level baseline firing rate
python code/tables/s6_table_baselineslog.py      # S6  — responder vs non-responder baseline FR
python code/tables/s7_table_latency_medians.py   # S7  — response latencies
python code/tables/s8_table_unit_classes.py      # S8  — population-class GLMM
python code/tables/s9_table_cosine_fdr.py        # S9  — cosine similarity (BH-FDR)
python code/tables/s10_table_OFF_slope.py        # S10 — OFF-period effects in NREM cortex
python code/tables/s11_table_fig5_mechanism.py   # S11 — the fig 5 mechanism models
python code/tables/s12_table_brainstem_ei.py     # S12 — brainstem E/I firing by state
python code/tables/s13_table_crowding.py         # S13 — REM crowding and discriminability
python code/tables/s14_table_phasic_tonic.py     # S14 — phasic vs tonic REM
python code/tables/s15_table_arousal_prestim.py  # S15 — pre-stimulus firing on REM arousal trials
```

The supplementary **tables** are numbered as their own series and do not share numbers
with the figures: table S11 backs fig 5, table S12 backs fig S26, table S13 backs
fig S25, table S14 backs fig S27 and table S15 backs fig S28.

## Software requirements

Tested with Python 3.11.14 and R 4.3.3 on Ubuntu 24.04. Both dependency sets are pinned
to the versions the submitted figures, tables and model fits were produced with:

```bash
python -m pip install -r requirements.txt   # numpy, pandas, scipy, matplotlib,
                                            # pyarrow, statsmodels, python-docx
Rscript r-requirements.R                    # lme4, lmerTest, emmeans, dplyr, tidyr,
                                            # here, arrow, car, blme, performance
```

The pins matter most on the R side: `lme4` and `emmeans` are version-sensitive, and a
different optimiser default or degrees-of-freedom method can move the reported contrasts.

`cmcrameri` is optional — `figS17b_latencytables.py` uses its `lipari` colormap when
present and falls back to a built-in map when not, so the figure renders either way with
a different palette.

These are sufficient to regenerate every figure and table from the staged data in
`data/`. Nothing under `code/figures/`, `code/tables/` or `code/analysis/` requires
anything below.

**Additional, for `code/preprocessing/` only** (rebuilding the caches from raw
recordings, which also requires lab data access):

| package | needed by | source |
|---|---|---|
| `xarray`, `brainbox` | `prep_PSTHs.py` | PyPI / [IBL](https://github.com/int-brain-lab/ibllib) |
| `on_off_detection` | `build_off_strata.py`, only for `DISCO_OFF_DETECTOR=oo_threshold` | [CSC-UW/on_off_detection](https://github.com/CSC-UW/on_off_detection) (MIT) |
| `ecephys`, `wisc_ecephys_tools` | `prep_PSTHs.py`, `build_ei_labels_ccg.py`, `extract_evoked_lfps.py` | lab-internal; not publicly installable |

`on_off_detection` is used read-only and is required only for the `oo_threshold` OFF
detector; the two quantile detectors have no such dependency. The version used here is
an unversioned development install (`0.1.dev0`, no `__version__`), so that arm cannot be
pinned exactly -- a limitation of that package, noted for transparency.

## License

Code in this repository is released under the MIT License — see [LICENSE](LICENSE). Data
hosted on GIN carries its own terms, stated in that repository.

## Citation

Machine-readable metadata is in [CITATION.cff](CITATION.cff). Please cite both the
software and the paper; the article reference will be completed on publication.

## Contact

Joanna Szczotka — szczotka@wisc.edu
Center for Sleep and Consciousness, University of Wisconsin–Madison
</content>
