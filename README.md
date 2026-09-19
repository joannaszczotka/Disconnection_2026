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
python code/preprocessing/extract_evoked_lfps.py        # evoked LFPs from raw recordings
python code/preprocessing/build_lfp_cache.py            # processed evoked-LFP parquet
python code/preprocessing/build_cos_for_r.py            # cosine-similarity CSVs for R
python code/preprocessing/build_popclass_for_R.py       # population-class data for the GLMM
# export_* helpers produce the per-analysis R-ready CSVs (counts, latencies, spont FR, ...)
```

### 2. Analysis — mixed models (`code/analysis/`)

R scripts (one Python) that fit the GLMM/LMM models and write results to
`data/r_stats/`. Numbered by analysis step:

```bash
Rscript code/analysis/1_arousal_glmm.R              # Table S1 — evoked arousal (binomial GLMM)
Rscript code/analysis/2_responders_glmm.R           # Fig 2 / Table S2 — neuron-level responders
Rscript code/analysis/3_trialcountA_glmm.R          # Fig S6A / Table S3 — trial-count control
Rscript code/analysis/3_trialcountB_glmm.R          # Fig S6B / Table S3 — matched-power control
Rscript code/analysis/4_spont_fr_lmm.R              # Fig S8 / Table S4 — baseline firing rate
Rscript code/analysis/5_baselineslog_lmm.R          # Fig S9 / Table S5 — responder vs non-responder FR
Rscript code/analysis/6_latency_lmm.R               # Table S6 — response latencies
Rscript code/analysis/8_unit_classes_glmm.R         # Table S7 — population-class membership
Rscript code/analysis/9_cosinesimilarity_lmm.R      # Fig 4 / Table S8 — cortex cosine retention
Rscript code/analysis/10_subcx_cos_lmm.R            # Fig 4 subcortical inset — subcortical cosine
Rscript code/analysis/11_OFF_class_BH_slope_lmm.R   # Fig S19 / Table S9 — OFF-onset class slope
```

### 3. Figures (`code/figures/`)

Each script reads the processed parquets / `r_stats` CSVs and writes PNG + PDF to
`figures/`.

```bash
# Main figures
python code/figures/fig1_arousalf_glmm.py            # Fig 1 — arousal rates by state × modality
python code/figures/fig2_brainwide_responders_glmm.py# Fig 2 — brain-wide responders
python code/figures/fig3_psth.py                     # Fig 3 — PSTH + evoked LFP per region
python code/figures/fig4_cosine.py                   # Fig 4 — cortex cosine retention
python code/figures/fig4_popclass.py                 # Fig 4 — population-class fractions
python code/figures/fig5_summary.py                  # Fig 5 — summary

# Supplementary figures
python code/figures/figS2_incr_decrFR.py             # Fig S2 — increased/decreased FR responses
python code/figures/figS6_trials.py                  # Fig S6 — trial-count control
python code/figures/figS8_spontaneousFRtables.py     # Fig S8 — baseline firing rates
python code/figures/figs9_baseline_responders_vs_nonresponders.py  # Fig S9
python code/figures/figS15_latencytables.py          # Fig S15 — latency heatmaps
python code/figures/figS16_crossmodal_tuning.py      # Fig S16 — cross-modal overlap
python code/figures/figS18a_cosine_split_by_cortices.py  # Fig S18a — cosine by cortex × stimulus
python code/figures/figS18b_cos_by_OFF_onset.py      # Fig S18b — cosine by OFF onset
python code/figures/figS19_OFFonset_popclass.py      # Fig S19 — OFF-onset class composition
```

### 4. Supplementary tables (`code/tables/`)

DOCX renderers; each reads its `r_stats` CSV and writes to `tables/`.

```bash
python code/tables/s1_table_glmm_arousal.py      # Table S1 — evoked arousal
python code/tables/s2_table_glmm_responders.py   # Table S2 — responder GLMM
python code/tables/s3_table_trialcount.py        # Table S3 — trial-count controls
python code/tables/s4_table_spont_fr.py          # Table S4 — baseline firing rate
python code/tables/s5_table_baselineslog.py      # Table S5 — responder vs non-responder FR
python code/tables/s6_table_latency_medians.py   # Table S6 — response latencies
python code/tables/s7_table_unit_classes.py      # Table S7 — population classes
python code/tables/s8_table_cosine_fdr.py        # Table S8 — cosine similarity
python code/tables/s9_table_OFF_slope.py         # Table S9 — OFF-onset effects
```

## Software requirements

Tested with Python 3.11 and R 4.3 on Ubuntu 24.04.

**Python (figures, tables, controls):** `numpy`, `pandas`, `scipy`, `matplotlib`,
`pyarrow`, `statsmodels`, `python-docx`, `cmcrameri`

**R:** `lme4`, `lmerTest`, `emmeans`, `dplyr`, `readr`, `here`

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

## Citation

Citation information will be added when the paper is published.

## Contact

Joanna Szczotka — szczotka@wisc.edu
Center for Sleep and Consciousness, University of Wisconsin–Madison
</content>
