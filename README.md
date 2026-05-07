# Sensory disconnection in sleep — code & figures

This repository contains the analysis code, figures, and tables accompanying:

> **Neuronal mechanisms of sensory disconnection in sleep**
> Joanna Szczotka, Graham Findlay, Tess Durham, Chiara Cirelli, Giulio Tononi
> *(in preparation / under review)*

The study characterizes how sensory responsiveness changes across NREM and REM sleep using high-density Neuropixels recordings from > 31,000 neurons across > 50 brain regions in mice, exposed to flash, click, and air-puff stimuli during natural sleep–wake cycles.

## Repository layout

```
Disconnection/
├── code/
│   ├── preprocessing/   Build scripts (PSTH cache, evoked LFPs, responder lookup, ...)
│   ├── analysis/        R/Python LMM/GLMM scripts producing the stats tables
│   ├── figures/         Scripts that render each main and supplementary figure
│   └── tables/          DOCX renderers for supplementary tables
├── data/                Local-only — see "Data" below. NOT in the GitHub repo.
│   ├── processed/       Parquet caches (PSTHs, responders, baselines, ...)
│   └── r_stats/         CSVs of LMM/GLMM contrasts and emmeans
├── figures/             Rendered PNG + PDF outputs from `code/figures/`
└── tables/              Rendered CSV + DOCX outputs from `code/tables/`
```

## Data

Raw and processed data are hosted on **G-Node Infrastructure (GIN)**:

- *(GIN repository link to be added before submission)*

Once cloned, place the contents of the `data/` archive into `Disconnection/data/` so that `data/processed/` and `data/r_stats/` sit alongside `code/` and `figures/`. Scripts find data files relative to the repo root.

You can also override the raw-data root with the environment variable:

```bash
export DISCOFLOW_DATA_ROOT=/path/to/raw/data
```

## Reproducing the figures

The pipeline is roughly **preprocessing → analysis → figures/tables**, where most figure scripts read pre-computed parquets in `data/processed/` and most table scripts read CSVs in `data/r_stats/`. Once the processed data are in place:

```bash
# Main figures
python code/figures/fig1_arousal_rates.py
python code/figures/fig2_responders.py
python code/figures/fig3_psth_lfp.py
python code/figures/fig4_popclass.py
python code/figures/fig4_cosine.py
python code/figures/fig5_summary.py

# Supplementary figures (selected)
python code/figures/figS2_exc_inh_responders.py
python code/figures/figS6_trial_count.py
python code/figures/figS8_baseline_fr.py
python code/figures/figS15_latency.py
python code/figures/figS15_crossmodal.py

# Stats tables (require R: lme4, lmerTest, emmeans, dplyr, readr)
Rscript code/analysis/glmm_responders.R
Rscript code/analysis/run_popclass_lmm.R
Rscript code/analysis/run_cosine_lmm.R
Rscript code/analysis/run_baseline_lmm.R

# DOCX-formatted supplementary tables
python code/tables/table_s2_glmm_responders.py
python code/tables/table_s4_cortex_latency.py
python code/tables/table_s5_popclass.py
python code/tables/table_s6_cosine.py
```

To rebuild processed data from raw recordings (slow, requires lab data access):

```bash
python code/preprocessing/build_trial_dataframe.py
python code/preprocessing/build_responder_dataframe.py
python code/preprocessing/build_psth_cache.py
python code/preprocessing/extract_evoked_lfps.py
python code/preprocessing/build_evoked_lfp.py
# ... etc.
```

## Software requirements

Tested with Python 3.11 and R 4.3 on Ubuntu 24.04.

**Python:** `numpy`, `pandas`, `scipy`, `matplotlib`, `pyarrow`, `statsmodels`, `python-docx`, `cmcrameri`

**R:** `lme4`, `lmerTest`, `emmeans`, `dplyr`, `readr`

## Citation

Citation information will be added when the paper is published.

## Contact

Joanna Szczotka — *(email to be added)*
Center for Sleep and Consciousness, University of Wisconsin–Madison

## License

Code is released under the MIT License (see `LICENSE`).