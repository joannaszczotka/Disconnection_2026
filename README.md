# Sensory disconnection in sleep — code & figures

Analysis code, figures and tables for:

> **Neuronal mechanisms of sensory disconnection in sleep**
> Joanna Szczotka, Graham Findlay, Tess Durham, William Marshall, Kort Driessen, Chiara Cirelli, Giulio Tononi
> *(under review)*

High-density Neuropixels recordings of >35,000 neurons across >70 brain regions and 218
probe insertions in mice, with flash, click and air-puff stimuli delivered through natural
sleep–wake cycles.

## Quickstart

```bash
git clone https://github.com/joannaszczotka/Disconnection_2026.git
cd Disconnection_2026
# unpack the GIN data (see Data) so data/processed/ and data/r_stats/ sit beside code/

export DISCO_ARTIFACT=masked     # the published build
export DISCO_COHORT=standard     # 28 animals

./code/reproduce.sh                        # every figure and table; --list to preview
python code/figures/fig3_main_regions.py   # or any producer on its own
```

Paths resolve from the repository root, so the checkout can be called anything and nothing
needs editing. `python code/qc/check_portability.py` enforces that.

## Repository layout

```
├── code/
│   ├── preprocessing/   parquet caches + R-ready CSVs (needs raw data)
│   ├── analysis/        20 R scripts: mixed models → contrast / emmeans CSVs
│   ├── figures/         one script per main and supplementary figure
│   ├── tables/          DOCX renderers for the supplementary tables
│   ├── controls/        reviewer-response controls
│   └── qc/              check_portability.py
├── data/                from GIN, not in this repo — processed/ and r_stats/
└── figures/, tables/    rendered outputs, regenerated locally, not in this repo
```

## Data

Hosted on G-Node Infrastructure: **https://gin.g-node.org/joannaszczotka/disconnection-data**

Unpack into `data/`. That is everything the figure, table and model layers read. Rebuilding
the caches from raw recordings also needs lab data access and
`export DISCOFLOW_DATA_ROOT=/path/to/raw`.

## Settings

Two environment variables select the build; the R scripts read them too, so set them once
per shell.

| variable | published value | notes |
|---|---|---|
| `DISCO_ARTIFACT` | `masked` | excludes the actuator turn-off transient (~200 ms) from click, puff and fast-ISI click. Flash is LED-driven and unaffected. `raw` is the unmasked build. |
| `DISCO_COHORT` | `standard` | the 28 animals on the standard stimulus design. |

`masked` reads `data/r_stats/artifact_masked/` and writes `figures/artifact_masked/` and
`tables/artifact_masked/`; `raw` uses the top-level directories. The same filename exists in
both, so check which you are reading.

## Pipeline

**preprocessing → analysis → figures/tables.** Preprocessing turns raw recordings into the
caches under `data/`; the R scripts in `code/analysis/` fit the mixed models and write
contrast/emmeans CSVs to `data/r_stats/`; the figure and table scripts read those. With the
GIN data in place the first stage is done — start at `code/analysis/` to refit, or go
straight to `code/figures/` and `code/tables/`.

`./code/reproduce.sh` renders everything; `--list` previews, `--with-r` refits the models
first. Each producer also runs standalone, and table renderers are named for their table:

```bash
Rscript code/analysis/12_fig5_mechanism_lmm.R    # fig 5 / table S11 — the mechanism models
python  code/figures/fig5_mechanism.py           # fig 5
python  code/tables/s11_table_fig5_mechanism.py  # table S11
```

Supplementary tables are their own series and do not share numbers with the figures:
table S11 backs fig. 5, S12 backs fig. S26, S13 backs fig. S25, S14 backs fig. S27 and
S15 backs fig. S28.

## Software

Tested on Python 3.11.14 and R 4.3.3 (Ubuntu 24.04), pinned to the versions that produced
the submitted figures and fits:

```bash
python -m pip install -r requirements.txt   # numpy, pandas, scipy, matplotlib,
                                            # pyarrow, statsmodels, python-docx
Rscript r-requirements.R                    # lme4, lmerTest, emmeans, dplyr, tidyr,
                                            # here, arrow, car, blme, performance
```

The R pins matter most: `lme4` and `emmeans` are version-sensitive, and a different
optimiser default or degrees-of-freedom method can move the reported contrasts.

Leave `cmcrameri` uninstalled — it is a commented-out pin in `requirements.txt`.
`figS17b_latencytables.py` uses its `lipari` colormap when importable and otherwise builds
its own `sunset` map; the submitted figure is the `sunset` version.

That regenerates every figure and table from `data/`. Rebuilding the caches from raw
recordings additionally needs:

| package | needed by | source |
|---|---|---|
| `xarray`, `brainbox` | `prep_PSTHs.py` | PyPI / [IBL](https://github.com/int-brain-lab/ibllib) |
| `on_off_detection` | `build_off_strata.py`, for `DISCO_OFF_DETECTOR=oo_threshold` | [CSC-UW/on_off_detection](https://github.com/CSC-UW/on_off_detection) (MIT) |
| `ecephys`, `wisc_ecephys_tools` | `prep_PSTHs.py`, `build_ei_labels_ccg.py`, `extract_evoked_lfps.py` | lab-internal, not publicly installable |

## License · Citation · Contact

MIT — see [LICENSE](LICENSE). Data on GIN carries its own terms, stated there.
Machine-readable metadata in [CITATION.cff](CITATION.cff); please cite both the software and
the paper.

Joanna Szczotka — szczotka@wisc.edu
Center for Sleep and Consciousness, University of Wisconsin–Madison
