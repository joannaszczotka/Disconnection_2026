# Sensory disconnection in sleep — code & figures

Analysis code, figures and tables for:

> **Neuronal mechanisms of sensory disconnection in sleep**
> Joanna Szczotka, Graham Findlay, Tess Durham, William Marshall, Kort Driessen, Chiara Cirelli, Giulio Tononi
> *(in preparation / under review)*

High-density Neuropixels recordings of >35,000 neurons across >70 brain regions and 218
probe insertions in mice, with flash, click and air-puff stimuli delivered through natural
sleep–wake cycles.

## Quickstart

```bash
git clone https://github.com/joannaszczotka/Disconnection_2026.git
cd Disconnection_2026

# data from GIN (see Data below) unpacked so that data/processed/ and data/r_stats/
# sit alongside code/

export DISCO_ARTIFACT=masked     # the published build
export DISCO_COHORT=standard     # 28 animals

python code/figures/fig3_main_regions.py
```

Paths resolve relative to the repository root, so the checkout can be called anything and
no editing is needed. `python code/qc/check_portability.py` enforces that.

## Repository layout

```
├── code/
│   ├── preprocessing/   parquet caches + R-ready CSVs (needs raw data)
│   ├── analysis/        20 R scripts: mixed models → contrast / emmeans CSVs
│   ├── figures/         one script per main and supplementary figure
│   ├── tables/          DOCX renderers for the supplementary tables
│   ├── controls/        reviewer-response controls
│   └── qc/              provenance and output audits; figure_map.csv, release_policy.csv
├── data/                from GIN, not in this repo — processed/ and r_stats/
├── figures/, tables/    rendered outputs, regenerated locally, not in this repo
└── notebooks/           not in this repo, except two helper modules figures import
```

## Data

Hosted on G-Node Infrastructure: **https://gin.g-node.org/joannaszczotka/disconnection-data**

Unpack it into `data/`. That is everything the figure, table and model layers read.

Rebuilding the caches from raw recordings additionally needs lab data access and
`export DISCOFLOW_DATA_ROOT=/path/to/raw`.

## Settings

Two environment variables select the build. Both are read by the R scripts as well, so set
them once per shell.

| variable | published value | notes |
|---|---|---|
| `DISCO_ARTIFACT` | `masked` | removes the solenoid turn-off transient (~200 ms step) from click, puff and fast-ISI click. Flash is LED-driven and unaffected. `raw` is the unmasked build, kept for comparison. |
| `DISCO_COHORT` | `standard` | the 28 animals on the standard stimulus design. |

`masked` writes to `figures/artifact_masked/` and `tables/artifact_masked/` and reads
`data/r_stats/artifact_masked/`; `raw` uses the top-level directories. Both can coexist
under the same filename in different directories, so check which you are reading.

Where a staged product has no masked twin, the loader falls back to the raw file and prints
a `results are MIXED` warning naming the count. That is expected on fig. 5 and several
supplementary figures.

Two figures need a different cohort: **fig. S3** needs `DISCO_COHORT=extended` (31 animals)
and **fig. S29** needs `DISCO_COHORT=published` (24 animals). `FIG_DIR` does not fork on
cohort, so re-rendering either under the wrong one overwrites it silently.

## Pipeline

**preprocessing → analysis → figures/tables.** Preprocessing turns raw recordings into the
caches under `data/`; the R scripts in `code/analysis/` fit the mixed models and write
contrast/emmeans CSVs to `data/r_stats/`; the figure and table scripts read those.

With the GIN data in place the first stage is already done — start at `code/analysis/` to
refit the models, or go straight to `code/figures/` and `code/tables/`.

Every figure maps to its producer in **`code/qc/figure_map.csv`**; the table renderers are
named for their table (`code/tables/s11_table_fig5_mechanism.py` → table S11). Each script
runs standalone:

```bash
Rscript code/analysis/12_fig5_mechanism_lmm.R    # fig 5 / table S11 — the mechanism models
python  code/figures/fig5_mechanism.py           # fig 5
python  code/tables/s11_table_fig5_mechanism.py  # table S11
```

The supplementary tables are their own series and do not share numbers with the figures:
table S11 backs fig. 5, S12 backs fig. S26, S13 backs fig. S25, S14 backs fig. S27 and
S15 backs fig. S28.

## Software requirements

Tested with Python 3.11.14 and R 4.3.3 on Ubuntu 24.04, pinned to the versions the
submitted figures and model fits were produced with:

```bash
python -m pip install -r requirements.txt   # numpy, pandas, scipy, matplotlib, pyarrow,
                                            # statsmodels, python-docx
Rscript r-requirements.R                    # lme4, lmerTest, emmeans, dplyr, tidyr, here,
                                            # arrow, car, blme, performance
```

The pins matter most on the R side: `lme4` and `emmeans` are version-sensitive, and a
different optimiser default or degrees-of-freedom method can move the reported contrasts.

**Leave `cmcrameri` uninstalled.** It is in `requirements.txt` only as a commented-out pin.
`figS17b_latencytables.py` prefers its `lipari` colormap when importable and otherwise builds
its own `sunset` map; the submitted figure is the `sunset` version.

That is enough to regenerate every figure and table from the data in `data/`. Rebuilding the
caches from raw recordings additionally needs:

| package | needed by | source |
|---|---|---|
| `xarray`, `brainbox` | `prep_PSTHs.py` | PyPI / [IBL](https://github.com/int-brain-lab/ibllib) |
| `on_off_detection` | `build_off_strata.py`, only for `DISCO_OFF_DETECTOR=oo_threshold` | [CSC-UW/on_off_detection](https://github.com/CSC-UW/on_off_detection) (MIT) |
| `ecephys`, `wisc_ecephys_tools` | `prep_PSTHs.py`, `build_ei_labels_ccg.py`, `extract_evoked_lfps.py` | lab-internal, not publicly installable |

## License

MIT — see [LICENSE](LICENSE). Data on GIN carries its own terms, stated there.

## Citation

Machine-readable metadata in [CITATION.cff](CITATION.cff). Please cite both the software and
the paper; the article reference will be completed on publication.

## Contact

Joanna Szczotka — szczotka@wisc.edu
Center for Sleep and Consciousness, University of Wisconsin–Madison
