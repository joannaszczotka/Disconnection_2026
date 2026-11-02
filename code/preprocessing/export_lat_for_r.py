"""export_for_r.py — per-cell median latencies for the Table S6 R fit."""
from pathlib import Path
import pandas as pd

import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # put code/ on path
from config import R_STATS, PROCESSED         # DISCO_ARTIFACT switches these

REPO_ROOT = Path(__file__).resolve().parents[2]
# df_responders is ARTIFACT-AWARE: build_responder_dataframe.py writes it to
# config.PROCESSED, which is data/processed under DISCO_ARTIFACT=raw (identical to the
# old hardcoded path, so published output is unchanged) and .../artifact_masked under
# masked. This read the raw file unconditionally while writing into r_stats/
# artifact_masked/ -- correctly-named outputs with raw content, which nothing
# downstream can detect.
RESP_PATH = PROCESSED / "df_responders.parquet"
OUT_CSV   = R_STATS / "latency_cortex" / "cells_latency.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

CORTEX = ["VISp","VISpm","VISa","VISam","RSP","SSp","MOp","MOs","ACA"]
STATES, STIMS = ["W","N","R"], ["flash","click","puff"]
MIN_N = 5   # neurons per cell; lower to 3 if REM cells get too sparse

df = pd.read_parquet(RESP_PATH)
df = df[df["is_excitatory"].astype(bool)]
df = df[df["region_group"].isin(CORTEX) & df["state"].isin(STATES) & df["stimulus"].isin(STIMS)].copy()
df["sep"]      = df["subject_expt_probe"]        # globally-unique probe-session
df["onset_ms"] = df["exc_onset_s"] * 1000.0
df["peak_ms"]  = df["exc_peak_s"]  * 1000.0

out = []
for measure in ["onset_ms", "peak_ms"]:
    d = df.dropna(subset=[measure])
    pooled = (d.groupby(["stimulus","state"])[measure].median()
                .rename("pooled_med").reset_index())
    cell = (d.groupby(["stimulus","region_group","subject","sep","state"])
              .agg(cell_med=(measure,"median"), n=(measure,"size")).reset_index())
    cell = cell[cell["n"] >= MIN_N]
    cell["measure"] = "Onset" if measure == "onset_ms" else "Peak"
    cell = cell.merge(pooled, on=["stimulus","state"], how="left")
    out.append(cell)

cells = pd.concat(out, ignore_index=True)
cells = cells[["measure","stimulus","region_group","subject","sep","state","cell_med","n","pooled_med"]]
cells.to_csv(OUT_CSV, index=False)
print(f"wrote {OUT_CSV}  ({len(cells)} cells)")