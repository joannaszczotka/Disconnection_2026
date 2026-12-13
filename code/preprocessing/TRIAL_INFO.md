# `trial_info.csv` — how the per-trial tables were built (2026-09)

One file per session at `$DISCOFLOW_DATA_ROOT/<experiment>/<subject>/trial_info.csv`.
41 sessions, 24 animals, 32,871 trials. **Generated — never hand-edit.**

```
trial_idx,stimulus,state,arousal,ephys_time
0,flash,W,0,1496.583059
```

| column | source |
|---|---|
| `trial_idx` | 0..n-1, chronological. Stable join key — `ephys_time` shifts between runs, this does not. |
| `stimulus` | the corrected export's own label, canonicalised (see below) |
| `state` | `sscoring.csv`, with arousal trials relabelled `Arousal from N` / `Arousal from R` |
| `arousal` | 1 if the scoring marked the trial as an arousal, else 0 |
| `ephys_time` | **the corrected export** (`$DISCOFLOW_STIM_ROOT/<exp>/<subj>/stimulus_times.parquet`) |

Only trials that were actually scored are included. Unscored trials stay available in the
export if they are ever wanted.

## Why this file exists

`prep_PSTHs.py`, `build_trial_dataframe.py` and `extract_evoked_lfps.py` each used to merge
scoring with stimulus times themselves, by row position, with three different truncation
rules. That merge is subtle, and auditing it against the 2026-09 corrected export showed it
had silently gone wrong in several sessions. It now happens in exactly one place —
`build_trial_table.py` — and everything downstream reads the result.

## Generating

```bash
python code/preprocessing/build_trial_table.py            # repo-side table only
python code/preprocessing/build_trial_table.py --write-session-files   # + the shared CSVs
```

Useful flags: `--dry-run` (list what would be written), `--only EXPERIMENT/SUBJECT`
(repeatable), `--overwrite` (required to replace an existing file — refused by default),
`--allow-incomplete` (write even if some session is unresolved).

Also writes `data/processed/trial_table.parquet`: all sessions in one frame, plus the
alignment bookkeeping that is deliberately kept out of the shared CSVs —
`stim_time_source`, `anchor_mode`, `anchor_offset`, `shift_ms`, `shift_sd_ms`.

## The alignment problem

`sscoring.csv` has no timestamps. It is positional against the stimulus list it was scored
from, which is `stimulus_times.htsv`. So before a corrected onset can be attached to a
scored trial, we must know *which* export trial that scoring row describes. Per-session
decisions live in **`code/session_stim_policy.csv`** (one row per session, with the
evidence and the date in a `reason` column). The builder refuses to run on `undecided`.

| policy | n | what it does |
|---|---|---|
| `anchor_to_old` | 33 | locate the old CSV's label sequence inside the export (matching inter-trial intervals), take corrected onsets from there. Offset is 0 everywhere except Wilson d2 (276). |
| `htsv_anchor` | 5 | same, but fingerprint against the htsv — used where the old CSV cannot be trusted as a reference |
| `htsv_drop_spurious` | 2 | as above, plus drop htsv onsets that match no real trial **together with their scoring rows** |
| `legacy_csv` | 1 | no corrected export exists (Bert d2) — keep the old onsets, tagged `stim_time_source=legacy_csv` |

In every case except `legacy_csv` the onsets come from the corrected export. The old CSV and
the htsv are used only to identify *which rows*.

## What the audit found

Corrections are per-session constants spanning **-10.000 ms to +37.133 ms**, sd 0.0000 —
except Julius d1 and Ultimo d2, which have a small linear clock *slope* (~0.3 and ~0.1 ppm,
under 2 ms across a session). Arvid d1, Marcus d1 and Goudacris d1 needed no correction.

Six sessions had real defects:

- **Pipsqueak d1** — 3 spurious htsv onsets (0.206 s after a real stimulus, median gap
  15.15 s). Each had a scoring row, so scoring had 709 rows for 706 real trials. Dropped
  both. Also the only session whose export is validated `lines` rather than `psychopy`.
- **Theo d1** — 1 spurious htsv onset (8880.523 s, 0.208 s after a real click). Its htsv
  also lists clicks in a different ORDER than the export (89 apparent backwards steps), but
  876 of 877 onsets are real, so nothing was mis-scored. 876 trials kept.
- **Francis d1** — the old CSV paired visual-only htsv onsets with a label list from the
  full protocol: 226 of 293 labels were wrong. Repaired from the export. The 295 interleaved
  auditory trials were never scored (the htsv is visual-only, probably photodiode-derived).
- **Madoc d2** — the old CSV is **+23.79 min** wrong (sd 0). The htsv and the export agree to 4 ms.
- **Russell d2** — the old CSV had 2 spurious clicks and lost 2 real ones, putting 154 of
  159 click rows on the wrong onset (median 62 s early). The htsv is clean, so the scoring
  was unaffected; only the published PSTHs were.
- **Wilson d2** — the export prepends an earlier 276-trial block (81 min, separated by a
  71-min gap) that was never exported or scored. Anchored at offset 276; a naive row-0
  merge would have been wrong on all 608 trials.

Two predictions to check on the rebuilt PSTHs: **Madoc d2** should go from flat to normal,
and **Russell d2's click** responses should improve while flash/puff stay put.



## Verifying

```bash
python code/preprocessing/verify_trial_info.py
```

Re-derives the answers from the raw files without importing the builder, and checks per
session: times are exact export onsets (1:1); labels match the export; **every state is the
one the scorer assigned to that onset** (bridged through the htsv, so an off-by-one would
show); and counts reconcile once spurious detections are accounted for. Last run: 41
sessions, 32,871 states verified, 0 failures.
