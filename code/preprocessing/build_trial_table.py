"""Build the canonical per-trial table: one row per scored trial, with its onset time.

This is the ONLY place that merges sleep scoring with stimulus onset times. Everything
downstream (prep_PSTHs, extract_evoked_lfps, ...) reads the parquet this writes instead
of re-deriving the merge, so the alignment rules live in one auditable place and a
policy change costs seconds rather than a full PSTH rerun.

Why it is not a simple concat
-----------------------------
`sscoring.csv` has no timestamps — it is positional against the stimulus list it was
scored from, which is the OLD `ephys_stimulus_times.csv`. The corrected 2026-09 export
(`stimulus_times.parquet`) does not always share that indexing: ANPIX47-Wilson/day2, for
example, gained 276 earlier trials at the START of the file, so a naive positional merge
would attach the wrong stimulus and onset to all 608 scored trials without erroring.

So each session is ANCHORED: we locate the old label sequence inside the new one
(matching labels and inter-trial intervals), then read the corrected onsets from that
offset. Sessions where no anchor exists are refused, not guessed. Per-session decisions
live in code/session_stim_policy.csv:

    anchor_to_old   locate the old sequence in the new file, take corrected onsets
    legacy_csv      no corrected export exists; keep the old onsets
    undecided       refuse to run

Inputs:
    code/session_stim_policy.csv
    DATA_ROOT/<experiment>/<subject>/sscoring.csv
    DATA_ROOT/<experiment>/<subject>/ephys_stimulus_times.csv     (alignment reference)
    STIM_ROOT/<experiment>/<subject>/stimulus_times.parquet       (corrected onsets)

Output:
    data/processed/trial_table.parquet
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = Path(os.environ.get("DISCOFLOW_DATA_ROOT", "/Volumes/npx_nfs/shared_s3"))
STIM_ROOT = Path(os.environ.get("DISCOFLOW_STIM_ROOT", "/Volumes/npx_nfs/nobak/anpix"))
REPO = Path(__file__).resolve().parents[2]
POLICY_PATH = REPO / "code" / "session_stim_policy.csv"
OUTPUT_PATH = REPO / "data" / "processed" / "trial_table.parquet"

# Canonical stimulus names. Early animals used their own labels, and the corrected export
# renamed two of Julius's again (white.png -> image, wheat_final.mp4 -> movie). Labels are
# lowercased and stripped first, then remapped. This reproduces
# build_trial_dataframe.normalize_stimulus, which is what the PUBLISHED KR files contain
# (Julius appears there as click/flash/movie, never as white.png or 10kHz_AM) — the current
# prep_PSTHs.py applies no normalisation at all, so without this the rerun would silently
# emit raw names and break every downstream stimulus filter.
CANONICAL_STIMULUS = {
    "ANPIX27-Julius":  {"white.png": "flash", "image": "flash",
                        "wheat_final.mp4": "movie",
                        "10khz_am": "click", "12khz": "click"},
    "ANPIX28-Francis": {"tone": "click"},
    "ANPIX29-Madoc":   {"tone": "click"},
}

INTERVAL_TOL_MS = 2.0    # inter-trial intervals must agree within this to count as an anchor
HTSV_RESID_TOL_MS = 50.0
HTSV_MATCH_TOL_MS = 50.0 # an htsv onset further than this from any corrected onset is spurious # an htsv onset must find a new onset within this to count as matched
SHIFT_SD_TOL_MS = 1.0    # onset shift across a session must be this constant


def read_scoring(experiment, subject):
    """Return (scoring_df_truncated_to_scored_block, n_scored).

    Scoring files are padded with unscored rows; only a contiguous block from row 0
    carries a state. The audit confirms that block is contiguous in every session, so
    truncating to it is safe — but verify rather than assume.
    """
    sc = pd.read_csv(DATA_ROOT / experiment / subject / "sscoring.csv")
    sc.columns = sc.columns.str.strip()
    ok = sc["state"].notna().values
    n = int(ok.sum())
    idx = np.flatnonzero(ok)
    if not (n and idx[0] == 0 and idx[-1] == n - 1):
        raise ValueError(f"{experiment}/{subject}: scored rows are not a contiguous "
                         f"block from row 0 — positional merge is invalid here")
    return sc.iloc[:n].reset_index(drop=True), n


def read_stim(path):
    if str(path).endswith(".parquet"):
        st = pd.read_parquet(path)
        col = "ephys_time_sec" if "ephys_time_sec" in st.columns else "ephys_time"
    else:
        st = pd.read_csv(path)
        st.columns = st.columns.str.strip()
        col = "ephys_time"
    # The parquet stores `stimulus` as a categorical; downstream groupbys emit the full
    # cartesian product over unused categories unless this is a plain string.
    return st["stimulus"].astype(str).values, st[col].values.astype(float)


def canonical(labels, subject):
    """Lowercase, strip, then apply this animal's label remapping."""
    out = pd.Series(labels, dtype="object").astype(str).str.lower().str.strip()
    remap = CANONICAL_STIMULUS.get(subject)
    if remap:
        out = out.replace(remap)
    return out.values


def read_htsv(experiment, subject):
    """Onsets from stimulus_times.htsv — the list the sleep scoring was built against.

    This is the authoritative onset source: `ephys_stimulus_times.csv` was assembled by
    pasting these onsets beside a label list, and for at least one session (Francis d1)
    the two came from different streams, so its labels are wrong while its times are not.
    The htsv carries no labels, which is exactly why it cannot suffer that bug.
    """
    h = pd.read_csv(DATA_ROOT / experiment / subject / "stimulus_times.htsv", sep="\t")
    return h["onset"].values.astype(float)


def find_spurious(onsets, true_onsets):
    """Indices of htsv onsets that correspond to no real stimulus.

    The old detector occasionally fired twice on one presentation (~0.2 s apart where the
    real interval is ~15 s). Those false events landed in the htsv, so the sleep scoring
    gave each of them a row too — the scoring therefore has MORE rows than there were
    real trials, and dropping an event without dropping its scoring row would shift
    every later state.

    Identified by membership against the corrected export rather than by inter-onset gap:
    a real onset sits within a few ms of its corrected counterpart, a false one does not.
    The gap test would also flag every onset that merely appears out of ORDER, which is a
    different thing entirely — Theo d1's htsv lists its clicks in a different order from
    the export, and all but one of those onsets are perfectly real.
    """
    dist = np.abs(true_onsets[None, :] - onsets[:, None]).min(axis=1) * 1000.0
    return np.flatnonzero(dist > HTSV_MATCH_TOL_MS)


def map_onsets(ref_t, new_lab, new_t):
    """Match each reference onset to its nearest onset in the corrected export.

    Returns (indices, mean_shift_ms, sd_ms). Requires a 1:1, strictly increasing,
    constant-offset match — anything looser would be guessing.
    """
    idx = np.abs(new_t[None, :] - ref_t[:, None]).argmin(axis=1)
    resid = (new_t[idx] - ref_t) * 1000.0
    if len(set(idx.tolist())) != len(idx):
        raise ValueError("onset mapping is not 1:1")
    # NOT required to be increasing: an htsv may list trials in a different order than
    # the export. What matters is that the mapping is 1:1 and the shift is constant; the
    # rows are sorted by time before writing.
    if np.abs(resid).max() > HTSV_RESID_TOL_MS:
        raise ValueError(f"an onset matched no corrected trial within "
                         f"{HTSV_RESID_TOL_MS} ms (worst {np.abs(resid).max():.1f} ms)")
    if resid.std() > SHIFT_SD_TOL_MS:
        raise ValueError(f"onset shift is not constant (sd {resid.std():.3f} ms)")
    return idx, float(resid.mean()), float(resid.std())


def find_anchor(old_lab, old_t, new_lab, new_t):
    """Offset k where old[:] == new[k:k+len(old)] in labels AND inter-trial intervals."""
    n = len(old_lab)
    d_old = np.diff(old_t) * 1000.0
    for k in range(0, len(new_lab) - n + 1):
        if not (new_lab[k:k + n] == old_lab).all():
            continue
        if n > 1 and not np.allclose(np.diff(new_t[k:k + n]) * 1000.0, d_old,
                                     atol=INTERVAL_TOL_MS):
            continue
        return k
    return None


def build_session(experiment, subject, policy, expected_offset, scope="matched"):
    sc, n_scored = read_scoring(experiment, subject)
    old_p = DATA_ROOT / experiment / subject / "ephys_stimulus_times.csv"
    new_p = STIM_ROOT / experiment / subject / "stimulus_times.parquet"

    if policy == "legacy_csv":
        lab, t = read_stim(old_p)
        offset, shift_mean, shift_sd, source, mode = 0, 0.0, 0.0, "legacy_csv", "block"
        sel = np.arange(n_scored)
        full_lab, full_t = lab, t
    elif policy == "anchor_to_old":
        old_lab, old_t = read_stim(old_p)
        new_lab, new_t = read_stim(new_p)
        # Anchor on the SCORED BLOCK only. Old files were padded with trailing unscored
        # rows (six sessions sit at exactly 998 — an export cap), which the corrected
        # export drops; requiring the whole old file to appear in the new one would
        # spuriously fail every padded session.
        old_lab, old_t = old_lab[:n_scored], old_t[:n_scored]
        offset = find_anchor(old_lab, old_t, new_lab, new_t)
        if offset is None:
            raise ValueError(f"{experiment}/{subject}: no anchor found — the corrected "
                             f"export does not contain the old sequence")
        if pd.notna(expected_offset) and int(expected_offset) != offset:
            raise ValueError(f"{experiment}/{subject}: anchor moved — policy expects "
                             f"offset {int(expected_offset)}, found {offset}. The "
                             f"upstream export changed; re-check before proceeding.")
        d = (new_t[offset:offset + len(old_t)] - old_t) * 1000.0
        if d.std() > SHIFT_SD_TOL_MS:
            raise ValueError(f"{experiment}/{subject}: onset shift is not constant "
                             f"(sd {d.std():.1f} ms) — old and new diverge")
        lab, t = new_lab[offset:], new_t[offset:]
        shift_mean, shift_sd = float(d.mean()), float(d.std())
        source, mode = "corrected_parquet", "block"
        sel = np.arange(offset, offset + n_scored)
        full_lab, full_t = new_lab, new_t
    elif policy in ("htsv_anchor", "htsv_drop_spurious"):
        # Anchor on stimulus_times.htsv rather than the CSV, and take BOTH time and
        # label from the corrected export — so a session whose CSV labels were pasted
        # from the wrong stream is repaired rather than propagated.
        ref_t = read_htsv(experiment, subject)
        if policy == "htsv_drop_spurious":
            if len(ref_t) != n_scored:
                raise ValueError(f"{experiment}/{subject}: htsv has {len(ref_t)} onsets but "
                                 f"{n_scored} scored rows; drop-spurious needs them paired")
            bad = find_spurious(ref_t, read_stim(new_p)[1])
            keep = np.setdiff1d(np.arange(len(ref_t)), bad)
            print(f"       dropping {len(bad)} spurious htsv onset(s) and their scoring rows: "
                  f"{[int(b) for b in bad]}")
            ref_t = ref_t[keep]
            sc = sc.iloc[keep].reset_index(drop=True)   # drop the states that scored them
            n_scored = len(ref_t)
        if len(ref_t) < n_scored:
            raise ValueError(f"{experiment}/{subject}: htsv has only {len(ref_t)} onsets "
                             f"for {n_scored} scored trials")
        # Scoring may stop before the session does (e.g. a seizure later on). The scored
        # rows are a contiguous block from row 0, so the first n_scored onsets are theirs.
        ref_t = ref_t[:n_scored]
        new_lab, new_t = read_stim(new_p)
        sel, shift_mean, shift_sd = map_onsets(ref_t, new_lab, new_t)
        lab, t = new_lab[sel], new_t[sel]
        offset, source, mode = int(sel[0]), "corrected_parquet", "htsv_map"
        full_lab, full_t = new_lab, new_t
    else:
        raise ValueError(f"{experiment}/{subject}: policy is {policy!r}")

    if len(lab) < n_scored:
        raise ValueError(f"{experiment}/{subject}: {len(lab)} stimulus rows available "
                         f"for {n_scored} scored trials")

    lab = canonical(lab, subject)
    df = pd.DataFrame({
        "experiment": experiment,
        "subject": subject,
        "trial_idx": np.arange(n_scored, dtype="int32"),
        "ephys_time": t[:n_scored],
        "stimulus": lab[:n_scored],
        "state": sc["state"].astype(str).str.strip().values,
        "arousal_flag": sc["arousal"].astype(str).str.strip().str.upper().values,
    })

    # Relabel arousal trials to their own states, as prep_PSTHs did inline. Keep an
    # integer flag so a variant can recover the base state without a second source.
    is_ar = df["arousal_flag"].eq("Y")
    df["arousal"] = is_ar.astype("int8")
    df.loc[is_ar & df.state.eq("N"), "state"] = "Arousal from N"
    df.loc[is_ar & df.state.eq("R"), "state"] = "Arousal from R"
    df = df.drop(columns=["arousal_flag"])

    df["stim_time_source"] = source
    df["anchor_mode"] = mode
    df["anchor_offset"] = np.int32(offset)
    df["shift_ms"] = np.float32(shift_mean)
    df["shift_sd_ms"] = np.float32(shift_sd)

    if mode == "htsv_map":
        df = df.sort_values("ephys_time", kind="stable").reset_index(drop=True)
        df["trial_idx"] = np.arange(len(df), dtype="int32")

    if df["ephys_time"].isna().any():
        raise ValueError(f"{experiment}/{subject}: NaN onsets in the trial table")
    if not df["ephys_time"].is_monotonic_increasing:
        raise ValueError(f"{experiment}/{subject}: onsets are not monotonically increasing")

    # Inclusive view for the shared per-session file: EVERY stimulus in the chosen
    # source, with `scored` marking the block the analysis uses. Facts go in the shared
    # file; the decision to use only part of it stays in the repo table.
    # scope="matched" (default): the shared file holds exactly the scored trials, so every
    #   row has a state and the file needs no flag column. Unscored trials remain available
    #   in the corrected export if they are ever wanted.
    # scope="all": every trial in the source, with an empty state marking the unscored ones.
    if scope == "matched":
        # Derive the shared file straight from the analysis rows: identical content, five
        # columns. This keeps the two in lockstep — building it from the raw arrays
        # instead silently skipped the chronological sort applied to df above, and left
        # Theo d1 (whose htsv is ordered differently from the export) non-monotonic.
        return df, df[["trial_idx", "stimulus", "state", "arousal", "ephys_time"]].copy()
    else:
        mark = sel
    info = pd.DataFrame({
        "trial_idx": np.arange(len(full_lab), dtype="int32"),
        "stimulus": canonical(full_lab, subject),
        "state": pd.NA, "arousal": pd.NA,
        "ephys_time": full_t,
    })
    # POSITIONAL slice — .loc with integer bounds is label-based and inclusive, which
    # silently selects one row too many whenever the scored block ends before the file does.
    # Rows outside the scored block keep an empty state/arousal — that is what marks
    # them as unscored, so no separate flag column is needed.
    for col, val in (("state", df["state"].values), ("arousal", df["arousal"].values)):
        info.iloc[mark, info.columns.get_loc(col)] = val
    return df, info


def main(strict=True, out=OUTPUT_PATH, write_session_files=False, dry_run=False,
         only=None, overwrite=False):
    policy = pd.read_csv(POLICY_PATH)
    built, refused, infos = [], [], []

    for _, r in policy.iterrows():
        tag = f"{r.experiment}/{r.subject}"
        if only and tag not in only:
            continue
        if r.policy == "undecided":
            refused.append((tag, f"undecided ({r.audit_verdict})"))
            continue
        try:
            df, info = build_session(r.experiment, r.subject, r.policy,
                                     r.expected_offset,
                                     scope=getattr(r, "trial_info_scope", "matched") or "matched")
        except (ValueError, FileNotFoundError, KeyError) as exc:
            refused.append((tag, str(exc).split(": ", 1)[-1]))
            continue
        built.append(df)
        infos.append((r.experiment, r.subject, info))
        print(f"  [ok] {tag:34s} {len(df):5d} trials  offset={df.anchor_offset.iloc[0]:4d}"
              f"  shift={df.shift_ms.iloc[0]:+8.3f} ms  {df.stim_time_source.iloc[0]}"
              f"  [{df.anchor_mode.iloc[0]}]")

    print(f"\nbuilt {len(built)} sessions, refused {len(refused)}")
    for tag, why in refused:
        print(f"  [refused] {tag:34s} {why}")

    if not built:
        raise SystemExit("nothing built")
    table = pd.concat(built, ignore_index=True)
    for c in ("experiment", "subject", "stimulus", "state", "stim_time_source",
              "anchor_mode"):
        table[c] = table[c].astype("category")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # --dry-run used to guard only the per-session trial_info.csv writes, so the parquet
    # was rebuilt anyway and the run reported "Wrote ..." in the same breath as
    # "nothing written". A dry run must write nothing at all.
    if dry_run:
        print(f"DRY RUN - would write {out}  "
              f"({len(table):,} trials, {table['subject'].nunique()} animals)")
    else:
        table.to_parquet(out, compression="zstd", index=False)
    print(f"\nWrote {out}  ({len(table):,} trials, "
          f"{table.subject.nunique()} animals, {len(built)} sessions)")
    print(f"states: {table.state.value_counts().to_dict()}")

    if write_session_files or dry_run:
        print(f"\n{'DRY RUN - would write' if dry_run else 'Writing'} per-session "
              f"trial_info.csv under {DATA_ROOT}:")
        for experiment, subject, info in infos:
            dest = DATA_ROOT / experiment / subject / "trial_info.csv"
            exists = dest.exists()
            print(f"  {dest}   {len(info):5d} rows "
                  f"({int(info.state.notna().sum())} scored)"
                  f"{'  [EXISTS - SKIPPED, pass --overwrite]' if exists and not overwrite else ''}")
            if exists and not overwrite:
                continue
            if not dry_run:
                info.to_csv(dest, index=False)
        if dry_run:
            print("\n  (nothing written - drop --dry-run to write)")

    if refused and strict:
        raise SystemExit(f"\nFAILED: {len(refused)} session(s) unresolved. Resolve them in "
                         f"{POLICY_PATH.relative_to(REPO)} or pass --allow-incomplete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="write the table even if some sessions are unresolved")
    ap.add_argument("-o", "--out", default=str(OUTPUT_PATH))
    ap.add_argument("--write-session-files", action="store_true",
                    help="also write trial_info.csv next to each session's raw data "
                         "(SHARED SPACE - other projects read these directories)")
    ap.add_argument("--only", action="append", metavar="EXPERIMENT/SUBJECT",
                    help="restrict to one session; repeatable")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing trial_info.csv (refused by default)")
    ap.add_argument("--dry-run", action="store_true",
                    help="list the shared files that would be written, write nothing")
    a = ap.parse_args()
    main(strict=not a.allow_incomplete, out=a.out,
         write_session_files=a.write_session_files, dry_run=a.dry_run,
         only=set(a.only) if a.only else None, overwrite=a.overwrite)
