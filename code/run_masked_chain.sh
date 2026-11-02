#!/usr/bin/env bash
# Rebuild the derived products from psths_post_artifact/ (DISCO_ARTIFACT=masked).
#
#   SMOKE=1 ./run_masked_chain.sh     3-probe rehearsal, ~20 min — RUN THIS FIRST
#          ./run_masked_chain.sh      the real thing
#
# Waits for mask_offset_artifact.py to finish, then runs in dependency phases.
# Everything lands under artifact_masked/ — the raw tree is never written to.
# Resumable: a step whose .done marker exists is skipped. Delete a marker to redo it.
set -u -o pipefail

CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/Users/szczotka@ad.wisc.edu/miniconda3/envs/ece2/bin/python
MASKED=/Volumes/npx_nfs/shared_s3/disco-per-cl/psths_post_artifact
# Date-stamped by default, but OVERRIDABLE -- a chain that spans midnight otherwise gets a
# fresh empty log dir on the second day, finds no .done markers, and re-runs every completed
# step from scratch. Pass DISCO_CHAIN_LOGS=<existing dir> to resume a run started yesterday.
LOGS="${DISCO_CHAIN_LOGS:-$CODE/../logs/masked_$(date +%Y%m%d)}"
mkdir -p "$LOGS"
export DISCO_ARTIFACT=masked
# detect_responders prefers DISCOFLOW_PSTH_OUT over config.PSTH_DIR, so an inherited value
# would silently point it at the wrong tree. Same for the per-script output overrides.
unset DISCOFLOW_PSTH_OUT DISCO_PERC_OUT DISCO_OFF_OUT DISCO_CPT_OUT OUT_DIR
SMOKE="${SMOKE:-0}"

if [ "$SMOKE" = "1" ]; then
  export MAX_PROBES=3 SESSION_LIMIT=2 PROBE_LIMIT=3
  LOGS="$LOGS/smoke"; mkdir -p "$LOGS"
  echo "### SMOKE MODE — 3 probes per script"
fi

say(){ echo "[$(date +%H:%M:%S)] $*"; }

# Only one chain at a time. detect_responders and build_psth_cache ignore MAX_PROBES, so
# a SMOKE run and a real run would both write PSTH_DIR/unified_responder_lookup.parquet.
CHAIN_LOCK=/tmp/disco_masked_chain.lock
if [ -e "$CHAIN_LOCK" ] && kill -0 "$(cat "$CHAIN_LOCK" 2>/dev/null)" 2>/dev/null; then
  say "another chain is running (pid $(cat "$CHAIN_LOCK")) — waiting for it to finish"
  while [ -e "$CHAIN_LOCK" ] && kill -0 "$(cat "$CHAIN_LOCK" 2>/dev/null)" 2>/dev/null; do sleep 60; done
  say "previous chain finished, continuing"
fi
echo $$ > "$CHAIN_LOCK"
trap 'rm -f "$CHAIN_LOCK"' EXIT

# ── wait for the mask build ────────────────────────────────────────────────
# SMOKE only needs a handful of probes, so it runs against the partial tree.
NEED=218; [ "$SMOKE" = "1" ] && NEED=3
say "waiting for $NEED masked probes..."
while :; do
  n=$(ls "$MASKED"/*_perCL_trials.parquet 2>/dev/null | wc -l)
  running=$(ps -eo args | grep -c '[m]ask_offset_artifact\.py.*python -u')
  [ "$n" -ge "$NEED" ] && break
  [ "$running" -eq 0 ] && { say "FATAL: builder not running and only $n/$NEED probes — aborting"; exit 1; }
  sleep 120
done
say "have $n masked probes (needed $NEED)"

run(){  # run <name> <script...>
  local name="$1"; shift
  local marker="$LOGS/$name.done" log="$LOGS/$name.log"
  if [ -f "$marker" ]; then say "SKIP  $name (done)"; return 0; fi
  say "START $name"
  local t0=$SECONDS
  if "$PY" "$CODE/$@" > "$log" 2>&1; then
    touch "$marker"; say "OK    $name  ($(( (SECONDS-t0)/60 )) min)"
  else
    say "FAIL  $name  ($(( (SECONDS-t0)/60 )) min) — see $log"; echo "$name" >> "$LOGS/FAILED"
  fi
}

run_r(){  # run_r <name> <script.R> -- same contract as run(), but Rscript
  local name="$1"; shift
  local marker="$LOGS/$name.done" log="$LOGS/$name.log"
  if [ -f "$marker" ]; then say "SKIP  $name (done)"; return 0; fi
  say "START $name"
  local t0=$SECONDS
  if Rscript "$CODE/$@" > "$log" 2>&1; then
    touch "$marker"; say "OK    $name  ($(( (SECONDS-t0)/60 )) min)"
  else
    say "FAIL  $name  ($(( (SECONDS-t0)/60 )) min) -- see $log"; echo "$name" >> "$LOGS/FAILED"
  fi
}

phase(){ say "================ $* ================"; }

# ── A: per-probe producers. All independent -- they only read the masked tree.
# Run them through a slot pool rather than fixed pairs: pairing forced ten jobs through
# five gates, so every pair waited for its slower half and the two long poles could not
# overlap. SLOTS is deliberately modest -- these are NFS-bound, and several now spawn
# their own worker pools on top (detect_responders 24, build_psth_cache_flat 16).
# A0 is a GATE, not a peer. build_psth_cache writes
# data/processed/<artifact>/psth_cache/{cortex,subcort}; the three cosine scripts read
# cortex/ as their template source (CORTEX_CACHE) and export_spont_fr reads it in phase C.
# It used to sit in the same slot pool as its own consumers, so on 2026-09-25 the two
# cosine jobs started three hours before the masked cache existed and silently built
# templates from the RAW cache, while build_cosine_wake_template found nothing at all and
# wrote 0 curves while exiting 0. Nothing downstream can detect either failure, so the
# ordering has to be structural.
phase "A0 cortex cache (GATE)"
run build_psth_cache preprocessing/build_psth_cache.py
if [ ! -f "$LOGS/build_psth_cache.done" ]; then
  say "FATAL: cortex cache missing -- cosine templates would silently fall back to raw"
  exit 1
fi
CC="$(DISCO_ARTIFACT=$DISCO_ARTIFACT "$PY" -c 'import sys;sys.path.insert(0,"'"$CODE"'");from config import PSTH_CACHE;print(PSTH_CACHE/"cortex")')"
NCC=$(ls "$CC"/group_*.parquet 2>/dev/null | wc -l)
say "cortex cache: $NCC region files in $CC"
[ "$NCC" -ge 5 ] || { say "FATAL: only $NCC region files -- refusing to build templates"; exit 1; }

phase "A  per-probe producers"
SLOTS="${DISCO_CHAIN_SLOTS:-3}"
run_bg(){ while [ "$(jobs -rp | wc -l)" -ge "$SLOTS" ]; do wait -n; done; run "$@" & }

# longest first, so nothing short gates a long one
run_bg build_cosine_per_trial   preprocessing/build_cosine_per_trial.py
run_bg build_cosine             preprocessing/build_cosine.py
run_bg build_psth_cache_flat    preprocessing/build_psth_cache_flat.py
run_bg detect_responders        preprocessing/detect_responders.py
run_bg build_off_strata         preprocessing/build_off_strata.py
run_bg build_population_classes preprocessing/build_population_classes.py
run_bg build_cosine_wake_tpl    preprocessing/build_cosine_wake_template.py
run_bg build_prestim_activity   preprocessing/build_prestim_activity.py
run_bg build_brainstem_baseline preprocessing/build_brainstem_baseline_fr.py
wait

# ── A2: assemble the cosine shards ─────────────────────────────────────────
# Both cosine producers are TWO-PASS by design: the worker pass writes one parquet shard per
# probe, and the canonical CSV that build_cos_for_r hardcodes only appears on a second pass
# gated behind these env flags. The chain set neither, so on 2026-09-25 it finished 218/218
# probes, wrote 146 shards each, and left no CSV -- build_cos_for_r then died on
# FileNotFoundError after six hours of correct compute. Pure concat, seconds to run.
phase "A2 assemble cosine shards"
export DISCO_COS_ASSEMBLE=1
run cos_assemble preprocessing/build_cosine.py
unset DISCO_COS_ASSEMBLE
export DISCO_CPT_ASSEMBLE=1
run cpt_assemble preprocessing/build_cosine_per_trial.py
unset DISCO_CPT_ASSEMBLE

# ── B: needs A ─────────────────────────────────────────────────────────────
phase "B  dataframes"
# Independent of A -- reads the static raw evoked_lfps.parquet. The transient is in the
# bipolar LFP as well as the spike band, so this band needs its own correction.
run mask_lfp_artifact      preprocessing/mask_lfp_artifact.py
run build_responder_dataframe preprocessing/build_responder_dataframe.py
run build_baselines_dataframe preprocessing/build_baselines_dataframe.py
run build_trial_dataframe     preprocessing/build_trial_dataframe.py
run build_percolation_cache   preprocessing/build_percolation_cache.py

# ── C: R-ready exports, need df_responders ─────────────────────────────────
phase "C  exports"
for s in export_lat_for_r export_matched_responders export_responders_trialcount \
         export_session_counts2 export_spont_fr build_cos_for_r build_popclass_for_R; do
  run "$s" "preprocessing/$s.py"
done

# ── C2: stage NFS per-trial products into the repo tree ────────────────────
# Two R scripts read repo-relative dirs that no script populated -- the recipe existed only
# in off_lmm/inputs/README.md as a manual "drop these four files here". Scripted now.
phase "C2 stage R inputs"
run stage_r_inputs preprocessing/stage_r_inputs.py

# ── D: the R stats layer ───────────────────────────────────────────────────
# Serial: these are GLMM/LMM fits, several are multi-core internally.
phase "D  R analysis"
for s in 1_arousal_glmm 2_responders_glmm 3_trialcountA_glmm 3_trialcountB_glmm \
         4_spont_fr_lmm 5_baselineslog_lmm 6_latency_lmm 8_unit_classes_glmm \
         9_cosinesimilarity_lmm 10_subcx_cos_lmm 11_OFF_class_BH_slope_lmm; do
  run_r "$s" "analysis/$s.R"
done

# ── D2: tables ─────────────────────────────────────────────────────────────
# The table scripts sit BETWEEN the R layer and the figures: 1_arousal_glmm.R writes to
# r_stats, s1_table_glmm_arousal.py turns that into tables/<artifact>/table_s1_*.csv, and
# fig1 reads the TABLE, not the r_stats file. Omitting this phase made fig1 fail with
# "table_s1_arousal_glmm.csv not found -- run 1_arousal_glmm.R first", which is misleading:
# the R script had run fine, the converter had not.
phase "D2 tables"
for f in "$CODE"/tables/*.py; do
  run "$(basename "$f" .py)" "tables/$(basename "$f")"
done

# ── E: figures ─────────────────────────────────────────────────────────────
phase "E  figures"
for f in "$CODE"/figures/*.py; do
  run "$(basename "$f" .py)" "figures/$(basename "$f")"
done

phase "DONE"
if [ -f "$LOGS/FAILED" ]; then
  say "FAILURES:"; sed 's/^/    /' "$LOGS/FAILED"
else
  say "all steps OK"
fi
say "logs: $LOGS"
