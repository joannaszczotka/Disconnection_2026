#!/usr/bin/env bash
# Render every figure and table in the paper from the data in data/.
#
#   ./code/reproduce.sh              figures and tables
#   ./code/reproduce.sh --with-r     refit the models first (slow)
#   ./code/reproduce.sh --list       print what would run, and run nothing
#
# Assumes the GIN deposit is unpacked into data/. Each producer is independent:
# one failure is reported and the rest still run, so a missing input shows up as
# a short list at the end rather than stopping the first script.
set -u -o pipefail

CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${DISCO_PYTHON:-python3}"
RSCRIPT="${DISCO_RSCRIPT:-Rscript}"

export DISCO_ARTIFACT="${DISCO_ARTIFACT:-masked}"
export DISCO_COHORT="${DISCO_COHORT:-standard}"

# Two figures are rendered on a different cohort; see the README.
declare -A COHORT=( [figS3_recording_coverage.py]=extended
                    [figS29_snr_rem_direction.py]=published )

LIST=0; WITH_R=0
for a in "$@"; do
  case "$a" in
    --list) LIST=1 ;;
    --with-r) WITH_R=1 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

FAILED=()
run () {                       # run <interpreter> <script> [cohort]
  local what="$2" coh="${3:-$DISCO_COHORT}"
  local name="${what##*/}" label="${what##*/}"
  [ "$coh" != "$DISCO_COHORT" ] && label="$name  (DISCO_COHORT=$coh)"
  if [ "$LIST" = 1 ]; then echo "  $label"; return 0; fi
  printf '  %-58s' "$label"
  if DISCO_COHORT="$coh" "$1" "$what" >/dev/null 2>&1; then echo "ok"
  else echo "FAILED"; FAILED+=("$name"); fi
}

echo "DISCO_ARTIFACT=$DISCO_ARTIFACT  DISCO_COHORT=$DISCO_COHORT"

if [ "$WITH_R" = 1 ]; then
  echo; echo "models (code/analysis/)"
  for f in "$CODE"/analysis/*.R; do run "$RSCRIPT" "$f"; done
fi

echo; echo "figures (code/figures/)"
for f in "$CODE"/figures/fig*.py; do
  run "$PY" "$f" "${COHORT[$(basename "$f")]:-$DISCO_COHORT}"
done

echo; echo "tables (code/tables/)"
for f in "$CODE"/tables/s*.py; do run "$PY" "$f"; done

if [ "$LIST" = 0 ]; then
  echo
  if [ ${#FAILED[@]} -eq 0 ]; then echo "all producers completed"
  else printf '%s did not complete:\n' "${#FAILED[@]}"; printf '  %s\n' "${FAILED[@]}"; fi
fi
