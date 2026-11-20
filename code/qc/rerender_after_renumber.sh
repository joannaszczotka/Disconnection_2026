#!/usr/bin/env bash
# Re-render every scripted figure and table after the 2026-11-11 renumbering.
#
# WHY: figures/ and tables/ are gitignored, so the renumber could not touch them. Every
# rendered file still carries the PRE-shift number in its filename AND printed inside the
# image. Only fig5_mechanism, figS2a/figS2b and table_s1_adaptation were current.
#
# COHORT IS PER SCRIPT, and getting it wrong is silent: FIG_DIR does not fork on cohort,
# so a wrong-cohort render overwrites the right one with no warning. Three exceptions,
# each taken from the script's own docstring:
#     figS29_snr_rem_direction      DISCO_COHORT=published   (standard gives 130/139)
#     figS3_recording_coverage      DISCO_COHORT=extended    (the published figure's set)
#     everything else               DISCO_COHORT=standard
#
# Blender panels (S4a, S10a, S17a) have no producer and are not touched.
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=/Users/szczotka@ad.wisc.edu/miniconda3/envs/ece2/bin/python
STAMP=2026-11-11
ART=figures/artifact_masked/_superseded_prerenumber_${STAMP}
TAB=tables/artifact_masked/_superseded_prerenumber_${STAMP}
mkdir -p "$ART" "$TAB"

# park the stale renders, keeping the three already-current ones in place
for f in figures/artifact_masked/*.png figures/artifact_masked/*.pdf; do
  [ -e "$f" ] || continue
  case "$(basename "$f")" in
    fig5_mechanism.*|figS2a_click_adaptation.*|figS2b_click_adaptation.*) continue ;;
  esac
  mv "$f" "$ART/" 2>/dev/null
done
for f in tables/artifact_masked/*; do
  [ -f "$f" ] || continue
  case "$(basename "$f")" in table_s1_adaptation.*) continue ;; esac
  mv "$f" "$TAB/" 2>/dev/null
done
echo "parked $(ls "$ART" | wc -l) figure files, $(ls "$TAB" | wc -l) table files"

run() {   # run <cohort> <script>
  local coh="$1" scr="$2" name; name=$(basename "$scr")
  local t0=$SECONDS
  if DISCO_ARTIFACT=masked DISCO_COHORT="$coh" "$PY" "$scr" \
       > "/tmp/rr_${name}.log" 2>&1; then
    echo "  OK    $(printf '%-44s' "$name") ${coh}  $((SECONDS-t0))s"
  else
    echo "  FAIL  $(printf '%-44s' "$name") ${coh}  $((SECONDS-t0))s  -> /tmp/rr_${name}.log"
    tail -3 "/tmp/rr_${name}.log" | sed 's/^/          /'
  fi
}

echo; echo "=== FIGURES ==="
for s in code/figures/fig*.py; do
  n=$(basename "$s")
  case "$n" in
    fig5_mechanism.py|figS2_click_adaptation.py) echo "  skip  $n (already current)"; continue ;;
    figS29_snr_rem_direction.py) run published "$s"; continue ;;
    figS3_recording_coverage.py) run extended  "$s"; continue ;;
  esac
  run standard "$s"
done

echo; echo "=== TABLES ==="
for s in code/tables/s*_table_*.py; do
  n=$(basename "$s")
  case "$n" in s1_table_adaptation.py) echo "  skip  $n (already current)"; continue ;; esac
  run standard "$s"
done

echo; echo "=== DONE ==="
echo "figures now: $(ls figures/artifact_masked/*.png 2>/dev/null | wc -l) png"
echo "tables  now: $(ls tables/artifact_masked/*.docx 2>/dev/null | wc -l) docx"
