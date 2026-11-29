#!/usr/bin/env bash
# Another group's reader, scored both ways on both kinds of truth:
#
#   reading  whole    their method: the whole image at once
#            scaled   our tiles sized from the measured cells
#   truth    front    front-side cells only (what our reader reports); every set
#            both     both sides, on DSBI only: the other sets have no back-side labels
#
#   ROLE=dev bash bench/compare_system.sh        (ROLE=seen for the report; LIMIT=1 to try it)
#
# Held-out sets are never run from here. Results go to $OUT, outside the repositories.
set -euo pipefail
cd "$(dirname "$0")/.."
ROLE="${ROLE:-dev}"
OUT="${OUT:-../retrain/systems/yolov8m-braille/results}"
PY="${PY:-pixi run python}"
case "$ROLE" in dev|seen) ;; *) echo "ROLE must be dev or seen" >&2; exit 2 ;; esac
LIMIT_FLAGS=()
[ -z "${LIMIT:-}" ] || LIMIT_FLAGS=(--limit "$LIMIT")
mkdir -p "$OUT"
for TRUTH in front both; do
    # box shape does not affect matching or the cell error rate (eval/metrics.js)
    $PY experiments/export_eval_manifest.py --dsbi-sides "$TRUTH" \
        --splits-out "$OUT/splits-$TRUTH.json" --cells-out "$OUT/cells-$TRUTH.json"
    SET_FLAGS=()
    if [ "$TRUTH" = both ]; then SET_FLAGS=(--sets "dsbi-$([ "$ROLE" = dev ] && echo val || echo test)"); fi
    for TILING in whole scaled; do
        NAME="$ROLE-$TRUTH-$TILING"
        node bench/run_system.mjs --cells "$OUT/cells-$TRUTH.json" --out "$OUT/$NAME.json" \
            --tiling "$TILING" --role "$ROLE" \
            ${SET_FLAGS[@]+"${SET_FLAGS[@]}"} ${LIMIT_FLAGS[@]+"${LIMIT_FLAGS[@]}"}
        echo "=== reading: $TILING, truth: $TRUTH, role: $ROLE" | tee "$OUT/$NAME.txt"
        node eval/run.mjs --summarize "$OUT/$NAME.json" | tee -a "$OUT/$NAME.txt"
    done
done
