#!/usr/bin/env bash
# Reading-time ablations and system comparisons on the SEEN sets (no retraining, no tuning,
# never --final). One reading per line below, run one after another so that the seconds per
# image are comparable (nothing else should be using the processor).
#
#   tiling   whole   the whole image at once (yolov8m-braille's own method)
#            tiles   fixed 640 px tiles with our merging of detections
#            scaled  our tiles sized from the measured cells, with overlap resolution
#   cap      300     the detections one call may return, as yolov8m-braille ships
#            2000    the limit our reader uses
#
#   YOLO_PX=<n> OUT=../retrain/15c2/ablation/systems bash bench/ablation.sh
#
# YOLO_PX is yolov8m-braille's target cell size (px), chosen on development sets (P3c).
# Truth is front-side cells; DSBI is also read against both sides at the end. Finished runs
# are skipped, so a stopped run can be started again.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-../retrain/15c2/ablation/systems}"
YOLO_PX="${YOLO_PX:?set YOLO_PX to the target cell size chosen for yolov8m-braille}"
MODELS="${MODELS:-../retrain/15c2/onnx-study-191}"
PY="${PY:-.pixi/envs/default/bin/python}"
export PYTHONPATH="$PWD/training:$PWD/experiments:$PWD/../brailleocr"
mkdir -p "$OUT"
FRONT="$OUT/cells-front.json"
[ -e "$FRONT" ] || $PY experiments/export_eval_manifest.py --dsbi-sides front \
    --splits-out "$OUT/splits-front.json" --cells-out "$FRONT"

run() {   # run <name> <manifest> <extra run_system.mjs args...>
    local name="$1" cells="$2"; shift 2
    [ -e "$OUT/$name.json" ] && [ -e "$OUT/$name.done" ] && { echo "--- skip: $name"; return; }
    echo "--- $(date +%H:%M:%S) $name"
    node bench/run_system.mjs --cells "$cells" --out "$OUT/$name.json" --role seen "$@" > "$OUT/$name.txt"
    $PY experiments/score_text.py "$OUT/$name.json" --out "$OUT/$name.text.json" > "$OUT/$name.text.txt" || true
    touch "$OUT/$name.done"
}

OURS=(--system ours --detector "$MODELS/cell_detector.onnx" --classifier "$MODELS/cell_classifier.onnx")
for T in whole tiles scaled; do
    run "ours-$T" "$FRONT" "${OURS[@]}" --tiling "$T"
done
run yolov8m-whole-cap300 "$FRONT" --tiling whole                         # as shipped
for T in whole tiles scaled; do
    run "yolov8m-$T-cap2000" "$FRONT" --tiling "$T" --max-det 2000 --frozen-target-cell-px "$YOLO_PX"
done
echo "=== finished $(date)"
