#!/usr/bin/env bash
# The one-time run on the held-out `braillebook` set, exactly as braille-research/PREREGISTRATION_braillebook.md
# fixes it. Checks the files and the tree first and stops on any difference. Never run it twice.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/training:$PWD/experiments:$PWD/../brailleocr"
OUT=../retrain/15c2/final; mkdir -p "$OUT"
[ -e "$OUT/DONE" ] && { echo "already run: $OUT/DONE exists" >&2; exit 2; }
[ -z "$(git status --short)" ] || { echo "the tree is not clean" >&2; exit 2; }
[ -z "$(git -C ../brailleocr status --short)" ] || { echo "brailleocr is not clean" >&2; exit 2; }
check() { [ "$(shasum -a 256 "$1" | cut -c1-64)" = "$2" ] || { echo "hash differs: $1" >&2; exit 2; }; }
M=../retrain/15c2/onnx-study-191; Y=../retrain/systems/yolov8m-braille; Q=../retrain/systems/brailleqwen/model
check $M/cell_detector.onnx d9ae086aacc625e0025ed01cf169c03068af6b53194d36751885065e46f1b0b6
check $M/cell_classifier.onnx 53fa7923103379c2cdf6e5f17879895b146bc568af08c730826dc39c66136cc5
check $Y/yolov8_braille.onnx 7604c74bdb65eae4f6789fe79efae18449b03837aac5360169c3a963938eeef5
check $Y/classes.txt 6d504165481d74a61c4f0feeabfb9f7bb00c0ab634c1e1d5fe824117843948ae
check $Q/model.safetensors f525727ead20a6af2d619394648f0e4d2b6788fe4203eb1dc3d89dba0cba0374
PY=.pixi/envs/default/bin/python
$PY experiments/export_eval_manifest.py --cells-out "$OUT/cells-final.json" --splits-out "$OUT/splits-final.json" > "$OUT/manifest.log" 2>&1
git status --short | grep -q . && { echo "the manifest export changed the tree" >&2; exit 2; } || true
run() { n=$1; shift; echo "--- $(date +%T) $n"; node bench/run_system.mjs --cells "$OUT/cells-final.json" --out "$OUT/$n.json" --sets braillebook --final "$@" > "$OUT/$n.txt" 2>"$OUT/$n.err"
        $PY experiments/score_text.py "$OUT/$n.json" --out "$OUT/$n.text.json" > "$OUT/$n.text.txt" 2>&1; }
run ours-scaled --system ours --detector $M/cell_detector.onnx --classifier $M/cell_classifier.onnx --tiling scaled
run yolov8m-whole-cap300 --tiling whole
run yolov8m-scaled-cap2000 --tiling scaled --max-det 2000 --frozen-target-cell-px 12
echo "--- $(date +%T) brailleqwen"
(cd systems/brailleqwen && PYTHONPATH= .pixi/envs/default/bin/python read.py --cells ../../$OUT/cells-final.json --out ../../$OUT/brailleqwen.json --sets braillebook --final > ../../$OUT/brailleqwen.log 2>&1)
$PY experiments/score_text.py "$OUT/brailleqwen.json" --out "$OUT/brailleqwen.text.json" > "$OUT/brailleqwen.text.txt" 2>&1
touch "$OUT/DONE"; echo "=== finished $(date)"
