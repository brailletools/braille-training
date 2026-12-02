#!/usr/bin/env bash
# Retraining experiment 1: label box shape, wide vs narrow (AUDIT section H).
#
# Three arms with the same data, settings and seed:
#   wide    wide boxes, tiles sized so a box is 30 px wide
#   narrow  narrow boxes, 30 px
#   wide42  wide boxes, 42 px: the same image resolution as `narrow`, because a wide box is
#           0.75 of the cell pitch and a narrow one 0.54 (30 * 0.75 / 0.54 = 41.7). Without
#           this arm, box shape and resolution are mixed together. It trains only a detector
#           and reuses the `wide` classifier, whose crops do not depend on the tile size.
#   front   like `narrow`, but the detector learns only the raised (front) side of DSBI's
#           two-sided pages, so dents from the back are background. Reuses the `narrow`
#           classifier. Scored on front-side truth, beside `narrow` and the July models
#           rescored on that same truth. The other arms train and score on both sides.
#
# Three more arms are not part of the experiment and run only when asked for:
#   study   the `front` recipe on the 2026-11-29 split (training/angelina_data.py): the
#           authors' 49 'val' pages neither train nor validate, and new development pages
#           choose the weights. Trains its own classifier. Run it with
#             ARMS=study caffeinate -i bash experiments/retrain_box_shape.sh
#           The older arms' development scores used the old split: do not compare them.
#   study-seed1  `study` again with another random seed for both models (same data), to see
#           how much results differ between runs.
#   study-191, study-aug, study-191-aug
#           the pre-registered runs of CHECKLIST 15c2: fixed schedules (detector: last
#           epoch; classifier: 22 epochs, cosine, last epoch). `191` also trains on the
#           Angelina development pages (--refit); `aug` adds folder-balanced sampling and
#           phone augmentation. `study-aug` is scored on development sets beside the earlier
#           `study` model (the gate: run study-191-aug only if it passes). The 191 arms are
#           scored on the seen sets beside `front`. Earlier models come from $BASE
#           (default ../retrain/box-shape) and are rescored with the current reader.
#             OUT=../retrain/15c2 ARMS="study-191 study-aug" \
#               caffeinate -i bash experiments/retrain_box_shape.sh
#   release the model to ship: the `front` recipe with --release, so detector and classifier
#           also train on the test sets already looked at (training/data_policy.py). Score it
#           on development sets only. Run it with
#             ARMS=release caffeinate -i bash experiments/retrain_box_shape.sh
#           Set NATURAL_EXCLUDE to a reviewed list of braille_natural test files to leave
#           out, to add the rest of that set to training.
# Each is exported to ONNX and scored with the shipped JavaScript reader on DEVELOPMENT sets
# only (AUDIT section I). Nothing is promoted into ../dataset/models.
#
# Run from the braille-training folder, in a normal terminal (training needs the GPU):
#
#   caffeinate -i bash experiments/retrain_box_shape.sh
#
# Finished steps are skipped, and an interrupted detector run resumes, so re-running the
# same command after a stop continues where it left off. Everything goes to $OUT (default
# ../retrain/box-shape, which is outside the repositories and survives reboots), including
# run.log.
#
# Settings (environment variables): OUT, BASE, ARMS, EPOCHS_DET, EPOCHS_CLF, SMOKE=1 (tiny run
# that only checks every step works), PY and PY_EXPORT (how to start Python).
set -euo pipefail

SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$SELF")/.."
REPO="$PWD"
OUT="${OUT:-$REPO/../retrain/box-shape}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
ARMS="${ARMS:-wide narrow wide42 front}"
BASE="${BASE:-$REPO/../retrain/box-shape}"   # earlier models, for the 15c2 arms
EPOCHS_DET="${EPOCHS_DET:-100}"
EPOCHS_CLF="${EPOCHS_CLF:-30}"
EPOCHS_CLF_FIXED=22
PY="${PY:-pixi run python}"
PY_EXPORT="${PY_EXPORT:-pixi run -e export python}"
DET_EXTRA=()
CLF_EXTRA=()
EVAL_EXTRA=()
if [ "${SMOKE:-0}" = 1 ]; then
    EPOCHS_DET=1; EPOCHS_CLF=1; EPOCHS_CLF_FIXED=1
    DET_EXTRA=(--fraction 0.01 --batch 4)
    CLF_EXTRA=(--limit 200 --workers 0)
    EVAL_EXTRA=(--limit 2)
fi

# Run the rest through tee so that everything also lands in run.log; pipefail keeps the
# exit status of the work, not of tee.
if [ -z "${RETRAIN_LOGGING:-}" ]; then
    OUT="$OUT" RETRAIN_LOGGING=1 bash "$SELF" "$@" 2>&1 | tee -a "$OUT/run.log"
    exit
fi
echo "=== $(date) :: arms: $ARMS, output: $OUT, smoke: ${SMOKE:-0}"
for R in "$REPO" "$REPO/../brailleocr"; do
    echo "$(basename "$R"): $(git -C "$R" log -1 --format='%h %s')"
    git -C "$R" status --short | sed 's/^/  uncommitted: /' | head -40
done

step() {   # step <marker> <description> <command...>: run once, remember success
    local marker="$OUT/done/$1"; shift
    local what="$1"; shift
    if [ -e "$marker" ]; then echo "--- skip (done): $what"; return; fi
    echo "--- $(date +%H:%M:%S) $what"
    "$@"
    mkdir -p "$(dirname "$marker")"; touch "$marker"
}

compare() {   # compare <A> <B>, if both have been scored
    [ -e "$OUT/eval-dev-$1.json" ] && [ -e "$OUT/eval-dev-$2.json" ] || return 0
    echo "--- comparison on development sets: $1 vs $2"
    $PY experiments/compare_results.py "$OUT/eval-dev-$1.json" "$OUT/eval-dev-$2.json" \
        --names "$1" "$2" | tee "$OUT/comparison-dev-$1-vs-$2.txt"
}

score_seen() {   # score_seen <name> <manifest arm> <ONNX folder>: seen sets, never held-out
    step "$1.eval-seen" "$1: score on seen sets" \
        node eval/run.mjs --role seen --cells "$OUT/cells-$2.json" --out "$OUT/eval-seen-$1.json" \
            --detector "$3/cell_detector.onnx" --classifier "$3/cell_classifier.onnx" \
            ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"}
    step "$1.text-seen" "$1: score the text set" \
        $PY experiments/score_text.py "$OUT/eval-seen-$1.json" --out "$OUT/text-seen-$1.json"
}

compare_as() {   # compare_as <file prefix> <A> <B>
    echo "--- comparison, $1: $2 vs $3"
    $PY experiments/compare_results.py "$OUT/$1-$2.json" "$OUT/$1-$3.json" --names "$2" "$3" \
        | tee "$OUT/comparison-$1-$2-vs-$3.txt"
}

for S in $ARMS; do
    SIDES=both
    DATA_FLAGS=()       # for both data preparation scripts
    DET_DATA_FLAGS=()   # for the detector's only
    SEED_FLAGS=()       # for both training scripts; empty means each script's own default
    BOTH_TRAIN=()       # for both training scripts
    CLF_FIXED=()        # for the classifier's training
    CLF_EPOCHS="$EPOCHS_CLF"
    DET_WEIGHTS=best.pt
    FIXED=0             # 1: a 15c2 arm
    case "$S" in
        wide)   SHAPE=wide;   PX=30; CLF=wide ;;
        narrow) SHAPE=narrow; PX=30; CLF=narrow ;;
        wide42) SHAPE=wide;   PX=42; CLF=wide ;;
        front)  SHAPE=narrow; PX=30; CLF=narrow; SIDES=front ;;
        study)  SHAPE=narrow; PX=30; CLF=study; SIDES=front ;;
        study-seed1) SHAPE=narrow; PX=30; CLF=study-seed1; SIDES=front; SEED_FLAGS=(--seed 1) ;;
        study-191|study-aug|study-191-aug)
                SHAPE=narrow; PX=30; CLF="$S"; SIDES=front; FIXED=1
                DET_WEIGHTS=last.pt; CLF_EPOCHS="$EPOCHS_CLF_FIXED"; CLF_FIXED=(--fixed-schedule)
                case "$S" in *191*) DATA_FLAGS+=(--refit) ;; esac
                case "$S" in *aug) DATA_FLAGS+=(--folder-weights)
                                   BOTH_TRAIN=(--folder-weights --phone-aug 0.5) ;; esac ;;
        release) SHAPE=narrow; PX=30; CLF=release; SIDES=front; DATA_FLAGS=(--release)
                 if [ -n "${NATURAL_EXCLUDE:-}" ]; then
                     DET_DATA_FLAGS=(--natural-exclude "$NATURAL_EXCLUDE")
                 fi ;;
        *) echo "unknown arm: $S" >&2; exit 2 ;;
    esac
    # A half-built data folder must not be reused, so it is rebuilt unless marked done.
    [ -e "$OUT/done/$S.yolo-data" ] || rm -rf "$OUT/yolo-$S"
    step "$S.yolo-data" "$S: detector tiles" \
        $PY training/prepare_yolo_dataset.py --single-class --box-shape "$SHAPE" --target-cell-px "$PX" \
            --dsbi-sides "$SIDES" --out "$OUT/yolo-$S" \
            ${DATA_FLAGS[@]+"${DATA_FLAGS[@]}"} ${DET_DATA_FLAGS[@]+"${DET_DATA_FLAGS[@]}"}
    step "$S.detector" "$S: train detector ($EPOCHS_DET epochs)" \
        $PY training/train_detector.py --data "$OUT/yolo-$S/dataset.yaml" --project "$OUT/detector" --name "$S" \
            --epochs "$EPOCHS_DET" --resume --eval-split val ${SEED_FLAGS[@]+"${SEED_FLAGS[@]}"} \
            ${BOTH_TRAIN[@]+"${BOTH_TRAIN[@]}"} \
            ${DET_EXTRA[@]+"${DET_EXTRA[@]}"}
    if [ "$CLF" = "$S" ]; then
        [ -e "$OUT/done/$S.crops" ] || rm -rf "$OUT/crops-$S"
        step "$S.crops" "$S: classifier crops" \
            $PY training/extract_crops.py --sources angelina,dsbi --box-shape "$SHAPE" --out "$OUT/crops-$S" \
                ${DATA_FLAGS[@]+"${DATA_FLAGS[@]}"}
        step "$S.classifier" "$S: train classifier (up to $CLF_EPOCHS epochs)" \
            $PY training/train_classifier.py --crop-dir "$OUT/crops-$S" --epochs "$CLF_EPOCHS" --skip-test \
                ${SEED_FLAGS[@]+"${SEED_FLAGS[@]}"} ${BOTH_TRAIN[@]+"${BOTH_TRAIN[@]}"} \
                ${CLF_FIXED[@]+"${CLF_FIXED[@]}"} ${CLF_EXTRA[@]+"${CLF_EXTRA[@]}"}
    elif [ ! -e "$OUT/done/$CLF.classifier" ]; then
        echo "$S reuses the $CLF classifier, which is not trained yet: run the $CLF arm first" >&2; exit 2
    fi
    step "$S.onnx" "$S: export ONNX" \
        $PY_EXPORT training/export_onnx.py --detector "$OUT/detector/$S/weights/$DET_WEIGHTS" \
            --classifier "$OUT/crops-$CLF/cell_classifier.pt" --out-dir "$OUT/onnx-$S"
    step "$S.manifest" "$S: evaluation manifest" \
        $PY experiments/export_eval_manifest.py --box-shape "$SHAPE" --dsbi-sides "$SIDES" \
            --splits-out "$OUT/splits-$S.json" --cells-out "$OUT/cells-$S.json"
    case "$S" in *191*)    # trained on angelina-dev, so scored on the seen sets only
        score_seen front "$S" "$BASE/onnx-front"
        score_seen "$S" "$S" "$OUT/onnx-$S"
        compare_as eval-seen front "$S"
        compare_as text-seen front "$S"
        continue ;;
    esac
    step "$S.eval-dev" "$S: score on development sets" \
        node eval/run.mjs --role dev --cells "$OUT/cells-$S.json" --out "$OUT/eval-dev-$S.json" \
            --target-cell-px "$PX" \
            --detector "$OUT/onnx-$S/cell_detector.onnx" --classifier "$OUT/onnx-$S/cell_classifier.onnx" \
            ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"}
    if [ "$FIXED" = 1 ]; then     # the gate: beside the earlier `study` model
        step "study.eval-dev" "study: score on development sets" \
            node eval/run.mjs --role dev --cells "$OUT/cells-$S.json" --out "$OUT/eval-dev-study.json" \
                --detector "$BASE/onnx-study/cell_detector.onnx" \
                --classifier "$BASE/onnx-study/cell_classifier.onnx" \
                ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"}
        compare_as eval-dev study "$S"
    fi
done

# `narrow` and the July models were first scored on both sides: rescore them on the
# front-side truth, so that all three are measured the same way.
if [ -e "$OUT/done/front.eval-dev" ]; then
    mkdir -p "$OUT/onnx-july"
    for F in cell_detector.onnx cell_classifier.onnx; do
        git -C "$REPO/../dataset" show "v0.1.1:models/$F" > "$OUT/onnx-july/$F"
    done
    for M in narrow july; do
        step "front.baseline-$M" "front truth: score the $M models" \
            node eval/run.mjs --role dev --cells "$OUT/cells-front.json" --out "$OUT/eval-dev-front-$M.json" \
                --detector "$OUT/onnx-$M/cell_detector.onnx" --classifier "$OUT/onnx-$M/cell_classifier.onnx" \
                ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"}
        compare front "front-$M"
    done
fi

compare study-seed1 study
compare release front
compare wide narrow
compare wide42 narrow
compare wide42 wide
echo "=== $(date) finished"
