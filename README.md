# braille-training

Trains and measures the models used by the Braille reader in
[`brailleocr`](https://github.com/brailletools/brailleocr). The plan is to grow it into a
benchmark where published Braille reading methods can be compared on the same data; see
`BENCHMARK_DESIGN.md`. Today it covers our own models only.

| Path | What |
|---|---|
| `training/` | Dataset loaders, tile and crop preparation, training, ONNX export |
| `eval/` | Scores the JavaScript reader; `splits.json` lists each evaluation set, with file hashes and its role |
| `experiments/` | Retraining script, comparisons, text scoring, labeling tools |
| `labels/` | Human-verified labels from the labeling tool |
| `tests/` | Python tests |

No datasets or model weights are stored here. Comments that cite `AUDIT.md` or `RESEARCH.md`
refer to the project's private notes.

## Licence

AGPL-3.0 (see `LICENSE`), as is Ultralytics YOLOv8, which trains the detector. The licence
does not cover any third-party dataset.

## Setup

Lay the repositories out side by side: `brailleocr`, `braille-training`, `dataset` (with its
Angelina and DSBI submodules) and `liblouis-env`. Then, here:

```bash
(cd ../brailleocr/js && npm ci)   # the reader's own dependencies
npm ci                            # the scorer's
pixi install
pixi run -e dev test              # Python
npm test                          # scorer
```

The modules shared with the reader (`dot_pattern_utils`, `reader`, `model_fetch`) are imported
from `../brailleocr`; `pixi.toml` and `pytest.ini` set that path, so run Python through pixi.

## Evaluate

```bash
pixi run python experiments/export_eval_manifest.py --cells-out /tmp/eval-cells.json
node eval/run.mjs --cells /tmp/eval-cells.json --out /tmp/eval-results.json --role dev
node eval/run.mjs --summarize /tmp/eval-results.json      # the table again, without rerunning
```

Results files record how they were made, in `provenance`: the commits of this repository and
of `brailleocr`, whether either tree was changed (with a hash of the uncommitted changes to
code), SHA-256 of the model files and the manifest, the options, library versions and the date.
A file made from another (`score_text.py`, another layout) keeps the earlier block in
`provenance.source`; it is `null` for older files, which recorded none. To publish a file, use
`experiments/publish_results.py`, which keeps the block. A run stops if an image's content does
not match the SHA-256 in the manifest.

**Choosing anything** (a threshold, a model, a box shape): use `--role dev` and nothing else.
Held-out sets run only with `--final`. Every figure states its unit (cell, dot, page) and
intervals resample pages.

## Train

The retraining script runs every step, can be stopped and restarted, and writes outside the
repositories:

```bash
caffeinate -i bash experiments/retrain_box_shape.sh
```

There are two kinds of model. A **study** model (the default) trains on the train splits
only. A **release** model, for the web editor, also trains on the test sets.

```bash
ARMS=release caffeinate -i bash experiments/retrain_box_shape.sh
```

Both data preparation scripts stop if a held-out image would be used at all, or a development
image would be trained on (`training/data_policy.py`).

Promoting a trained model into `../dataset/models/` is a decision, not a build step. A model
trained with a `--target-cell-px` other than 30 also needs the reader to use that value.

## Label

`experiments/label_batch.py` pre-fills pages with the Python reader's predictions and
`experiments/label_tool.py` builds a page you correct in the browser; corrections are merged
into training data with `experiments/merge_corrections.py`. See `labels/README.md`.
