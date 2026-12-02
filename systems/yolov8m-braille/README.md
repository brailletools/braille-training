# yolov8m-braille

| | |
|---|---|
| Source | `code/`, a submodule of https://github.com/snoop2head/DotNeuralNet (MIT) |
| Weights | `code/weights/yolov8_braille.pt`, the same file as `yolov8m.pt` in `snoop2head/yolov8m-braille` on Hugging Face (MIT) |
| Model | YOLOv8m, 64 classes: each detection is a cell with its six dots. Saved 2023-03-06 |
| Their reading method | whole image at 640 px, confidence 0.15, ultralytics default suppression (per class, IoU 0.7), at most 300 cells |
| Training data | Angelina, DSBI, `braille_natural` and a Kaggle character set (DotNeuralNet README, repository structure). The Hugging Face model card is empty. Training settings stored in the checkpoint: base `yolov8m.pt`, 1200 epochs, batch 16, `imgsz` 640, dataset path `/root/connect_the_dots/YOLODataset/dataset.yaml` (private). **Which of these datasets trained the detector, and which splits, are not established**: treat scores on Angelina, DSBI and `braille_natural` as possibly on training images. Details: `retrain/15c2/ablation/p3c/provenance.md` |

## Run

```bash
pixi run -e export python systems/yolov8m-braille/export.py     # once
node bench/run_system.mjs --cells CELLS.json --out OUT.json --tiling whole --role dev
```

`--tiling` is `whole` (their method), `tiles` (640 px tiles) or `scaled` (our tiles sized from
the measured cells). Tiled modes use our merging of detections across tiles. Output lines and
spaces come from our layout code in every mode. `--target-cell-px` (default 30, chosen for our
models, not theirs) may only be changed on development sets.

To report both reading methods against front-side and both-side truth:

```bash
ROLE=seen bash bench/compare_system.sh
```

Their whole-image method keeps their 300-cell limit.

For the character score at IoU 0.5 (Ovodov's definition), make the manifest with
`--box-shape wide` and add `--truth-shape wide` with the system's own convention as
`--pred-shape` (ours: `narrow`; this model's boxes look wide, not established).

## Seen in a first check (2 development pages per set; not a result)

- `whole` mode matches the ultralytics library on three pages: same boxes (at least 99.7%
  matched), same dots.
- Their 300-cell cap cuts off full DSBI pages (513 labeled front cells on one).
- With 640 px tiles the model also reads dents from the back of the page (seen on an Angelina
  book page), which front-side truth counts as errors. So tiling comparisons need care.
- `scaled` gave the same output as `tiles`: at the default target the measured cells were
  close enough to the first pass that nothing was re-tiled.
