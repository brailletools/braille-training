#!/usr/bin/env python3
"""
Convert the authors' YOLOv8m weights (in the code/ submodule) to ONNX, so that the benchmark
can run them through the same tiling code as our reader. Output goes outside the repository.

Usage:  pixi run -e export python systems/yolov8m-braille/export.py

The weights are a pickle from a third party: loading one runs code. This file stops unless its
hash is the one that was inspected (it matches snoop2head/yolov8m-braille on Hugging Face).
"""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / 'code' / 'weights' / 'yolov8_braille.pt'
SHA256 = 'aeb1fe31f75dd9e3860434d4067c7537b1159a407ebc2848156aad8cda4ed842'
OUT = HERE.parents[2] / 'retrain' / 'systems' / 'yolov8m-braille'


def main():
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f'{WEIGHTS} is not the inspected file; check it before loading it')
    os.environ.setdefault('YOLO_AUTOINSTALL', 'false')      # never install packages on load
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory() as work:     # ultralytics writes beside the weights
        copy = Path(work) / WEIGHTS.name
        shutil.copy(WEIGHTS, copy)
        model = YOLO(str(copy))
        names = [model.names[i] for i in range(len(model.names))]
        if sorted(names) != sorted(format(i, '06b') for i in range(64)):
            raise SystemExit('expected 64 classes named by their six dots')
        exported = model.export(format='onnx', simplify=True, imgsz=640, dynamic=True)
        OUT.mkdir(parents=True, exist_ok=True)
        shutil.move(exported, OUT / 'yolov8_braille.onnx')
        (OUT / 'classes.txt').write_text('\n'.join(names) + '\n')
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
