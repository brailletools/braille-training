#!/usr/bin/env python3
"""
Look for training images that are resized or re-encoded copies of held-out images, which the
file-hash check in training/data_policy.py cannot catch.

Compares every image a release model trains on (including all of braille_natural's test set)
with every held-out image, using a 256-bit difference hash, in all four rotations. Prints the
closest pairs: check any with a small distance by eye. Unrelated images typically differ in
about 128 bits. A different photograph or a crop of the same page is NOT found.

Usage:  pixi run python experiments/near_duplicates.py [--show 5] [--braillebench]
"""

import argparse
import json

import PIL.Image
import PIL.ImageOps

import angelina_data
import data_policy
import prepare_yolo_dataset
from dot_pattern_utils import REPOS_ROOT

SIDE = 16      # the hash has SIDE * SIDE bits


def dhash(image):
    """Which of each pair of neighbouring pixels is brighter, on a small grayscale copy."""
    small = image.convert('L').resize((SIDE + 1, SIDE), PIL.Image.LANCZOS)
    px = small.tobytes()
    bits = 0
    for y in range(SIDE):
        for x in range(SIDE):
            i = y * (SIDE + 1) + x
            bits = bits << 1 | (px[i] > px[i + 1])
    return bits


def hashes(path, rotations=(0,)):
    with PIL.Image.open(path) as im:
        im = PIL.ImageOps.exif_transpose(im)
        return [dhash(im.rotate(a, expand=True)) for a in rotations]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--show', type=int, default=5, help='how many of the closest pairs to print')
    ap.add_argument('--braillebench', action='store_true',
                    help='also compare the BrailleBench photos (seen: the reader was developed '
                         'with them) with the held-out images')
    args = ap.parse_args()

    splits = json.loads(data_policy.SPLITS.read_text())['sets']
    held = [(item['id'], REPOS_ROOT / item['root'] / item['image'])
            for members in splits.values() for item in members if item['role'] == 'held-out']
    if not held:
        raise SystemExit('no held-out images listed')

    sources = prepare_yolo_dataset.gather(single_class=True, dsbi_sides='front', release=True)
    train = [img for tag, *_, entries in sources for img, _, split in entries
             if split == 'train' or (tag == 'braille_natural' and split == 'test')]
    train += [img for img, split in angelina_data.collect_negatives() if split == 'train']

    if args.braillebench:
        train += [REPOS_ROOT / item['root'] / item['image'] for item in splits['braillebench']]

    held_hashes = [(name, hashes(path)[0]) for name, path in held]
    pairs = []
    for img in train:
        turned = hashes(img, (0, 90, 180, 270))
        distance, name = min((bin(h ^ other).count('1'), name)
                             for name, other in held_hashes for h in turned)
        pairs.append((distance, str(img.relative_to(REPOS_ROOT)), name))
    pairs.sort()

    print(f'{len(train)} training images against {len(held)} held-out images')
    print(f'closest pairs (bits that differ, of {SIDE * SIDE}):')
    for distance, img, name in pairs[:args.show]:
        print(f'  {distance:4d}  {img}  ~  {name}')


if __name__ == '__main__':
    main()
