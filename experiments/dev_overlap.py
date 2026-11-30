#!/usr/bin/env python3
"""
Check that no development page of a study model is also in its training data.

Three checks, from strict to broad, of every development image against every training image:

  1. identical files (SHA-256)
  2. resized, re-encoded or quarter-turned copies (difference hash, see near_duplicates.py)
  3. shared text: the share of each development page's runs of RUN consecutive labeled cells
     (spaces ignored) that also occur on some training page. This finds another photo of the
     same page, or the same text in another book. Needs cell labels, so it covers Angelina
     and DSBI, not braille_natural or the images without Braille.

Usage:  pixi run python experiments/dev_overlap.py
"""

import hashlib
import statistics

import PIL.Image
import PIL.ImageOps

import angelina_data
import dsbi_data
import near_duplicates
import prepare_yolo_dataset
from dot_pattern_utils import REPOS_ROOT

RUN = 12      # cells; long enough that common words alone rarely fill one


def lines_of(cells):
    """Cells (fractional boxes) grouped into rows, top to bottom, each left to right."""
    height = statistics.median(c['frac_bbox'][3] - c['frac_bbox'][1] for c in cells)
    rows = []
    for c in sorted(cells, key=lambda c: c['frac_bbox'][1]):
        if rows and c['frac_bbox'][1] - rows[-1][-1]['frac_bbox'][1] < height / 2:
            rows[-1].append(c)
        else:
            rows.append([c])
    return [sorted(row, key=lambda c: c['frac_bbox'][0]) for row in rows]


def runs(cells):
    """Every run of RUN consecutive cells in reading order."""
    if not cells:
        return set()
    sequence = [c['label'] for row in lines_of(cells) for c in row]
    return {tuple(sequence[i:i + RUN]) for i in range(len(sequence) - RUN + 1)}


def cells_of(tag, image, annotation):
    if tag == 'angelina':
        return angelina_data.load_csv(annotation)
    with PIL.Image.open(image) as im:
        width, height = PIL.ImageOps.exif_transpose(im).size
    if tag == 'dsbi':
        return dsbi_data.load_page_cells(annotation, width, height)
    return None      # no dot labels


def name(path):
    return str(path.relative_to(REPOS_ROOT / 'dataset' / 'data'))


def main():
    sources = prepare_yolo_dataset.gather(single_class=True, dsbi_sides='front')
    items = [(tag, image, annotation, split)
             for tag, *_, entries in sources for image, annotation, split in entries]
    items += [('negative', image, None, split)
              for image, split in angelina_data.collect_negatives()]
    dev = [i for i in items if i[3] == 'val' and i[0] == 'angelina']
    train = [i for i in items if i[3] == 'train']
    print(f'{len(dev)} Angelina development images against {len(train)} training images')

    digests = {hashlib.sha256(i[1].read_bytes()).hexdigest(): i[1] for i in train}
    same = [(name(i[1]), name(digests[d])) for i in dev
            if (d := hashlib.sha256(i[1].read_bytes()).hexdigest()) in digests]
    print(f'1. identical files: {len(same)}', *same, sep='\n   ')

    dev_hashes = [(i[1], near_duplicates.hashes(i[1])[0]) for i in dev]
    closest = []
    for _, image, _, _ in train:
        turned = near_duplicates.hashes(image, (0, 90, 180, 270))
        closest.append(min((bin(h ^ other).count('1'), name(image), name(d))
                           for d, other in dev_hashes for h in turned))
    print('2. closest image pairs (bits that differ, of 256; copies are near 0):')
    for distance, a, b in sorted(closest)[:3]:
        print(f'   {distance:4d}  {a}  ~  {b}')

    index = {}
    for tag, image, annotation, _ in train:
        cells = cells_of(tag, image, annotation) if tag in ('angelina', 'dsbi') else None
        for run in runs(cells or []):
            index.setdefault(run, set()).add(name(image))
    print(f'3. runs of {RUN} cells also in training text, per development page:')
    for tag, image, annotation, _ in dev:
        page = runs(cells_of(tag, image, annotation))
        found = [r for r in page if r in index]
        sources_hit = {}
        for r in found:
            for other in index[r]:
                sources_hit[other] = sources_hit.get(other, 0) + 1
        top = max(sources_hit.items(), key=lambda x: x[1], default=('', 0))
        print(f'   {100 * len(found) / max(1, len(page)):5.1f}% of {len(page):4d}  {name(image)}'
              + (f'   most from {top[0]} ({top[1]})' if top[1] else ''))


if __name__ == '__main__':
    main()
