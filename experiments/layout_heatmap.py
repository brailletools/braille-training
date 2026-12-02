#!/usr/bin/env python3
"""
Per-image heatmaps of the layout ablation (experiments/layout_ablation.py): one column per
labeled image, one row per layout and measure; colour is the image's CER. One figure per
ordering of the images (AXES): residual page tilt (lineLayout.js estimateSkew, via
bench/page_tilt.mjs), detected cells per page, median detected cell height in pixels, and the
number of distinct colours of the photo (RGB quantised to 4 bits a channel; 1 to 4096 and
mostly a measure of how colourful or noisy the photo is, and of JPEG artefacts).

The reference is laid out by layout (c), so it favours (c): the figure says how far each
layout is from ours on each page, not accuracy. Rows 'no blanks' strip U+2800 from both sides.

  python experiments/layout_heatmap.py DIR [--cells CELLS.json]
reads DIR/layout-ablation.json and DIR/cells-study-191-seen.json, writes DIR/layout-heatmap.png
DIR/layout-heatmap-AXIS.png for each axis and DIR/layout-heatmap.json (features and values).
"""
import argparse
import io
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from provenance import REPOS, read_listed  # noqa: E402

LAYOUTS = (('yolov8m', '(a) YOLOv8m'), ('angelina', '(b) AngelinaReader'), ('ours', '(c) ours'))


# axis name -> (feature key, x-axis label)
AXES = {'tilt': ('tiltDegrees', 'page tilt left in the cells, degrees (absolute)'),
        'cells': ('cells', 'cells detected on the page'),
        'cellpx': ('cellPx', 'median detected cell height, pixels'),
        'colors': ('colors', 'distinct colours in the photo (RGB, 4 bits a channel)')}


def count_colors(data):
    """Distinct colours of an image's bytes, RGB quantised to 4 bits a channel."""
    import numpy as np
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert('RGB')
    q = (np.asarray(im, dtype=np.uint16) >> 4)
    return int(len(np.unique((q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2])))


def features(ids, tilts, cell_rows, items):
    """{id: {tiltDegrees, cells, cellPx, colors}} for the images in `ids`."""
    out = {}
    for i in ids:
        item = items[i]
        path = REPOS / (item.get('root') or item['_data_root']) / item['image']
        out[i] = {'tiltDegrees': math.degrees(abs(tilts[i]['tilt'])),
                  'cells': tilts[i]['cells'],
                  'cellPx': statistics.median(c['h'] for c in cell_rows[i]) if cell_rows[i] else 0,
                  'colors': count_colors(read_listed(path, item))}
    return out


def matrix(per_image, order):
    """Images present for every layout, ordered by `order` (id -> value; ties by id): (ids, rows) with rows
    [(label, [cer per image])] for CER and CER without blanks, per layout. An image with no
    labeled cells without blanks is NaN."""
    ids = set.intersection(*({r['id'] for r in per_image[name]} for name, _ in LAYOUTS))
    ids = sorted(ids, key=lambda i: (order[i], i))
    rows = []
    for key, suffix in (('cer', ''), ('cerNoSpaces', ', no blanks')):
        for name, label in LAYOUTS:
            by_id = {r['id']: r for r in per_image[name]}
            rows.append((label + suffix,
                         [by_id[i][key] if by_id[i][key] is not None else math.nan for i in ids]))
    return ids, rows


def draw(ids, rows, values, sets, xlabel, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    data = np.array([v for _, v in rows])
    fig, (ax_set, ax) = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True,
                                     gridspec_kw={'height_ratios': [1, 9], 'hspace': 0.04})
    names = sorted(set(sets.values()))
    ax_set.imshow([[names.index(sets[i]) for i in ids]], aspect='auto', cmap='tab10',
                  vmin=0, vmax=9, interpolation='nearest')
    ax_set.set_yticks([0], ['set'])
    ax_set.tick_params(bottom=False)
    im = ax.imshow(data, aspect='auto', cmap='viridis', vmin=0, vmax=0.5, interpolation='nearest')
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.axhline(2.5, color='white', lw=2)
    ticks = np.linspace(0, len(ids) - 1, 6).astype(int)
    ax.set_xticks(ticks, [f'{values[ids[t]]:.3g}' for t in ticks])
    ax.set_xlabel(f'{len(ids)} labeled images, ordered by {xlabel}')
    fig.colorbar(im, ax=[ax_set, ax], pad=0.01,
                 label='CER vs our layout of the labeled cells (capped at 0.5)')
    handles = [plt.Rectangle((0, 0), 1, 1, color=plt.cm.tab10(names.index(n) / 9)) for n in names]
    ax_set.legend(handles, names, ncol=len(names), fontsize=7, loc='lower center',
                  bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def tercile_means(ids, rows, values):
    """Mean CER of each row over the lower, middle and upper third of the images by value."""
    n = len(ids)
    out = {}
    for label, v in rows:
        out[label] = [statistics.mean(x for x in v[lo:hi] if x == x)
                      for lo, hi in ((0, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n))]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir')
    ap.add_argument('--cells', help='default DIR/cells-study-191-seen.json')
    ap.add_argument('--manifest', required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    cells = args.cells or str(d / 'cells-study-191-seen.json')
    tilt_path = d / 'page-tilt.json'
    subprocess.run(['node', str(HERE.parent / 'bench' / 'page_tilt.mjs'), '--cells', cells,
                    '--out', str(tilt_path)], check=True)
    tilts = json.loads(tilt_path.read_text())
    per_image = json.loads((d / 'layout-ablation.json').read_text())['perImage']['cellLevel']
    cell_rows = {r['id']: r['cells'] for r in json.loads(Path(cells).read_text())['rows']
                 if 'cells' in r}
    manifest = json.loads(Path(args.manifest).read_text())
    items = {i['id']: {**i, '_data_root': manifest['data_root']} for i in manifest['items']}
    sets = {r['id']: r['set'] for r in per_image['ours']}
    feats = features(sorted(sets), tilts, cell_rows, items)

    result = {'note': 'reference is laid out by (c) and favours it', 'features': feats,
              'axes': {}}
    for axis, (key, xlabel) in AXES.items():
        values = {i: f[key] for i, f in feats.items()}
        ids, rows = matrix(per_image, values)
        draw(ids, rows, values, sets, xlabel, d / f'layout-heatmap-{axis}.png')
        result['axes'][axis] = {'ids': ids, 'rows': {label: v for label, v in rows},
                                'terciles': tercile_means(ids, rows, values),
                                'tercileEdges': [values[ids[0]], values[ids[len(ids) // 3]],
                                                 values[ids[2 * len(ids) // 3]], values[ids[-1]]]}
        print(f'wrote {d / f"layout-heatmap-{axis}.png"}')
    (d / 'layout-heatmap.json').write_text(json.dumps(result, allow_nan=True))


if __name__ == '__main__':
    main()
