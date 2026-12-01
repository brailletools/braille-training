#!/usr/bin/env python3
"""
Lay detected cells out into lines and spaces with AngelinaReader's own code (the code/
submodule), so that its line forming can be compared with ours on the same cells.

  node bench/run_system.mjs ... --save-cells --out CELLS.json
  pixi run python systems/angelinareader/lines.py CELLS.json OUT.json
  pixi run python experiments/score_text.py OUT.json          # text sets

Their code is called, not copied or changed. Its repository states no licence: using it is
subject to the author's rights.

Only the geometry is used: braille_utils.postprocess.boxes_to_lines with a language that
leaves the cells as they are (their language rules rewrite characters and some spacing).
Isolated cells are dropped, as their reader does by default. Blank lines they mark between
paragraphs are not written. `liblouis` is only needed by a language not used here, so a
missing Python binding is replaced by an empty module.

Do NOT compare cell error rates against a reference laid out by our code: that favours ours.
Compare on text sets, or against line structure from the dataset itself.
"""

import argparse
import json
import sys
import types
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / 'experiments'))
from provenance import load_recorded, provenance  # noqa: E402

CODE = Path(__file__).resolve().parent / 'code'
GEOMETRY = 'geometry-only'


def load():
    """Their postprocess module, with the no-op language registered."""
    if not (CODE / 'braille_utils' / 'postprocess.py').exists():
        raise SystemExit(f'{CODE} is empty: git submodule update --init {CODE}')
    if str(CODE) not in sys.path:
        sys.path.append(str(CODE))
    try:
        import louis  # noqa: F401
    except ImportError:
        sys.modules['louis'] = types.ModuleType('louis')
    from braille_utils import postprocess
    postprocess.interpret_line_funcs[GEOMETRY] = lambda line, lang, mode=None: mode
    return postprocess


def braille_lines(cells, postprocess=None):
    """Unicode Braille, one line per line they form, from cells with cx, cy, w, h and bits
    (six characters, index i = dot i+1)."""
    if not cells:
        return ''
    postprocess = postprocess or load()
    boxes = [[c['cx'] - c['w'] / 2, c['cy'] - c['h'] / 2,
              c['cx'] + c['w'] / 2, c['cy'] + c['h'] / 2] for c in cells]
    labels = [sum(1 << i for i, b in enumerate(c['bits']) if b == '1') for c in cells]
    lines = postprocess.boxes_to_lines(boxes, labels, lang=GEOMETRY)
    return '\n'.join(''.join('⠀' * ch.spaces_before + chr(0x2800 + ch.label)
                             for ch in line.chars) for line in lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cells', help='results of bench/run_system.mjs --save-cells')
    ap.add_argument('out')
    args = ap.parse_args()
    data, source = load_recorded(args.cells)
    if any('cells' not in r for r in data['rows']):
        raise SystemExit('rows have no cells: rerun with --save-cells')
    record = provenance('systems/angelinareader/lines.py',
                        extra_repos={'AngelinaReader': CODE},
                        source={**source, 'provenance': data.get('provenance')})
    postprocess = load()
    rows = []
    for r in data['rows']:
        # drop scores that depended on our layout
        row = {k: v for k, v in r.items() if k not in ('cells', 'cellErrorRate')}
        row['braille'] = braille_lines(r['cells'], postprocess)
        rows.append(row)
    out = {**data, 'layout': 'angelinareader', 'provenance': record, 'rows': rows}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False))
    print(f'wrote {args.out}: {len(rows)} images')


if __name__ == '__main__':
    main()
