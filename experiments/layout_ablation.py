#!/usr/bin/env python3
"""
Layout ablation: the same detected cells arranged into lines and spaces three ways.

  (a) yolov8m   the YOLOv8m authors' grouping, systems/yolov8m-braille/code/src/convert.py
                (MIT), CALLED unchanged (parse_xywh_and_class, fed our cells as boxes). It
                inserts no spaces.
  (b) angelina  AngelinaReader's line forming, called through systems/angelinareader/lines.py
                (their code, run not copied; no licence stated). It drops isolated cells.
  (c) ours      brailleocr/js/src/lineLayout.js (bench/layout_ours.mjs): tilt-aware grouping
                and adaptive-pitch spacing.

Scored against
  1. the cell-level reference: our layout (c) of the LABELED cells. It is laid out by (c),
     so it FAVOURS (c); read it as "how far from our own layout", not as accuracy. Reported as
     CER and as CER with blank cells (U+2800) removed from both sides, which separates line
     ordering from word spacing.
  2. DSBI's own rows (dsbi-test, front side): the line each detected cell got against the row
     of the DSBI annotation it matches (adjusted Rand index, same-line pair precision/recall).
     Independent of every layout.
  3. BrailleBench text: each layout's output back-translated with liblouis exactly as
     score_text.py does (its functions are reused): text CER, WER and exact match.

SEEN and development sets only; refuses a cells file with the held-out set in it.

  node bench/run_system.mjs --system ours ... --save-cells --role seen --out CELLS_RESULTS.json
  python experiments/layout_ablation.py CELLS_RESULTS.json --manifest MANIFEST.json --out-dir DIR
"""
import argparse
import importlib.util
import json
import random
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAINING / 'training'))
from provenance import REPOS, file_record, load_recorded, provenance, provenance_of  # noqa: E402
from score_text import score  # noqa: E402

LAYOUTS = ('yolov8m', 'angelina', 'ours')
BLANK = '⠀'
HELD_OUT = {'braillebook'}
MATCH_OVER_PITCH = 0.375        # eval/metrics.js
YOLO_CONVERT = TRAINING / 'systems' / 'yolov8m-braille' / 'code' / 'src' / 'convert.py'
ANGELINA_LINES = TRAINING / 'systems' / 'angelinareader' / 'lines.py'


def bits_to_braille(bits):
    return chr(0x2800 + sum(1 << i for i, b in enumerate(bits) if b == '1'))


def lines_text(lines, cells):
    """Unicode Braille from lines of cell indices (no spaces added)."""
    return '\n'.join(''.join(bits_to_braille(cells[i]['bits']) for i in line) for line in lines)


# ---- (a) YOLOv8m authors' grouping, called ----------------------------------------------

def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Array:
    """What convert.py reads from a tensor: .numpy()."""
    def __init__(self, a):
        self.a = a

    def numpy(self):
        return self.a


def yolo_lines(cells, convert):
    """Lines of cell indices by convert.parse_xywh_and_class. The cells go in as boxes
    (centre, width, height); the confidence column carries the index so cells can be
    identified afterwards (convert.py does not use it)."""
    if not cells:
        return []
    xywh = np.array([[c['cx'], c['cy'], c['w'], c['h']] for c in cells], dtype=np.float64)
    boxes = types.SimpleNamespace(
        shape=(len(cells), 6), xywh=_Array(xywh),
        conf=_Array(np.arange(len(cells), dtype=np.float64)),
        cls=_Array(np.zeros(len(cells))))
    return [[int(i) for i in cluster[:, 4]] for cluster in convert.parse_xywh_and_class(boxes)]


# ---- (b) AngelinaReader's line forming, run through lines.py ------------------------------

def angelina_layout(cells, lines_module, postprocess):
    """(Unicode Braille with their spaces, line index per cell or None when they drop it).
    The string is lines.braille_lines; the cell identities come from the same call of their
    boxes_to_lines (a LineChar keeps the box object it was made from)."""
    if not cells:
        return '', []
    boxes = [[c['cx'] - c['w'] / 2, c['cy'] - c['h'] / 2,
              c['cx'] + c['w'] / 2, c['cy'] + c['h'] / 2] for c in cells]
    labels = [sum(1 << i for i, b in enumerate(c['bits']) if b == '1') for c in cells]
    lines = postprocess.boxes_to_lines(boxes, labels, lang=lines_module.GEOMETRY)
    where = {id(box): k for k, box in enumerate(boxes)}
    line_of = [None] * len(cells)
    for n, line in enumerate(lines):
        for ch in line.chars:
            line_of[where[id(ch.original_box)]] = n
    return lines_module.braille_lines(cells, postprocess), line_of


# ---- scoring helpers ------------------------------------------------------------------------

def lev(a, b):
    """Edit distance (Hyyro's bit-parallel form of Myers' algorithm); equals
    score_text.edit_distance, which is quadratic and slow on whole pages."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    m = len(a)
    mask = (1 << m) - 1
    peq = {}
    for i, c in enumerate(a):
        peq[c] = peq.get(c, 0) | (1 << i)
    vp, vn, dist, top = mask, 0, m, 1 << (m - 1)
    for c in b:
        eq = peq.get(c, 0)
        xv = eq | vn
        xh = (((eq & vp) + vp) ^ vp) | eq
        hp = vn | (~(xh | vp) & mask)
        hn = vp & xh
        if hp & top:
            dist += 1
        elif hn & top:
            dist -= 1
        hp = ((hp << 1) | 1) & mask
        hn = (hn << 1) & mask
        vp = hn | (~(xv | hp) & mask)
        vn = hp & xv
    return dist


def strip_blank(text):
    return text.replace(BLANK, '')


def cer(ref, hyp):
    return lev(ref, hyp) / len(ref) if ref else None


def mean_ci(values, resamples=2000, seed=1):
    """Mean and a 95% bootstrap interval over images (as compare_results.interval)."""
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return [sum(values) / n, means[int(0.025 * resamples)], means[int(0.975 * resamples)]]


def ratio_ci(pairs, resamples=2000, seed=1):
    """Pooled ratio sum(x)/sum(y) over (x, y) pairs, with a bootstrap over the pairs."""
    if not pairs:
        return None
    rng = random.Random(seed)
    n = len(pairs)
    ratios = []
    for _ in range(resamples):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        den = sum(y for _, y in sample)
        ratios.append(sum(x for x, _ in sample) / den if den else 0.0)
    ratios.sort()
    den = sum(y for _, y in pairs)
    return [sum(x for x, _ in pairs) / den, ratios[int(0.025 * resamples)],
            ratios[int(0.975 * resamples)]]


def contingency(truth, pred):
    table = {}
    for t, p in zip(truth, pred):
        table[(t, p)] = table.get((t, p), 0) + 1
    return table


def _pairs(n):
    return n * (n - 1) / 2


def line_agreement(truth, pred):
    """How a grouping of cells into lines (`pred`) agrees with another (`truth`): adjusted
    Rand index and the precision and recall of 'these two cells share a line' over cell pairs.
    Lines are only compared as groups; ARI of identical groupings is 1."""
    n = len(truth)
    table = contingency(truth, pred)
    both = sum(_pairs(v) for v in table.values())
    rows = {}
    cols = {}
    for (t, p), v in table.items():
        rows[t] = rows.get(t, 0) + v
        cols[p] = cols.get(p, 0) + v
    same_truth = sum(_pairs(v) for v in rows.values())
    same_pred = sum(_pairs(v) for v in cols.values())
    total = _pairs(n)
    expected = same_truth * same_pred / total if total else 0.0
    top = (same_truth + same_pred) / 2
    ari = 1.0 if top == expected else (both - expected) / (top - expected)
    return {'ari': ari,
            'precision': both / same_pred if same_pred else 1.0,
            'recall': both / same_truth if same_truth else 1.0,
            'pairs': total, 'rows': len(rows), 'lines': len(cols)}


# ---- DSBI rows ---------------------------------------------------------------------------------

def dsbi_rows(txt_path):
    """(row, col) of each cell of a DSBI annotation file in the order dsbi_data.load_txt gives
    them (it skips short and malformed lines the same way), and the column pitch in the image's
    own pixels."""
    lines = Path(txt_path).read_text().splitlines()
    vpos = list(map(int, lines[1].split()))
    hpos = list(map(int, lines[2].split()))
    out = []
    for line in lines[3:]:
        parts = line.split()
        if len(parts) < 8:
            continue
        row, col = int(parts[0]), int(parts[1])
        if 2 * (col - 1) + 1 >= len(vpos) or 3 * (row - 1) + 2 >= len(hpos):
            continue
        out.append((row, col))
    lefts = vpos[0::2]
    return out, float(np.median(np.diff(lefts))) if len(lefts) > 1 else None


def match_to_truth(cells, truth, radius):
    """{cell index: truth index}, one to one, nearest pairs first within `radius` pixels
    (the way eval/metrics.js matchCells pairs them)."""
    if not cells or not truth:
        return {}
    p = np.array([[c['cx'], c['cy']] for c in cells])
    t = np.array([[c['cx'], c['cy']] for c in truth])
    d = np.hypot(p[:, None, 0] - t[None, :, 0], p[:, None, 1] - t[None, :, 1])
    ii, jj = np.where(d < radius)
    order = np.argsort(d[ii, jj], kind='stable')
    used_p, used_t, out = set(), set(), {}
    for k in order:
        i, j = int(ii[k]), int(jj[k])
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        out[i] = j
    return out


def dsbi_page(item, cells, line_of, data_root):
    """Per layout, the agreement with the DSBI rows on the cells that matched a labeled cell
    and that every layout assigned to a line. None if the page cannot be scored."""
    txt = (data_root / item['image']).with_suffix('.txt')
    rows, pitch = dsbi_rows(txt)
    truth = item['cells']
    if len(rows) != len(truth) or not pitch:
        return None
    match = match_to_truth(cells, truth, MATCH_OVER_PITCH * pitch)
    keep = [i for i in sorted(match) if all(line_of[name][i] is not None for name in LAYOUTS)]
    if len(keep) < 2:
        return None
    gt = [rows[match[i]][0] for i in keep]
    out = {'cells': len(keep), 'matched': len(match)}
    for name in LAYOUTS:
        out[name] = line_agreement(gt, [line_of[name][i] for i in keep])
    return out


# ---- running -------------------------------------------------------------------------------------

def lay_out(rows, ours):
    """{id: {layout: {'braille', 'lineOf'}}} for every image with cells."""
    convert = load_module(YOLO_CONVERT, 'yolo_convert')
    lines_module = load_module(ANGELINA_LINES, 'angelina_lines')
    postprocess = lines_module.load()
    out = {}
    for r in rows:
        cells = r.get('cells')
        if cells is None:
            continue
        yl = yolo_lines(cells, convert)
        y_of = [None] * len(cells)
        for n, line in enumerate(yl):
            for i in line:
                y_of[i] = n
        a_text, a_of = angelina_layout(cells, lines_module, postprocess)
        o = ours[r['id']]
        out[r['id']] = {
            'yolov8m': {'braille': lines_text(yl, cells), 'lineOf': y_of},
            'angelina': {'braille': a_text, 'lineOf': a_of},
            'ours': {'braille': o['braille'], 'lineOf': o['lineOf']}}
    return out


def cell_level(rows, laid, ours):
    """Per image CER against the cell-level reference, with and without blank cells."""
    out = {name: [] for name in LAYOUTS}
    for r in rows:
        ref = (ours.get(r['id']) or {}).get('reference')
        if not ref:
            continue
        for name in LAYOUTS:
            hyp = laid[r['id']][name]['braille']
            ref0, hyp0 = strip_blank(ref), strip_blank(hyp)
            out[name].append({'id': r['id'], 'set': r['set'],
                              'cer': lev(ref, hyp) / len(ref),
                              'cerNoSpaces': lev(ref0, hyp0) / len(ref0) if ref0 else None,
                              'dist': lev(ref, hyp), 'refLen': len(ref),
                              'dist0': lev(ref0, hyp0), 'refLen0': len(ref0)})
    return out


def text_level(rows, laid, lou):
    out = {}
    for name in LAYOUTS:
        text_rows = [{'id': r['id'], 'set': r['set'], 'grade': r['grade'],
                      'reference': r['reference'], 'braille': laid[r['id']][name]['braille']}
                     for r in rows if 'reference' in r and r['id'] in laid]
        out[name] = score(text_rows, lou)
    return out


def summarize_cell_level(per_layout):
    sets = sorted({r['set'] for r in per_layout['ours']}) + ['all']
    out = {}
    for s in sets:
        entry = {}
        for name in LAYOUTS:
            rs = [r for r in per_layout[name] if s == 'all' or r['set'] == s]
            entry[name] = {
                'images': len(rs),
                'cer': mean_ci([r['cer'] for r in rs]),
                'cerNoSpaces': mean_ci([r['cerNoSpaces'] for r in rs
                                        if r['cerNoSpaces'] is not None])}
        out[s] = entry
    return out


def summarize_text(scored):
    out = {}
    for grade in (1, 2):
        entry = {}
        for name in LAYOUTS:
            rs = [r for r in scored[name] if r['grade'] == grade]
            entry[name] = {
                'images': len(rs),
                'cer': ratio_ci([(r['chars'], r['ref_chars']) for r in rs]),
                'wer': ratio_ci([(r['words'], r['ref_words']) for r in rs]),
                'exact': mean_ci([float(r['exact']) for r in rs]),
                'normExact': mean_ci([float(r['norm_exact']) for r in rs])}
        out[f'grade {grade}'] = entry
    return out


def summarize_dsbi(pages):
    out = {'pages': len(pages), 'cells': sum(p['cells'] for p in pages)}
    for name in LAYOUTS:
        ps = [p[name] for p in pages]
        out[name] = {
            'ari': mean_ci([p['ari'] for p in ps]),
            'pairPrecision': mean_ci([p['precision'] for p in ps]),
            'pairRecall': mean_ci([p['recall'] for p in ps]),
            'pagesPerfect': sum(1 for p in ps if p['ari'] == 1.0),
            'sameLineCountAsRows': sum(1 for p in ps if p['lines'] == p['rows']),
            'meanLines': sum(p['lines'] for p in ps) / len(ps),
            'meanRows': sum(p['rows'] for p in ps) / len(ps)}
    return out


def pct(ci, digits=1):
    if ci is None:
        return 'n/a'
    return f'{100 * ci[0]:.{digits}f} [{100 * ci[1]:.{digits}f}, {100 * ci[2]:.{digits}f}]'


def num(ci):
    return 'n/a' if ci is None else f'{ci[0]:.3f} [{ci[1]:.3f}, {ci[2]:.3f}]'


def summary_markdown(res):
    names = {'yolov8m': '(a) YOLOv8m', 'angelina': '(b) AngelinaReader', 'ours': '(c) ours'}
    md = ['# Layout ablation: study-191 cells, three layouts', '',
          'Cells: the shipped reader with study-191 models (`--tiling scaled`), SEEN sets only; '
          'the held-out set was not read. The detected and classified cells are IDENTICAL for '
          'all three layouts; only the arrangement into lines and spaces differs.', '',
          '- (a) the YOLOv8m authors\' `convert.py` (MIT) is CALLED unchanged '
          '(`parse_xywh_and_class`); it inserts no spaces.',
          '- (b) AngelinaReader `boxes_to_lines`, run through `systems/angelinareader/lines.py` '
          '(their code is run, not copied; no licence stated). It drops isolated cells.',
          '- (c) ours: `brailleocr/js/src/lineLayout.js` `layoutCellsIntoLines`.',
          '- Intervals are 95% bootstrap over images (pages for DSBI).', '']
    md += ['## 1. Cell-level reference (favours (c))', '',
           '**WARNING: this reference is our own layout (c) of the labeled cells, so it favours '
           '(c): a distance of 0 for (c) means only that it reproduces itself on perfect cells.** '
           'It measures distance from our layout, not accuracy. `CER (no spaces)` removes blank '
           'cells (U+2800) from both sides: it separates line grouping/ordering from word '
           'spacing (newlines are kept). Mean per-image CER in %, lower is better.', '',
           '| set | images | ' + ' | '.join(f'{names[n]} CER | {names[n]} CER (no spaces)'
                                           for n in LAYOUTS) + ' |',
           '|---|---|' + '---|---|' * len(LAYOUTS)]
    for s, entry in res['cellLevel'].items():
        md.append(f'| {s} | {entry["ours"]["images"]} | ' + ' | '.join(
            f'{pct(entry[n]["cer"])} | {pct(entry[n]["cerNoSpaces"])}' for n in LAYOUTS) + ' |')
    d = res['dsbi']
    md += ['', '## 2. Independent reference: DSBI rows (dsbi-test, front side)', '',
           f'{d["pages"]} pages, {d["cells"]} cells. Each detected cell that matches a labeled '
           'cell (center within 0.375 pitch, one to one) takes that cell\'s DSBI row; the '
           'agreement between the layout\'s line of each cell and the DSBI row is scored on the '
           'cells every layout assigned to a line (so (b) dropping isolated cells does not '
           'change the cell set). Independent of any layout, but it sees only line grouping, not '
           'spaces. ARI = adjusted Rand index (1 = identical grouping); pair precision/recall = '
           'of cell pairs sharing a line. Mean per page.', '',
           '| layout | ARI | same-line pair precision | same-line pair recall | pages with '
           'ARI = 1 | pages with as many lines as rows | mean lines / rows |',
           '|---|---|---|---|---|---|---|']
    for n in LAYOUTS:
        e = d[n]
        md.append(f'| {names[n]} | {num(e["ari"])} | {num(e["pairPrecision"])} | '
                  f'{num(e["pairRecall"])} | {e["pagesPerfect"]} / {d["pages"]} | '
                  f'{e["sameLineCountAsRows"]} / {d["pages"]} | '
                  f'{e["meanLines"]:.1f} / {e["meanRows"]:.1f} |')
    md += ['', '## 3. Independent reference: BrailleBench text (liblouis back-translation)', '',
           'Each layout\'s Unicode Braille back-translated line by line with liblouis '
           '(en-ueb-g1 / en-ueb-g2) exactly as `experiments/score_text.py` does, scored against '
           'the transcription. CER/WER pooled over images (%), exact match = identical text. '
           'Spacing matters here: (a) inserts no spaces, so words run together.', '',
           '| grade | images | layout | CER | WER | exact | normalized exact |',
           '|---|---|---|---|---|---|---|']
    for grade, entry in res['text'].items():
        for n in LAYOUTS:
            e = entry[n]
            md.append(f'| {grade} | {e["images"]} | {names[n]} | {pct(e["cer"])} | '
                      f'{pct(e["wer"])} | {pct(e["exact"])} | {pct(e["normExact"])} |')
    md += ['', '## Caveats', '',
           '- The cell-level reference is laid out by (c) and favours it (section 1).',
           '- Section 1 excludes BrailleBench (no cell labels) and braille-natural-test '
           '(boxes only).',
           '- (b) drops isolated cells (their default); that costs it characters in sections 1 '
           'and 3 but not in section 2 (common cells).',
           '- DSBI rows are the dataset\'s own annotation grid, deskewed; DSBI pages are '
           'seen (trained on) for the detector, but all three layouts get the same cells. '
           'Pages whose label count does not match the annotation file are skipped: '
           f'{res["dsbiSkipped"]}.',
           '- DSBI pages are deskewed with regular grids, so all three layouts group lines '
           'perfectly (ARI 1.000 on every page when this was run): this reference may not '
           'separate the layouts; the differences are in spacing (section 3) and on tilted or '
           'irregular pages (section 1, which favours (c)).',
           '- Seen sets: these numbers say nothing about generalization of the models, only '
           'about the layouts on identical cells.',
           '- No timings are claimed.']
    return '\n'.join(md) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cells', help='bench/run_system.mjs --save-cells results (seen sets)')
    ap.add_argument('--manifest', required=True, help='the manifest those cells were read from')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    data, source = load_recorded(args.cells)
    rows = data['rows']
    if any(r['set'] in HELD_OUT for r in rows):
        raise SystemExit('the cells file holds a held-out set: not for ablations on layout')
    if any('cells' not in r for r in rows if r['set'] != 'not-braille'):
        raise SystemExit('rows have no cells: rerun with --save-cells')
    manifest, manifest_record = load_recorded(args.manifest)
    items = {i['id']: i for i in manifest['items']}
    data_root = REPOS / manifest['data_root']
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    record = provenance(
        'experiments/layout_ablation.py',
        extra_repos={'AngelinaReader': TRAINING / 'systems' / 'angelinareader' / 'code'},
        options={'layouts': list(LAYOUTS), 'matchOverPitch': MATCH_OVER_PITCH},
        inputs={'manifest': manifest_record, 'convert.py': file_record(YOLO_CONVERT),
                'layout_ours.mjs': file_record(TRAINING / 'bench' / 'layout_ours.mjs')},
        packages=('liblouis-env',),
        source={**source, 'provenance': provenance_of(data)})

    ours_path = out_dir / 'layout-ours.json'
    subprocess.run(['node', str(TRAINING / 'bench' / 'layout_ours.mjs'), '--cells', args.cells,
                    '--manifest', args.manifest, '--out', str(ours_path)], check=True)
    ours = json.loads(ours_path.read_text())
    laid = lay_out(rows, ours)

    per_layout = cell_level(rows, laid, ours)
    pages, skipped = [], 0
    for r in rows:
        if r['set'] != 'dsbi-test' or r['id'] not in laid:
            continue
        page = dsbi_page(items[r['id']], r['cells'], {n: laid[r['id']][n]['lineOf']
                                                       for n in LAYOUTS}, data_root)
        if page is None:
            skipped += 1
        else:
            pages.append({'id': r['id'], **page})

    from liblouis_env import get_lou_translate
    scored = text_level(rows, laid, get_lou_translate())

    res = {'provenance': record,
           'warning': 'the cell-level reference is laid out by layout (c) (ours) and favours it',
           'cellLevel': summarize_cell_level(per_layout),
           'dsbi': summarize_dsbi(pages), 'dsbiSkipped': skipped,
           'text': summarize_text(scored),
           'perImage': {'cellLevel': per_layout, 'dsbi': pages,
                        'text': {n: [{k: r[k] for k in ('id', 'grade', 'predicted', 'exact',
                                                        'chars', 'ref_chars', 'words',
                                                        'ref_words')} for r in scored[n]]
                                 for n in LAYOUTS}}}
    (out_dir / 'layout-ablation.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (out_dir / 'SUMMARY.md').write_text(summary_markdown(res))
    print((out_dir / 'SUMMARY.md').read_text())


if __name__ == '__main__':
    main()
