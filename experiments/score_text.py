#!/usr/bin/env python3
"""
Score a text set (BrailleBench) from a eval/run.mjs results file.

The runner keeps the Unicode Braille the reader produced for each image. This script
back-translates it with liblouis (Grade 1 images with en-ueb-g1, Grade 2 with en-ueb-g2,
as the images are labeled) and compares it with the reference transcription using the
benchmark's own definitions (run-evals/ocr_eval.py in the BrailleBench repo):

  CER, WER   edit distance / reference length, pooled over the images of a grade
  exact      the whole transcription is identical
  normalized exact: after NFKC, lowercasing and whitespace collapsing

Intervals resample images. Comparable with the BrailleBench paper's Table 1 for the same
grade, with two differences to keep in mind: we translate with liblouis here, and our reader
is a Braille reader (cells, then translation), not a model that outputs text directly.

A row with `predicted_text` (a system that writes text, such as systems/brailleqwen) is
scored as it is, without translation.

--out writes {..., "provenance": ..., "rows": [...]}: how this scoring was done, with the
provenance of the results file it scored in provenance.source (null if that file has none).
Before 2026-11-30 it wrote the bare list of rows.

Usage:
  python experiments/score_text.py /tmp/eval-braillebench.json [--out rows.json]
"""
import argparse
import json
import os
import random
import re
import statistics
import subprocess
import unicodedata
from pathlib import Path

from provenance import file_record, load_recorded, provenance, provenance_of, rows_of

TABLES = {1: 'en-ueb-g1.ctb', 2: 'en-ueb-g2.ctb'}


def normalize(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(text or '')).lower()).strip()


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def translate(braille, table, lou):
    """Unicode Braille (lines separated by newlines) -> English, line by line."""
    out = []
    for line in braille.split('\n'):
        line = line.replace('⠀', ' ').strip()
        if not line:
            continue
        proc = subprocess.run([lou, '-b', table], input=line, capture_output=True, text=True, timeout=20)
        if proc.returncode != 0:    # an empty translation would be scored as a misreading
            raise RuntimeError(f'{lou} -b {table} failed with status {proc.returncode} on {line!r}: '
                               f'{proc.stderr.strip()}')
        out.append(proc.stdout.strip())
    return ' '.join(out).strip()


def bootstrap(values, resamples=2000, seed=1):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return sum(values) / n, means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def score(rows, lou):
    scored = []
    for r in rows:
        if 'predicted_text' in r:        # a system that writes text itself
            pred = r['predicted_text']
        elif 'braille' in r:
            pred = translate(r['braille'], TABLES[r['grade']], lou)
        else:
            continue
        ref = r['reference']
        scored.append({**r, 'predicted': pred,
                       'exact': pred == ref,
                       'norm_exact': normalize(pred) == normalize(ref),
                       'chars': edit_distance(ref, pred), 'ref_chars': max(1, len(ref)),
                       'words': edit_distance(ref.split(), pred.split()),
                       'ref_words': max(1, len(ref.split()))})
    return scored


def report(scored):
    lines = []
    for grade in sorted({r['grade'] for r in scored}):
        rs = [r for r in scored if r['grade'] == grade]
        n = len(rs)
        em = bootstrap([float(r['exact']) for r in rs])
        nem = bootstrap([float(r['norm_exact']) for r in rs])
        cer = sum(r['chars'] for r in rs) / sum(r['ref_chars'] for r in rs)
        wer = sum(r['words'] for r in rs) / sum(r['ref_words'] for r in rs)
        none = sum(1 for r in rs if r['predicted'] == '')
        lines.append(f'Grade {grade}: {n} images')
        lines.append(f'  CER {cer:.3f}   WER {wer:.3f}   (pooled; lower is better)')
        lines.append(f'  exact match      {100 * em[0]:.1f}% [{100 * em[1]:.1f}, {100 * em[2]:.1f}]')
        lines.append(f'  normalized exact {100 * nem[0]:.1f}% [{100 * nem[1]:.1f}, {100 * nem[2]:.1f}]')
        lines.append(f'  images with no output: {none}; median image time {statistics.median(r["seconds"] for r in rs):.1f} s')
    return '\n'.join(lines)


def table_files(tables, lou):
    """{name: sha256} of the liblouis tables used and the tables they include, looked up in
    LOUIS_TABLEPATH and beside the lou_translate program; a table not found there is None."""
    program = Path(lou).resolve()
    folders = [Path(p) for p in os.environ.get('LOUIS_TABLEPATH', '').split(',') if p]
    folders += [program.parent.parent / 'share' / 'liblouis' / 'tables',
                program.parent / 'tables', program.parent.parent / 'tables']
    out = {}
    pending = list(tables)
    while pending:
        name = pending.pop()
        if name in out:
            continue
        found = next((f / name for f in folders if (f / name).is_file()), None)
        out[name] = file_record(found)['sha256'] if found else None
        if found:
            text = found.read_text(encoding='utf-8', errors='replace')
            pending += re.findall(r'^\s*include\s+(\S+)', text, re.MULTILINE)
    return dict(sorted(out.items()))


def liblouis_version(lou):
    """The first line of lou_translate --version, or None."""
    try:
        proc = subprocess.run([str(lou), '--version'], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = proc.stdout.strip().splitlines()
    return lines[0] if proc.returncode == 0 and lines else None


def scoring_record(data, source, lou):
    """The provenance of this scoring. `source` is the record of the file that held `data`."""
    # a system that writes text itself needs no table
    tables = {TABLES[r['grade']] for r in rows_of(data)
              if 'braille' in r and 'predicted_text' not in r}
    return provenance(
        'experiments/score_text.py',
        options={'tables': sorted(tables)},
        packages=('liblouis-env',),
        versions={'lou_translate': liblouis_version(lou),
                  'liblouisTables': table_files(tables, lou)} if tables else None,
        source={**source, 'provenance': provenance_of(data)})


def output(data, record, scored):
    """What --out writes: the scored file's other fields, this provenance and the rows."""
    meta = {} if isinstance(data, list) else data
    return {**meta, 'provenance': record, 'rows': scored}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('results')
    ap.add_argument('--out', help='write per-image predictions here')
    args = ap.parse_args()

    from liblouis_env import get_lou_translate
    data, source = load_recorded(args.results)
    lou = get_lou_translate()
    record = scoring_record(data, source, lou)
    scored = score(rows_of(data), lou)
    if not scored:
        raise SystemExit('no text rows in that results file (run eval/run.mjs --sets braillebench)')
    print(report(scored))
    if args.out:
        Path(args.out).write_text(json.dumps(output(data, record, scored), indent=1,
                                             ensure_ascii=False))
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
