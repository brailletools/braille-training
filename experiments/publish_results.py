#!/usr/bin/env python3
"""
Copy a results file into a notes repository (ours is the private braille-research) in a form that is safe to commit.

Removes what must not be published: transcriptions from third-party datasets whose licence
does not allow redistribution (BrailleBench declares none), the Braille we read from their
images (which amounts to the same text), and local file paths. Numbers, image ids and
provenance (commits, hashes, versions, date) stay, so every score can still be compared per
image and traced to what made it. Keep the full file locally: score_text.py needs the removed
fields to rescore.

Usage:
  python experiments/publish_results.py FULL.json ../braille-research/results/NAME.json
"""
import json
import re
import sys
from pathlib import Path

REMOVE = ('reference', 'braille', 'predicted_text', 'text')
# Folders beside each other in the shared checkout: a path is safe to publish from here on.
SHARED = ('braille-training', 'brailleocr', 'dataset', 'external', 'retrain', 'webeditor')
LOCAL = re.compile(r'^(/|~|\\|[A-Za-z]:[\\/]|\.\.[\\/]|file:)')


def without_local_path(value):
    """`value` with every string that is a path on this computer (absolute, or leading out of
    the shared folder) cut to what follows the shared folder, or to the file name."""
    if isinstance(value, dict):
        return {k: without_local_path(v) for k, v in value.items()}
    if isinstance(value, list):
        return [without_local_path(v) for v in value]
    if not isinstance(value, str) or not LOCAL.match(value):
        return value
    parts = [p for p in re.split(r'[\\/]', value) if p not in ('', '.', '..', '~')]
    start = next((i for i, p in enumerate(parts) if p in SHARED), len(parts) - 1)
    return '/'.join(parts[start:])


def publishable(data):
    def clean(row):
        row = {k: v for k, v in row.items() if k not in REMOVE}
        # score_text.py stores its translation as `predicted` (a string); run.mjs uses the
        # same key for the number of detected cells, which stays.
        if isinstance(row.get('predicted'), str):
            del row['predicted']
        return row

    if isinstance(data, list):                      # older score_text.py --out
        return [clean(r) for r in data]
    meta = {k: v for k, v in data.items() if k != 'rows'}
    return {**without_local_path(meta), 'rows': [clean(r) for r in data['rows']]}


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    source, dest = Path(sys.argv[1]), Path(sys.argv[2])
    dest.write_text(json.dumps(publishable(json.loads(source.read_text()))) + '\n')
    print(f'wrote {dest}')


if __name__ == '__main__':
    main()
