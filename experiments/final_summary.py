#!/usr/bin/env python3
"""
What a published held-out text result cannot say after publish_results.py has removed the
transcriptions: how many images got no output. Read from the full score_text.py files (they
keep `predicted`) and written, with the hash of each file read, for braille-research/paper.

  python experiments/final_summary.py OUT.json ours-scaled=retrain/15c2/final/ours-scaled.text.json ...
"""
import json
import sys
from pathlib import Path

from provenance import load_recorded, provenance, rows_of


def summarize(rows):
    return {'images': len(rows), 'noOutput': sum(1 for r in rows if r['predicted'] == '')}


def main():
    if len(sys.argv) < 3 or any('=' not in a for a in sys.argv[2:]):
        raise SystemExit(__doc__)
    systems, sources = {}, {}
    for arg in sys.argv[2:]:
        name, path = arg.split('=', 1)
        data, record = load_recorded(path)
        systems[name] = summarize(rows_of(data))
        sources[name] = record
    out = {'provenance': provenance('experiments/final_summary.py', source=sources),
           'systems': systems}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + '\n')
    print(f'wrote {sys.argv[1]}')


if __name__ == '__main__':
    main()
