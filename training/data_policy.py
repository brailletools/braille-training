"""
Which images may train a model (AUDIT section I). Two kinds of model are trained here:

  study    (default) trains on the train splits only, so that every other set can still be
           scored.
  release  (--release) what the web editor ships. It also trains on the test sets that have
           already been looked at (RELEASE_SETS). Its scores on those sets mean nothing and
           are never reported.

A refit (--refit) of a study model also trains on Angelina's development pages, once nothing
is left to choose on them.

Neither kind may train on a held-out set, or on the development pages used to choose between
models (a refit excepted, for Angelina's). Both are recognized by file content, using the hashes in eval/splits.json, so a
renamed or copied file is still caught. A resized or re-encoded copy, or a second photograph
of the same page, is NOT caught.
"""

import hashlib
import json
from pathlib import Path

SPLITS = Path(__file__).resolve().parent.parent / 'eval' / 'splits.json'

# (source, split) pairs that a release model moves into training. braille_natural's test set
# is added only with a reviewed exclusion list, because some of it is diagrams (AUDIT B6).
RELEASE_SETS = {('angelina', 'test'), ('dsbi', 'test')}
NATURAL_TEST = ('braille_natural', 'test')


def read_exclusions(path):
    """File names, one per line, to leave out of braille_natural's test set. Blank lines and
    lines starting with # are ignored. An empty list says every image was reviewed and kept."""
    lines = (line.strip() for line in Path(path).read_text().splitlines())
    return {line for line in lines if line and not line.startswith('#')}


def assign_split(source, image, split, release=False, natural_exclude=None, refit=False):
    """The split an image is used in: its own, or 'train' for a release model's added sets.
    Returns None for an image to leave out altogether (excluded from braille_natural test)."""
    if refit and (source, split) == ('angelina', 'val'):
        return 'train'
    if not release:
        return split
    if (source, split) in RELEASE_SETS:
        return 'train'
    if (source, split) == NATURAL_TEST and natural_exclude is not None:
        return None if Path(image).name in natural_exclude else 'train'
    return split


def check_exclusions(natural_exclude, images):
    """A misspelt name in the exclusion list would silently train on that image."""
    unknown = (natural_exclude or set()) - {Path(i).name for i in images}
    if unknown:
        raise ValueError(f'not in braille_natural test: {", ".join(sorted(unknown))}')


def _hashes(splits_path, role):
    sets = json.loads(Path(splits_path).read_text())['sets']
    return {item['sha256']: item['id']
            for members in sets.values() for item in members if item['role'] == role}


def check_training_files(files, splits_path=SPLITS, refit=False):
    """`files` is [(path, split), ...]. Raises if a held-out image appears in any split, or a
    development image appears in 'train'. Also raises if the split list names no held-out or
    no development image, since the check would then pass without checking anything."""
    held_out, dev = _hashes(splits_path, 'held-out'), _hashes(splits_path, 'dev')
    if not held_out or not dev:
        raise ValueError(f'{splits_path} lists no held-out or no development images; '
                         'rebuild it with experiments/export_eval_manifest.py')
    problems = []
    for path, split in files:
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest in held_out:
            problems.append(f'{path} ({split}) is held out: {held_out[digest]}')
        elif split == 'train' and digest in dev \
                and not (refit and dev[digest].startswith('angelina-dev:')):
            problems.append(f'{path} (train) is a development image: {dev[digest]}')
    if problems:
        raise ValueError(f'{len(problems)} image(s) may not be used this way:\n  '
                         + '\n  '.join(problems[:20]))
