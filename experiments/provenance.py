"""
What a results file must record to say how it was made: the commits of this repository and of
the reader, whether their code had uncommitted changes (and a hash of them), hashes of the
model files and inputs, library versions and the date. eval/provenance.js is the same for the
JavaScript runners; the two must hash a tree identically (tests/test_provenance.py).

A results file made from another one (text scoring, another layout) carries the earlier file's
provenance in `source`. It is null for a file that recorded none: nothing is filled in later.

Nothing here may put a local absolute path into a results file: see short_path.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PROVENANCE_VERSION = 1

REPOS = Path(__file__).resolve().parents[2]       # the folder holding the repositories

# The code that can change a result, per repository (git pathspecs). As in eval/provenance.js.
CODE_PATHS = {
    'braille-training': ['bench', 'eval', 'experiments', 'systems', 'training', 'package.json',
                         'package-lock.json', 'pixi.toml', 'pixi.lock',
                         ':(exclude)eval/splits.json', ':(exclude,glob)**/*.md'],
    'brailleocr': ['js/src', 'js/package.json', 'js/package-lock.json', '*.py', 'dataset.version',
                   'liblouis-env.version', 'pixi.toml', 'pixi.lock'],
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def short_path(path, root=REPOS):
    """A path as it may be recorded: relative to the repositories' folder, or else the name."""
    resolved = Path(os.path.abspath(path))
    if resolved.is_relative_to(root):
        return resolved.relative_to(root).as_posix()
    return resolved.name


def file_record(path):
    return {'file': short_path(path), 'sha256': sha256_file(path)}


def load_recorded(path):
    """A JSON file read once, with its record: what is hashed is exactly what gets used."""
    data = Path(path).read_bytes()
    return json.loads(data), {'file': short_path(path), 'sha256': hashlib.sha256(data).hexdigest()}


def read_listed(path, item):
    """An image's bytes, if they are the ones the manifest lists: a changed or swapped file
    fails."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != item['sha256']:
        raise ValueError(f'{item["image"]}: content does not match the manifest\'s SHA-256')
    return data


def rows_of(data):
    """The rows of a results file: a bare list (old score_text.py output) or a dict."""
    return data if isinstance(data, list) else data['rows']


def provenance_of(data):
    """A results file's provenance, or None for one that recorded none."""
    return None if isinstance(data, list) else data.get('provenance')


def repo_state(directory, paths):
    """{commit, dirty, codeDirty, codeDiffSha256} of a checkout. `dirty` covers the whole
    tree, `codeDirty` and the hash only `paths`: the hash is over the diff of tracked files
    against HEAD and the names and contents of untracked ones, and is None when there is
    neither. Every value is None if `directory` is not the top of a git checkout."""
    unknown = {'commit': None, 'dirty': None, 'codeDirty': None, 'codeDiffSha256': None}
    env = {k: v for k, v in os.environ.items() if k not in ('GIT_DIR', 'GIT_WORK_TREE')}

    def git(*args):
        command = ['git', '--no-optional-locks', '-C', str(directory),
                   '-c', 'core.quotepath=false', *args]
        return subprocess.run(command, check=True, capture_output=True, env=env).stdout

    try:
        top = git('rev-parse', '--show-toplevel').decode().strip()
        if os.path.realpath(top) != os.path.realpath(directory):
            return unknown
        commit = git('rev-parse', 'HEAD').decode().strip()
        dirty = bool(git('status', '--porcelain', '--untracked-files=normal'))
        diff = git('diff', '--binary', '--full-index', '--no-ext-diff', '--no-textconv',
                   '--no-color', '--no-renames', '--diff-algorithm=myers', '--unified=3',
                   '--inter-hunk-context=0', '--src-prefix=a/', '--dst-prefix=b/',
                   '--submodule=short', '--ignore-submodules=none', 'HEAD', '--', *paths)
        listed = git('ls-files', '-z', '--others', '--exclude-standard', '--', *paths)
        untracked = [name for name in listed.split(b'\0') if name]
    except (OSError, subprocess.CalledProcessError):
        return unknown
    code_dirty = bool(diff or untracked)
    code_hash = None
    if code_dirty:
        digest = hashlib.sha256(diff)
        for name in untracked:
            path = Path(directory) / os.fsdecode(name)
            content = sha256_file(path) if path.is_file() else 'not-a-file'
            digest.update(name + b'\0' + content.encode() + b'\n')
        code_hash = digest.hexdigest()
    return {'commit': commit, 'dirty': dirty, 'codeDirty': code_dirty, 'codeDiffSha256': code_hash}


def package_versions(names):
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def provenance(script, *, models=None, inputs=None, options=None, packages=(), versions=None,
               source=None, extra_repos=None, repos=REPOS):
    """The provenance block of a run. Call it when the run starts, as the code is loaded then.
    `source` is {file, sha256, provenance} of the results file this one is made from.
    `extra_repos` maps a name to another checkout whose code the run uses."""
    states = {name: repo_state(repos / name, paths) for name, paths in CODE_PATHS.items()}
    for name, directory in (extra_repos or {}).items():
        states[name] = repo_state(directory, ['.'])
    for name, state in states.items():
        if state['commit'] is None:
            print(f'warning: no git commit found for {name}; the results will not say which '
                  'code made them', file=sys.stderr)
    out = {'version': PROVENANCE_VERSION,
           'date': datetime.now(timezone.utc).isoformat(timespec='milliseconds')
           .replace('+00:00', 'Z'),
           'script': script,
           'repos': states,
           'models': models,
           'inputs': inputs,
           'options': options,
           'versions': {'python': platform.python_version(),
                        'platform': f'{sys.platform}-{platform.machine()}',
                        **package_versions(packages), **(versions or {})}}
    if source is not None:
        out['source'] = source
    return {k: v for k, v in out.items() if v is not None}


def describe(data):
    """One line saying which code and models made a results file."""
    record = provenance_of(data)
    if not record:
        return 'provenance not recorded'
    parts = []
    # a file made from another one: report the run that read the images
    while record.get('source') and record['source'].get('provenance'):
        record = record['source']['provenance']
    if 'source' in record:
        parts.append('source provenance not recorded; last step:')
    parts.append(f'{record.get("script")} {record.get("date")}')
    for name, state in record.get('repos', {}).items():
        commit = (state.get('commit') or 'unknown')[:12]
        changed = f' +diff {state["codeDiffSha256"][:12]}' if state.get('codeDiffSha256') else ''
        parts.append(f'{name} {commit}{changed}')
    for name, model in (record.get('models') or {}).items():
        if isinstance(model, dict) and model.get('sha256'):
            parts.append(f'{name} {model["sha256"][:12]}')
    return ', '.join(parts)
