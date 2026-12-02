"""
What results files record about how they were made (experiments/provenance.py), and that
publishing and the scripts that read results keep it, and still read files that have none.
Synthetic inputs and temporary git checkouts; no models.
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import compare_results
import provenance
import publish_results
import score_text

ROOT = Path(__file__).resolve().parent.parent
HELLO = '2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824'
ROW = {'id': 'a', 'set': 's', 'grade': 1, 'predicted_text': 'x', 'reference': 'x',
       'seconds': 1.0}
READING = {'version': 1, 'date': '2026-01-01T00:00:00.000Z', 'script': 'eval/run.mjs',
           'repos': {'brailleocr': {'commit': 'c' * 40, 'dirty': True, 'codeDirty': True,
                                    'codeDiffSha256': 'd' * 64}},
           'models': {'detector': {'file': 'dataset/models/cell_detector.onnx',
                                   'sha256': 'e' * 64}},
           'inputs': {'manifest': {'file': 'cells.json', 'sha256': 'f' * 64}}}


def checkout(directory):
    def git(*args):
        subprocess.run(['git', '-C', str(directory), '-c', 'user.name=t',
                        '-c', 'user.email=t@example.invalid', '-c', 'commit.gpgsign=false',
                        *args], check=True, capture_output=True)

    (directory / 'src').mkdir(parents=True)
    (directory / 'src' / 'a.py').write_text('one\n')
    (directory / 'notes.md').write_text('notes\n')
    git('init', '-q', '--template=')
    git('add', '.')
    git('commit', '-q', '-m', 'first')


def change(directory):
    (directory / 'src' / 'a.py').write_text('two\n')
    (directory / 'src' / 'new file.py').write_text('new\n')
    (directory / 'src' / 'é.py').write_text('accent\n')
    (directory / 'src' / 'link.py').symlink_to('missing')


def test_the_state_of_a_checkout_tells_changed_code_from_other_changes(tmp_path):
    checkout(tmp_path)
    clean = provenance.repo_state(tmp_path, ['src'])
    assert len(clean['commit']) == 40
    assert (clean['dirty'], clean['codeDirty'], clean['codeDiffSha256']) == (False, False, None)
    (tmp_path / 'notes.md').write_text('changed\n')
    notes = provenance.repo_state(tmp_path, ['src'])
    assert (notes['dirty'], notes['codeDirty'], notes['codeDiffSha256']) == (True, False, None)
    change(tmp_path)
    changed = provenance.repo_state(tmp_path, ['src'])
    assert changed['codeDirty'] and len(changed['codeDiffSha256']) == 64
    (tmp_path / 'src' / 'new file.py').write_text('other\n')
    assert provenance.repo_state(tmp_path, ['src'])['codeDiffSha256'] != changed['codeDiffSha256']


def test_a_folder_that_is_not_the_top_of_a_checkout_has_an_unknown_state(tmp_path):
    checkout(tmp_path)
    for directory in (tmp_path / 'src', tmp_path / 'missing'):
        assert set(provenance.repo_state(directory, ['.']).values()) == {None}


@pytest.mark.skipif(shutil.which('node') is None, reason='needs node')
def test_python_and_javascript_hash_a_tree_identically(tmp_path):
    checkout(tmp_path)
    change(tmp_path)
    script = ('const m = await import(process.argv[1]); console.log(JSON.stringify('
              '{state: m.repoState(process.argv[2], ["src"]), paths: m.CODE_PATHS}))')
    done = subprocess.run(['node', '--input-type=module', '-e', script,
                           (ROOT / 'eval' / 'provenance.js').as_uri(), str(tmp_path)],
                          check=True, capture_output=True, text=True)
    from_node = json.loads(done.stdout)
    assert from_node['state'] == provenance.repo_state(tmp_path, ['src'])
    assert from_node['paths'] == provenance.CODE_PATHS


def test_files_are_recorded_by_hash_and_without_local_folders(tmp_path):
    path = tmp_path / 'cells.json'
    path.write_text('hello')
    assert provenance.file_record(path) == {'file': 'cells.json', 'sha256': HELLO}
    assert provenance.short_path(provenance.REPOS / 'dataset' / 'x') == 'dataset/x'
    block = provenance.provenance('test', inputs={'manifest': provenance.file_record(path)})
    assert list(block['repos']) == ['braille-training', 'brailleocr']
    assert block['date'].endswith('Z') and block['versions']['python']
    assert str(Path.home()) not in json.dumps(block)


@pytest.mark.parametrize('data', [[ROW], {'rows': [ROW]}, {'rows': [ROW], 'provenance': READING}])
def test_text_scoring_carries_provenance_through_and_invents_none(tmp_path, monkeypatch, data):
    source, out = tmp_path / 'in.json', tmp_path / 'out.json'
    source.write_text(json.dumps(data))
    fake = type(sys)('liblouis_env')
    fake.get_lou_translate = lambda: 'lou_translate'
    monkeypatch.setitem(sys.modules, 'liblouis_env', fake)
    monkeypatch.setattr(sys, 'argv', ['score_text.py', str(source), '--out', str(out)])
    score_text.main()
    scored = json.loads(out.read_text())
    assert scored['rows'][0]['exact'] is True
    record = scored['provenance']
    assert record['script'] == 'experiments/score_text.py'
    assert record['source']['file'] == 'in.json'
    assert record['source']['sha256'] == provenance.sha256_file(source)
    assert record['source']['provenance'] == provenance.provenance_of(data)

    published = publish_results.publishable(scored)
    assert published['provenance'] == record
    assert not {'reference', 'predicted_text', 'predicted'} & set(published['rows'][0])


def test_the_tables_used_for_translation_are_hashed_with_what_they_include(tmp_path, monkeypatch):
    monkeypatch.delenv('LOUIS_TABLEPATH', raising=False)
    tables = tmp_path / 'share' / 'liblouis' / 'tables'
    tables.mkdir(parents=True)
    (tables / 'a.ctb').write_text('include b.cti\ninclude gone.cti\n')
    (tables / 'b.cti').write_text('hello')
    found = score_text.table_files({'a.ctb'}, tmp_path / 'bin' / 'lou_translate')
    assert found['b.cti'] == HELLO and found['gone.cti'] is None and found['a.ctb']


def test_publishing_keeps_provenance_and_removes_local_paths():
    data = {'detectorPath': '/Users/someone/work/retrain/onnx/cell_detector.onnx',
            'classifierPath': '../../../Users/someone/cell_classifier.onnx',
            'provenance': {**READING, 'source': {'file': '/home/someone/in.json',
                                                 'provenance': None}},
            'rows': [{'id': 'a', 'braille': '⠓', 'predicted': 3}]}
    out = publish_results.publishable(data)
    assert out['detectorPath'] == 'retrain/onnx/cell_detector.onnx'
    assert out['classifierPath'] == 'cell_classifier.onnx'
    assert out['provenance'] == {**READING, 'source': {'file': 'in.json', 'provenance': None}}
    assert out['rows'] == [{'id': 'a', 'predicted': 3}]
    assert 'someone' not in json.dumps(out)


def test_publishing_old_files_adds_no_provenance():
    assert publish_results.publishable({'rows': [{'id': 'a'}]}) == {'rows': [{'id': 'a'}]}
    assert publish_results.publishable([{'id': 'a', 'text': 't'}]) == [{'id': 'a'}]


def test_comparison_reads_old_and_new_files(tmp_path, monkeypatch, capsys):
    rows = [{'id': 'a', 'set': 's', 'recall': 1.0}, {'id': 'b', 'set': 's', 'recall': 0.5}]
    old, new = tmp_path / 'old.json', tmp_path / 'new.json'
    old.write_text(json.dumps(rows))
    new.write_text(json.dumps({'provenance': {
        'script': 'experiments/score_text.py', 'source': {'provenance': READING}}, 'rows': rows}))
    monkeypatch.setattr(sys, 'argv', ['compare_results.py', str(old), str(new)])
    compare_results.main()
    printed = capsys.readouterr().out
    assert 'provenance not recorded' in printed
    assert 'brailleocr cccccccccccc +diff dddddddddddd' in printed
    assert 'detection recall' in printed
    assert str(tmp_path) not in printed


def test_an_image_is_read_only_if_it_is_the_one_the_manifest_lists(tmp_path):
    path = tmp_path / 'page.jpg'
    path.write_bytes(b'hello')
    item = {'image': 'page.jpg', 'sha256': hashlib.sha256(b'hello').hexdigest()}
    assert provenance.read_listed(path, item) == b'hello'
    path.write_bytes(b'hellp')  # same size, different content
    with pytest.raises(ValueError, match='page.jpg: content does not match'):
        provenance.read_listed(path, item)
