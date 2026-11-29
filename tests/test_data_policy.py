"""
Tests for training/data_policy.py: what a study and a release model may train on. The tests
that read the real datasets skip when the `dataset` checkout is absent (as in CI).
"""
import hashlib
import json

import pytest

import angelina_data
import braille_natural_data
import data_policy
import dsbi_data
import extract_crops
import prepare_yolo_dataset as pyd

real_data = pytest.mark.skipif(
    not (angelina_data.ANGELINA / 'uploaded' / 'test.txt').exists()
    or not (dsbi_data.DSBI / 'train.txt').exists()
    or not braille_natural_data.BRAILLE_NATURAL.exists(),
    reason='needs the dataset checkout')


def split_list(tmp_path, **files):
    """A split list with one set per role, e.g. split_list(tmp_path, held_out=path)."""
    sets = {role: [{'id': f'{role}:{p.name}', 'role': role.replace('_', '-'),
                    'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}]
            for role, p in files.items()}
    out = tmp_path / 'splits.json'
    out.write_text(json.dumps({'sets': sets}))
    return out


def image(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(name.encode())
    return path


@pytest.fixture
def guarded(tmp_path):
    held, dev = image(tmp_path, 'held.jpg'), image(tmp_path, 'dev.jpg')
    return held, dev, split_list(tmp_path, held_out=held, dev=dev)


@pytest.mark.parametrize('split', ['train', 'val', 'test'])
def test_a_held_out_image_is_refused_in_every_split_even_renamed(tmp_path, guarded, split):
    held, _, splits = guarded
    copy = tmp_path / 'renamed.jpg'
    copy.write_bytes(held.read_bytes())
    with pytest.raises(ValueError, match='is held out'):
        data_policy.check_training_files([(copy, split)], splits)


def test_a_development_image_may_validate_but_not_train(guarded):
    _, dev, splits = guarded
    data_policy.check_training_files([(dev, 'val')], splits)
    with pytest.raises(ValueError, match='development image'):
        data_policy.check_training_files([(dev, 'train')], splits)


def test_a_split_list_without_held_out_images_is_refused(tmp_path):
    dev = image(tmp_path, 'dev.jpg')
    with pytest.raises(ValueError, match='lists no held-out'):
        data_policy.check_training_files([], split_list(tmp_path, dev=dev))


def test_the_committed_split_list_names_held_out_and_development_images():
    assert data_policy._hashes(data_policy.SPLITS, 'held-out')
    assert data_policy._hashes(data_policy.SPLITS, 'dev')


def test_only_a_release_model_moves_test_sets_into_training():
    for source in ('angelina', 'dsbi', 'braille_natural'):
        assert data_policy.assign_split(source, 'a.jpg', 'test') == 'test'
        assert data_policy.assign_split(source, 'a.jpg', 'val', release=True) == 'val'
    assert data_policy.assign_split('angelina', 'a.jpg', 'test', release=True) == 'train'
    assert data_policy.assign_split('dsbi', 'a.jpg', 'test', release=True) == 'train'


def test_natural_test_needs_a_reviewed_list(tmp_path):
    assert data_policy.assign_split('braille_natural', 'a.jpg', 'test', release=True) == 'test'
    listing = tmp_path / 'exclude.txt'
    listing.write_text('# diagrams\nb.jpg\n\n')
    excluded = data_policy.read_exclusions(listing)
    args = {'split': 'test', 'release': True, 'natural_exclude': excluded}
    assert data_policy.assign_split('braille_natural', 'x/a.jpg', **args) == 'train'
    assert data_policy.assign_split('braille_natural', 'x/b.jpg', **args) is None
    with pytest.raises(ValueError, match='b.jpg'):
        data_policy.check_exclusions(excluded, ['x/a.jpg'])


@real_data
@pytest.mark.parametrize('release', [False, True])
def test_the_real_detector_files_pass_the_guard(release):
    sources = pyd.gather(single_class=True, dsbi_sides='front', release=release)
    files = [(img, split) for *_, entries in sources for img, _, split in entries]
    files += angelina_data.collect_negatives()
    data_policy.check_training_files(files)
    tested = {tag for tag, *_, entries in sources if any(s == 'test' for _, _, s in entries)}
    assert tested == ({'braille_natural'} if release
                      else {'angelina', 'dsbi', 'braille_natural'})


@real_data
@pytest.mark.parametrize('release', [False, True])
def test_the_real_classifier_files_pass_the_guard(release):
    entries = extract_crops.angelina_entries() + extract_crops.dsbi_entries()
    data_policy.check_training_files(
        [(img, data_policy.assign_split(source, img, split, release))
         for img, _, split, source, _ in entries])
