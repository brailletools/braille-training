"""Folder-balanced sampling and the 191-page refit (training/folder_balance.py,
data_policy.py)."""
import collections

import pytest

pytest.importorskip('ultralytics')

import angelina_data                      # noqa: E402
import data_policy                        # noqa: E402
import folder_balance                     # noqa: E402


def test_angelina_keeps_its_share_and_folders_get_the_square_root_of_their_size():
    folders = ['big'] * 100 + ['small'] * 4 + [None] * 3
    w = folder_balance.weights(folders)
    assert sum(w[:104]) == pytest.approx(104)
    assert w[104:] == [1.0] * 3
    assert sum(w[:100]) / sum(w[100:104]) == pytest.approx(10 / 2)


def test_only_a_refit_trains_on_angelina_development_pages():
    assert data_policy.assign_split('angelina', 'a.jpg', 'val') == 'val'
    assert data_policy.assign_split('angelina', 'a.jpg', 'val', refit=True) == 'train'
    assert data_policy.assign_split('angelina', 'a.jpg', 'test', refit=True) == 'test'
    assert data_policy.assign_split('dsbi', 'a.jpg', 'val', refit=True) == 'val'


def test_a_refit_allows_angelina_development_pages_but_no_others(tmp_path, monkeypatch):
    names = ('held', 'angelina-dev', 'dsbi-val')
    for name in names:
        (tmp_path / name).write_text(name)
    held, dev = {}, {}
    for name in names:
        digest = data_policy.hashlib.sha256(name.encode()).hexdigest()
        (held if name == 'held' else dev)[digest] = f'{name}:x.jpg'
    monkeypatch.setattr(data_policy, '_hashes',
                        lambda path, role: held if role == 'held-out' else dev)
    data_policy.check_training_files([(tmp_path / 'angelina-dev', 'train')], refit=True)
    for name in ('held', 'dsbi-val'):
        with pytest.raises(ValueError):
            data_policy.check_training_files([(tmp_path / name, 'train')], refit=True)


@pytest.mark.skipif(not (angelina_data.ANGELINA / 'books' / 'train.txt').exists(),
                    reason='needs the dataset checkout')
def test_a_refit_trains_on_the_191_pages_of_the_authors_train_lists():
    splits = collections.Counter(
        data_policy.assign_split('angelina', jp, split, refit=True)
        for jp, _, split in angelina_data.collect_images())
    assert splits == {'train': 191, 'test': 49 + 50}
