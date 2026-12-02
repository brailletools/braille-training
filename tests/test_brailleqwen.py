"""The parts of systems/brailleqwen/read.py that need neither the model nor torch, and the
scoring of text predictions."""
import importlib.util
from pathlib import Path

import pytest

import score_text

PATH = Path(__file__).resolve().parent.parent / 'systems' / 'brailleqwen' / 'read.py'
spec = importlib.util.spec_from_file_location('brailleqwen_read', PATH)
read = importlib.util.module_from_spec(spec)
spec.loader.exec_module(read)

ITEMS = [{'id': 'a', 'set': 's', 'role': 'seen', 'text': 'x', 'grade': 1},
         {'id': 'b', 'set': 's', 'role': 'seen', 'text': 'y', 'grade': 1},
         {'id': 'h', 'set': 'book', 'role': 'held-out', 'text': 'z', 'grade': 1},
         {'id': 'c', 'set': 'cells', 'role': 'dev'}]


def test_held_out_items_are_left_out_and_need_final_when_asked_for():
    assert [i['id'] for i in read.select(ITEMS)] == ['a', 'b']
    for asked in ({'role': 'held-out'}, {'sets': ['book']}):
        with pytest.raises(SystemExit, match='held out'):
            read.select(ITEMS, **asked)
    assert [i['id'] for i in read.select(ITEMS, sets=['book'], final=True)] == ['h']


def test_limit_is_per_set_and_an_empty_choice_is_an_error():
    assert [i['id'] for i in read.select(ITEMS, limit=1)] == ['a']
    with pytest.raises(SystemExit, match='no text items'):
        read.select(ITEMS, role='dev')


def test_text_predictions_are_scored_without_translation():
    rows = [read.row(ITEMS[0], 'x', 1.0), read.row(ITEMS[1], 'wrong', 1.0)]
    scored = score_text.score(rows, lou=None)
    assert [r['exact'] for r in scored] == [True, False]
    assert scored[0]['chars'] == 0


def test_every_model_file_is_hashed_and_hidden_ones_are_not(tmp_path):
    (tmp_path / '.cache').mkdir()
    (tmp_path / '.cache' / 'x').write_text('x')
    (tmp_path / 'model.safetensors').write_text('hello')
    assert read.model_files(tmp_path) == {
        'model.safetensors': '2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824'}
