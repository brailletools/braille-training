"""experiments/layout_ablation.py: layouts called on shared cells, and the scores."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'experiments'))
pytest.importorskip('torch')
import layout_ablation as la  # noqa: E402
from score_text import edit_distance  # noqa: E402


def row(y, columns, bits='100000', slope=0.0):
    return [{'cx': 100 + 30 * i, 'cy': y + slope * 30 * i, 'w': 20, 'h': 40, 'bits': bits}
            for i in columns]


def test_bit_parallel_distance_equals_the_quadratic_one():
    rng = random.Random(3)
    for _ in range(300):
        a = ''.join(rng.choice('abc⠀\n') for _ in range(rng.randrange(0, 30)))
        b = ''.join(rng.choice('abc⠀\n') for _ in range(rng.randrange(0, 30)))
        assert la.lev(a, b) == edit_distance(a, b)


def test_strip_blank_and_cer():
    assert la.strip_blank('⠁⠀⠃') == '⠁⠃'
    assert la.cer('⠁⠀⠃', '⠁⠃') == pytest.approx(1 / 3)
    assert la.cer('', '⠁') is None


def test_identical_groupings_have_ari_one_and_labels_do_not_matter():
    a = la.line_agreement([1, 1, 2, 2, 3], [7, 7, 9, 9, 4])
    assert a['ari'] == 1.0 and a['precision'] == 1.0 and a['recall'] == 1.0


def test_split_line_loses_recall_and_merged_lines_lose_precision():
    split = la.line_agreement([1, 1, 1, 1, 2, 2], [1, 1, 3, 3, 2, 2])
    assert split['precision'] == 1.0 and split['recall'] < 1.0 and split['ari'] < 1.0
    merged = la.line_agreement([1, 1, 2, 2], [1, 1, 1, 1])
    assert merged['recall'] == 1.0 and merged['precision'] < 1.0


def test_yolo_grouping_is_called_and_identifies_cells():
    convert = la.load_module(la.YOLO_CONVERT, 'yolo_convert_test')
    cells = row(300, range(4), '110000') + row(100, range(3))
    lines = la.yolo_lines(cells, convert)
    assert lines == [[4, 5, 6], [0, 1, 2, 3]]
    assert la.lines_text(lines, cells) == '⠁⠁⠁\n⠃⠃⠃⠃'
    assert la.yolo_lines([], convert) == []


def test_angelina_layout_identifies_cells_and_matches_lines_py():
    pytest.importorskip('cv2')
    if not (la.ANGELINA_LINES.parent / 'code' / 'braille_utils' / 'postprocess.py').exists():
        pytest.skip('requires the AngelinaReader submodule')
    mod = la.load_module(la.ANGELINA_LINES, 'angelina_lines_test')
    post = mod.load()
    cells = row(300, range(8), '110000') + row(100, [0, 1, 2, 4, 5, 6])
    text, line_of = la.angelina_layout(cells, mod, post)
    assert text == mod.braille_lines(cells, post)
    assert line_of[:8] == [1] * 8 and line_of[8:] == [0] * 6


def test_match_to_truth_is_one_to_one_and_within_radius():
    truth = row(100, range(3))
    pred = [truth[0], {**truth[0], 'cx': truth[0]['cx'] + 2}, {**truth[2], 'cy': 500}]
    assert la.match_to_truth(pred, truth, 10) == {0: 0}
    assert la.match_to_truth([], truth, 10) == {}


def test_dsbi_rows_follow_load_txt(tmp_path):
    txt = tmp_path / 'p+recto.txt'
    txt.write_text('0\n10 20 40 50\n0 5 10 20 25 30\n1 1 1 0 0 0 0 0\n2 2 0 1 0 0 0 0\n'
                   '3 1 0 0 0 0 0 0\n9 9 1 1 1 1 1 1\n1 2 1\n')
    rows, pitch = la.dsbi_rows(txt)
    assert rows == [(1, 1), (2, 2)] and pitch == 30.0


def test_heatmap_matrix_orders_by_the_given_values():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'experiments'))
    import layout_heatmap as hm
    img = lambda i, c, n: {'id': i, 'cer': c, 'cerNoSpaces': n}  # noqa: E731
    per = {name: [img('a', 0.1, 0.0), img('b', 0.2, None), img('c', 0.3, 0.1)]
           for name, _ in hm.LAYOUTS}
    per['ours'] = per['ours'][:2]                         # 'c' is missing for one layout
    ids, rows = hm.matrix(per, {'a': 0.1, 'b': 0.01, 'c': 0})
    assert ids == ['b', 'a'] and len(rows) == 6
    assert rows[0][1] == [0.2, 0.1] and rows[3][1][0] != rows[3][1][0]   # NaN for no labels


def test_count_colors_quantises_to_four_bits():
    import io

    from PIL import Image
    import layout_heatmap as hm
    im = Image.new('RGB', (4, 1))
    im.putdata([(0, 0, 0), (1, 1, 1), (16, 0, 0), (255, 255, 255)])   # first two share a bin
    buf = io.BytesIO()
    im.save(buf, 'PNG')
    assert hm.count_colors(buf.getvalue()) == 3
