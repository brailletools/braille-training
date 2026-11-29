"""systems/angelinareader/lines.py, which calls the AngelinaReader submodule. Skipped when the
submodule is not checked out."""
import importlib.util
from pathlib import Path

import pytest

DIR = Path(__file__).resolve().parent.parent / 'systems' / 'angelinareader'
spec = importlib.util.spec_from_file_location('angelina_lines', DIR / 'lines.py')
lines = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lines)

pytest.importorskip('cv2')
pytestmark = pytest.mark.skipif(
    not (DIR / 'code' / 'braille_utils' / 'postprocess.py').exists(),
    reason='requires the AngelinaReader submodule')


def row(y, columns, bits='100000', slope=0.0):
    """Cells 20x40 at pitch 30 in the given columns."""
    return [{'cx': 100 + 30 * i, 'cy': y + slope * 30 * i, 'w': 20, 'h': 40, 'bits': bits}
            for i in columns]


def test_lines_run_top_to_bottom_and_a_missing_column_is_a_space():
    cells = row(300, range(8), '110000') + row(100, [0, 1, 2, 4, 5, 6])
    a, b = '⠁', '⠃'
    assert lines.braille_lines(cells) == f'{a * 3}⠀{a * 3}\n{b * 8}'


def test_a_tilted_line_stays_one_line():
    assert lines.braille_lines(row(100, range(12), slope=0.08)) == '⠁' * 12


def test_no_cells_is_empty_text():
    assert lines.braille_lines([]) == ''
