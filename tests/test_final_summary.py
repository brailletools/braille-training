"""experiments/final_summary.py: counts images with no output."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'experiments'))
import final_summary as fs  # noqa: E402


def test_counts_empty_predictions():
    rows = [{'predicted': 'a'}, {'predicted': ''}, {'predicted': ' '}, {'predicted': ''}]
    assert fs.summarize(rows) == {'images': 4, 'noOutput': 2}
