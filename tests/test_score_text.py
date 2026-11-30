"""Back-translation in experiments/score_text.py, with the lou_translate call faked."""
import subprocess

import pytest

import score_text


def fake_run(returncode, stdout='', stderr=''):
    return lambda cmd, **kw: subprocess.CompletedProcess(cmd, returncode, stdout, stderr)


def test_translated_lines_are_joined(monkeypatch):
    monkeypatch.setattr(score_text.subprocess, 'run', fake_run(0, 'hello\n'))
    assert score_text.translate('⠓\n\n⠓', 'en-ueb-g1.ctb', 'lou_translate') == 'hello hello'


def test_a_failed_translation_is_an_error_not_an_empty_reading(monkeypatch):
    monkeypatch.setattr(score_text.subprocess, 'run',
                        fake_run(1, stderr="Cannot resolve table 'en-ueb-g1.ctb'"))
    with pytest.raises(RuntimeError, match='Cannot resolve table'):
        score_text.score([{'braille': '⠓', 'grade': 1, 'reference': 'h'}], 'lou_translate')
