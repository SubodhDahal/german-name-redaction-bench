import re

import pytest

from piibench.chunking import predict_chunked, union, windows
from piibench.spans import Span

LETTER = (
    "Sehr geehrte Frau Anna Müller,\n\n"
    "vielen Dank für Ihre Nachricht. Herr Becker meldet sich morgen bei Ihnen. "
    "Bitte senden Sie die Unterlagen an Frau Lea Wolf-Sommer.\n\n"
    "Mit freundlichen Grüßen\nHans-Peter von der Heide"
) * 5


def fake_model(window: str) -> list[Span]:
    """Finds a fixed list of names, like a perfect model with a tiny context."""
    names = r"Anna Müller|Becker|Lea Wolf-Sommer|Hans-Peter von der Heide"
    return [Span(m.start(), m.end(), 0.9) for m in re.finditer(names, window)]


def test_windows_cover_the_whole_text_and_respect_max_chars():
    ws = windows(LETTER, max_chars=120, overlap=40)
    assert all(len(w) <= 120 for _, w in ws)
    covered = set()
    for offset, w in ws:
        assert LETTER[offset : offset + len(w)] == w
        covered |= set(range(offset, offset + len(w)))
    assert covered == set(range(len(LETTER)))


def test_windows_do_not_start_mid_word():
    for offset, _ in windows(LETTER, max_chars=120, overlap=40)[1:]:
        assert LETTER[offset - 1].isspace()


def test_short_text_is_one_window():
    assert windows("Hallo Jana", max_chars=100, overlap=10) == [(0, "Hallo Jana")]


def test_chunked_prediction_equals_full_prediction():
    """With enough overlap, chunking must not lose or split any name."""
    full = fake_model(LETTER)
    chunked = predict_chunked(LETTER, fake_model, max_chars=120, overlap=40)
    assert [(s.start, s.end) for s in chunked] == [(s.start, s.end) for s in full]


def test_union_merges_overlaps_with_max_score():
    assert union([Span(0, 5, 0.4), Span(3, 9, 0.8), Span(10, 12, 0.5)]) == [
        Span(0, 9, 0.8),
        Span(10, 12, 0.5),
    ]


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        windows(LETTER, max_chars=100, overlap=60)
