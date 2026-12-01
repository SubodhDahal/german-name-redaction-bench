"""Split long documents into overlapping windows, and combine the spans found in each.

Every model with a limited context goes through this same code, so no model gets
different preprocessing. Windows are measured in characters (not tokens) to stay
model-independent; each adapter sets a `max_chars` that safely fits its context, and
asserts that it really did fit.

Overlap guarantees that a name cut in half at the end of one window appears whole near
the start of the next one.
"""

from __future__ import annotations

from collections.abc import Callable

from piibench.spans import Span

# Preferred places to end a window, best first.
_BREAKS = ("\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ")


def windows(text: str, max_chars: int, overlap: int) -> list[tuple[int, str]]:
    """Return (offset, window_text) pairs that together cover `text`."""
    if not 0 <= overlap < max_chars // 2:
        raise ValueError("overlap must be smaller than half of max_chars")
    out: list[tuple[int, str]] = []
    start = 0
    while True:
        if len(text) - start <= max_chars:
            out.append((start, text[start:]))
            return out
        end = _break_point(text, start, start + max_chars)
        out.append((start, text[start:end]))
        start = max(end - overlap, start + 1)
        # Do not start the next window in the middle of a word.
        while start < end and not text[start - 1].isspace():
            start += 1


def _break_point(text: str, start: int, limit: int) -> int:
    """Last good break in the second half of [start, limit), else `limit`."""
    lower = start + (limit - start) // 2
    for sep in _BREAKS:
        i = text.rfind(sep, lower, limit)
        if i != -1:
            return i + len(sep)
    return limit


def predict_chunked(
    text: str,
    predict: Callable[[str], list[Span]],
    max_chars: int,
    overlap: int = 100,
) -> list[Span]:
    """Run `predict` on every window and return the union of spans in document offsets."""
    spans: list[Span] = []
    for offset, window in windows(text, max_chars, overlap):
        spans += [Span(s.start + offset, s.end + offset, s.score) for s in predict(window)]
    return union(spans)


def union(spans: list[Span]) -> list[Span]:
    """Merge overlapping spans (the same name seen in two windows), keeping the max score."""
    out: list[Span] = []
    for s in sorted(spans):
        if out and s.start < out[-1].end:
            last = out[-1]
            out[-1] = Span(last.start, max(last.end, s.end), max(last.score, s.score))
        else:
            out.append(s)
    return out
