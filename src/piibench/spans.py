"""The two data types the whole benchmark is built on.

A `Document` is a piece of text with its gold person-name spans.
A `Span` is a half-open character range [start, end) into that text.

Every dataset loader produces `Document`s, every model adapter produces `Span`s, and the
scorer compares the two. Nothing else is shared between components.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int
    # Model confidence in [0, 1]. Gold spans use 1.0.
    score: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end:
            raise ValueError(f"invalid span [{self.start}, {self.end})")

    def overlaps(self, other: Span) -> bool:
        return self.start < other.end and other.start < self.end


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    # Gold person-name spans (label `PER`), sorted by start.
    gold: tuple[Span, ...]
    # Free-form tags used for per-slice reporting, e.g. "common_noun_surname".
    tags: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        for s in self.gold:
            if s.end > len(self.text):
                raise ValueError(f"{self.id}: gold span {s} is outside the text")


def merge_adjacent(spans: list[Span], text: str) -> list[Span]:
    """Merge spans that overlap or are separated only by whitespace.

    This turns e.g. FIRSTNAME + LASTNAME into one name mention. The merged span keeps the
    lowest score of its parts, so thresholding a merged span is never more lenient than
    thresholding its weakest part.
    """
    merged: list[Span] = []
    for span in sorted(spans):
        if merged:
            last = merged[-1]
            gap = text[last.end : span.start] if span.start > last.end else ""
            if span.start <= last.end or gap.isspace():
                merged[-1] = Span(last.start, max(last.end, span.end), min(last.score, span.score))
                continue
        merged.append(span)
    return merged
