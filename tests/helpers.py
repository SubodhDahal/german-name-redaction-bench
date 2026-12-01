"""Write test cases as readable markup instead of character offsets.

    doc("Sehr geehrte Frau [[Anna Müller]],")

produces a Document with one gold span covering "Anna Müller". The same `[[...]]` markup
is used by the challenge set (see piibench.datasets.challenge).
"""

from piibench.datasets.challenge import parse_markup
from piibench.spans import Document, Span


def doc(marked: str, id: str = "d") -> Document:
    text, gold = parse_markup(marked)
    return Document(id=id, text=text, gold=tuple(gold))


def pred(document: Document, *fragments: str, score: float = 1.0) -> list[Span]:
    """Predicted spans for the first occurrence of each text fragment."""
    spans = []
    for fragment in fragments:
        start = document.text.index(fragment)
        spans.append(Span(start, start + len(fragment), score))
    return spans
