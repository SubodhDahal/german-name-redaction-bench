"""GermEval 2014 NER, test and dev splits (CC-BY 4.0).

The test split is a benchmark dataset. The dev split is used only to choose settings
(the GLiNER label wording, `piibench labels`), never to report results.

The file is tab-separated: token index, token, outer label, inner label. Sentences are
separated by blank lines and preceded by a "#" source line. We use only outer-layer
`B-PER` / `I-PER`. `PERderiv` ("Goethes" as an adjective-like derivation) and `PERpart`
("Kohl-Ära") are not standalone names and are ignored; nested inner-layer persons
(inside organisation names) are ignored, as in ANNOTATION.md.

Tokens are re-joined with single spaces. This makes the text look slightly unnatural
("Müller , der") but keeps offsets exact and identical for every model.
"""

from __future__ import annotations

from pathlib import Path

from piibench.spans import Document, Span

FILE = "germeval/NER-de-test.tsv"
DEV_FILE = "germeval/NER-de-dev.tsv"


def _sentences(path: Path):
    tokens: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        if not line.strip():
            if tokens:
                yield tokens
            tokens = []
            continue
        _, token, outer, _inner = line.split("\t")[:4]
        tokens.append((token, outer))
    if tokens:
        yield tokens


def to_document(id: str, tokens: list[tuple[str, str]]) -> Document:
    text_parts, gold = [], []
    pos = 0
    current: list[int] | None = None  # [start, end] of the PER mention being built
    for token, label in tokens:
        start, end = pos, pos + len(token)
        if label == "B-PER" or (label == "I-PER" and current is None):
            if current:
                gold.append(Span(*current))
            current = [start, end]
        elif label == "I-PER":
            current[1] = end
        elif current:
            gold.append(Span(*current))
            current = None
        text_parts.append(token)
        pos = end + 1  # the joining space
    if current:
        gold.append(Span(*current))
    return Document(id=id, text=" ".join(text_parts), gold=tuple(gold))


def load(root: Path, file: str = FILE, prefix: str = "germeval") -> list[Document]:
    return [to_document(f"{prefix}-{i}", s) for i, s in enumerate(_sentences(root / file))]
