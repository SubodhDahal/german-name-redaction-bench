"""Challenge sets written for this benchmark (data/challenge/).

challenge_de.jsonl: German business text. challenge_en.jsonl: English workplace text from a
company in Germany (English as the company language), with German and international names.

Each line of the JSONL file is {"id", "slice", "text"} where person names in "text" are
wrapped in [[double brackets]]. Markup instead of offsets keeps the file reviewable by a
human: what you read is exactly what is scored.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from piibench.spans import Document, Span

DEFAULT_PATH = Path(__file__).parents[3] / "data" / "challenge" / "challenge_de.jsonl"
EN_PATH = DEFAULT_PATH.with_name("challenge_en.jsonl")
_MARK = re.compile(r"\[\[(.+?)\]\]", re.DOTALL)  # DOTALL: OCR names can span a line break


def parse_markup(marked: str) -> tuple[str, list[Span]]:
    """Turn "Hallo [[Jana]]!" into ("Hallo Jana!", [Span(6, 10)])."""
    text_parts: list[str] = []
    spans: list[Span] = []
    pos = 0  # position in the output text
    last = 0  # position in the marked input
    for m in _MARK.finditer(marked):
        before = marked[last : m.start()]
        text_parts.append(before)
        pos += len(before)
        name = m.group(1)
        spans.append(Span(pos, pos + len(name)))
        text_parts.append(name)
        pos += len(name)
        last = m.end()
    text_parts.append(marked[last:])
    text = "".join(text_parts)
    if "[[" in text or "]]" in text:
        raise ValueError(f"unbalanced markup: {marked!r}")
    return text, spans


def load(path: Path = DEFAULT_PATH) -> list[Document]:
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text, gold = parse_markup(row["text"])
        docs.append(Document(id=row["id"], text=text, gold=tuple(gold), tags=(row["slice"],)))
    return docs
