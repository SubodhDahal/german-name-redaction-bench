"""Challenge sets written for this benchmark (data/challenge/).

challenge_de.jsonl: German business text. challenge_en.jsonl: English workplace text from a
company in Germany (English as the company language), with German and international names.

Each line of the JSONL file is {"id", "slice", "text"} where person names in "text" are
wrapped in [[double brackets]]. Markup instead of offsets keeps the file reviewable by a
human: what you read is exactly what is scored.

This module owns everything about the files: the markup, the row format, which slices
are negative (texts without names), and the slice descriptions in data/challenge/README.md.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from piibench.spans import Document, Span

DEFAULT_PATH = Path(__file__).parents[3] / "data" / "challenge" / "challenge_de.jsonl"
EN_PATH = DEFAULT_PATH.with_name("challenge_en.jsonl")
README = DEFAULT_PATH.with_name("README.md")
# A person name in a marked text. DOTALL: OCR names can span a line break.
MARK = re.compile(r"\[\[(.+?)\]\]", re.DOTALL)
# Slices that contain (almost) no names: they measure false positives, not recall.
NEGATIVE_SLICES = frozenset(
    {
        "common_noun_negative",
        "english_word_negative",
        "email_org_negative",
        "street_place_negative",
    }
)


def parse_markup(marked: str) -> tuple[str, list[Span]]:
    """Turn "Hallo [[Jana]]!" into ("Hallo Jana!", [Span(6, 10)])."""
    text_parts: list[str] = []
    spans: list[Span] = []
    pos = 0  # position in the output text
    last = 0  # position in the marked input
    for m in MARK.finditer(marked):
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


def read_rows(path: Path = DEFAULT_PATH) -> list[dict]:
    """The raw rows ({"id", "slice", "text"}, text in markup), in file order."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    """Replace the file with `rows`, one JSON object per line, UTF-8 kept readable."""
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def slice_descriptions(readme: Path = README) -> dict[str, str]:
    """{slice: what it tests} from the '| `slice` | description |' rows of the README."""
    text = readme.read_text(encoding="utf-8")
    out: dict[str, str] = {}
    for m in re.finditer(r"^\| `(\w+)` \| (.+?) \|$", text, re.MULTILINE):
        out.setdefault(m.group(1), m.group(2).replace("**", ""))
    return out


def load(path: Path = DEFAULT_PATH) -> list[Document]:
    docs = []
    for row in read_rows(path):
        text, gold = parse_markup(row["text"])
        docs.append(Document(id=row["id"], text=text, gold=tuple(gold), tags=(row["slice"],)))
    return docs
