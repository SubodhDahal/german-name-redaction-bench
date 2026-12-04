"""ai4privacy/pii-masking-400k, German validation split (non-commercial licence).

WARNING: contaminated. OpenMed v2 was trained on ai4privacy data, and Piiranha uses the
exact same 17-label scheme, so it was very likely trained on it too. Scores of those two
models on this dataset are not comparable with the others; the report says so.

`GIVENNAME` and `SURNAME` become `PER`; adjacent parts are merged into one mention.
`TITLE` is not a name (ANNOTATION.md).
"""

from __future__ import annotations

import json
from pathlib import Path

from piibench.spans import Document, Span, merge_adjacent

FILE = "ai4privacy/validation-de.jsonl"
NAME_LABELS = {"GIVENNAME", "SURNAME"}
CONTAMINATED_FOR = {"openmed-multilingual-v2", "piiranha-v1"}
# Trained on another ai4privacy release (OpenPII-1M), not on this one.
HOME_FOR = {"nobody-pii-de"}


def load(root: Path) -> list[Document]:
    docs = []
    for line in (root / FILE).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        text = row["source_text"]
        parts = [
            Span(m["start"], m["end"]) for m in row["privacy_mask"] if m["label"] in NAME_LABELS
        ]
        docs.append(
            Document(
                id=f"ai4privacy-{row['uid']}", text=text, gold=tuple(merge_adjacent(parts, text))
            )
        )
    return docs
