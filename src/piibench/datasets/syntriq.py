"""syntriq/german-pii-benchmark: synthetic German business documents (Apache-2.0).

Gold `PERSON` spans become `PER`; every other label is ignored. The dataset already
excludes titles ("Frau", "Dr.") from name spans, matching ANNOTATION.md.
"""

from __future__ import annotations

import json
from pathlib import Path

from piibench.spans import Document, Span

FILE = "syntriq/test.jsonl"
# Syntriq's own models, trained on data from the same value generators (dataset card).
HOME_FOR = {"tarn-german-pii-base", "tarn-german-pii-large", "tarn-german-pii-gliner-base"}

# The dataset's writing-style prompts, shortened to slice names for the report.
STYLES = {
    "bürokratisch": "bureaucratic",
    "österreichisch": "austrian",
    "umgangssprachlich": "colloquial_typos",
    "OCR": "ocr",
    "englischen Begriffen": "english_terms",
    "verärgert": "angry",
    "Formular": "form",
    "Stichpunkten": "bullet_points",
    "Schweizer": "swiss",
    "weitergeleitete": "forwarded",
    "förmlich": "formal",
    "freundlich": "friendly",
}


def _style(prompt: str) -> str:
    return next((slug for key, slug in STYLES.items() if key in prompt), "other")


def load(root: Path) -> list[Document]:
    docs = []
    for line in (root / FILE).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        gold = sorted(Span(e["start"], e["end"]) for e in row["entities"] if e["label"] == "PERSON")
        docs.append(
            Document(id=row["id"], text=row["text"], gold=tuple(gold), tags=(_style(row["style"]),))
        )
    return docs
