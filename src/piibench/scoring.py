"""All metrics of the benchmark. The rules are explained in ANNOTATION.md.

Input to every function here is a list of `(Document, predicted spans)` pairs, where the
predicted spans are already mapped to person names. Nothing in this module knows about
models or datasets.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

from piibench.spans import Document, Span, merge_adjacent

# Leading words a model may include in a name span that the gold standard leaves out.
# Stripped from predictions before *strict* matching only (ANNOTATION.md, rule 5).
TITLE_WORDS = {
    "herr",
    "herrn",
    "frau",
    "fräulein",
    "dr",
    "dr.",
    "prof",
    "prof.",
    "med",
    "med.",
    "dipl",
    "dipl.",
    "dipl.-ing.",
    "ing",
    "ing.",
    "mag",
    "mag.",
    "rer",
    "rer.",
    "nat",
    "nat.",
    # English honorifics (challenge-en)
    "mr",
    "mr.",
    "mrs",
    "mrs.",
    "ms",
    "ms.",
    "mx",
    "mx.",
    "miss",
}
# English possessive clitic: "Jürgen's" has the gold name "Jürgen" (ANNOTATION.md).
_POSSESSIVE = re.compile(r"['’]s$")
_EDGE_PUNCT = " \t\n\r.,;:!?\"'()[]{}<>*«»„“”‚‘’@"


def normalise(spans: list[Span], text: str, threshold: float) -> list[Span]:
    """Drop predictions below the threshold, then merge adjacent ones."""
    return merge_adjacent([s for s in spans if s.score >= threshold], text)


def strip_titles(span: Span, text: str) -> Span | None:
    """Remove leading title words and edge punctuation from a predicted span.

    Returns None if nothing is left (the prediction was only a title or punctuation).
    """
    start, end = span.start, span.end
    while True:
        while start < end and text[start] in _EDGE_PUNCT:
            start += 1
        while end > start and text[end - 1] in _EDGE_PUNCT:
            end -= 1
        if possessive := _POSSESSIVE.search(text[start:end]):
            end = start + possessive.start()
            continue
        word = re.match(r"\S+", text[start:end])
        if word is None or word.group(0).lower() not in TITLE_WORDS:
            break
        start += word.end()
    # A trailing "." that ends a one-letter initial ("Jana K.") belongs to the name.
    is_initial = (
        end - start >= 1
        and text[end - 1].isalpha()
        and (end - start == 1 or text[end - 2].isspace())
    )
    if end < span.end and text[end] == "." and is_initial:
        end += 1
    return Span(start, end, span.score) if start < end else None


def _covered_chars(span: Span, preds: list[Span], text: str) -> tuple[int, int]:
    """Return (covered, total) non-whitespace characters of `span`."""
    total = covered = 0
    for i in range(span.start, span.end):
        if text[i].isspace():
            continue
        total += 1
        if any(p.start <= i < p.end for p in preds):
            covered += 1
    return covered, total


@dataclass
class Counts:
    """Additive counts per document; metrics are derived from sums of these."""

    gold_mentions: int = 0
    protected_mentions: int = 0  # every character masked
    gold_chars: int = 0
    covered_gold_chars: int = 0
    pred_spans: int = 0
    pred_spans_overlapping_gold: int = 0
    fp_chars: int = 0  # predicted characters that are outside every gold span
    text_chars: int = 0
    strict_tp: int = 0
    strict_pred: int = 0

    def __add__(self, other: Counts) -> Counts:
        return Counts(**{k: v + getattr(other, k) for k, v in asdict(self).items()})


def count(doc: Document, raw_preds: list[Span], threshold: float) -> Counts:
    preds = normalise(raw_preds, doc.text, threshold)
    c = Counts(gold_mentions=len(doc.gold), pred_spans=len(preds), text_chars=len(doc.text))

    for g in doc.gold:
        covered, total = _covered_chars(g, preds, doc.text)
        c.gold_chars += total
        c.covered_gold_chars += covered
        c.protected_mentions += int(covered == total)

    for p in preds:
        c.pred_spans_overlapping_gold += int(any(p.overlaps(g) for g in doc.gold))
        c.fp_chars += sum(
            1
            for i in range(p.start, p.end)
            if not doc.text[i].isspace() and not any(g.start <= i < g.end for g in doc.gold)
        )

    # A prediction that is only a title ("Dr.") strips to nothing and stays a strict miss.
    gold = {(g.start, g.end) for g in doc.gold}
    stripped = [strip_titles(p, doc.text) for p in preds]
    c.strict_pred = len(preds)
    c.strict_tp = len({(s.start, s.end) for s in stripped if s} & gold)
    return c


def _ratio(num: int, den: int) -> float:
    return num / den if den else float("nan")


def _fbeta(p: float, r: float, beta: float) -> float:
    if math.isnan(p) or math.isnan(r):
        return float("nan")
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


def metrics(c: Counts) -> dict[str, float]:
    recall = _ratio(c.protected_mentions, c.gold_mentions)
    precision = _ratio(c.pred_spans_overlapping_gold, c.pred_spans)
    s_p = _ratio(c.strict_tp, c.strict_pred)
    s_r = _ratio(c.strict_tp, c.gold_mentions)
    return {
        "leak_free_recall": recall,
        "char_recall": _ratio(c.covered_gold_chars, c.gold_chars),
        "overlap_precision": precision,
        "f2": _fbeta(precision, recall, 2.0),
        "strict_precision": s_p,
        "strict_recall": s_r,
        "strict_f1": _fbeta(s_p, s_r, 1.0),
        "fp_chars_per_1k": 1000 * _ratio(c.fp_chars, c.text_chars),
        "gold_mentions": c.gold_mentions,
        "pred_spans": c.pred_spans,
        "fp_spans": c.pred_spans - c.pred_spans_overlapping_gold,
    }


def score(docs: list[Document], preds: dict[str, list[Span]], threshold: float) -> dict[str, float]:
    """Score all documents at one threshold. `preds` maps document id to spans."""
    total = Counts()
    for doc in docs:
        total = total + count(doc, preds.get(doc.id, []), threshold)
    return metrics(total)
