"""All metrics of the benchmark. The rules are explained in ANNOTATION.md.

Input to every function here is documents and their predicted spans, already mapped to
person names. Nothing in this module knows about models or datasets.

`evaluate()` scores a set of documents once, at one threshold, into an `Evaluation`:
per-document `Counts` and, for every gold mention, whether it was protected. Totals,
slices, confidence intervals and paired comparisons are all read from that.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from piibench.spans import Document, Span, merge_adjacent

if TYPE_CHECKING:
    from piibench.predictions import Run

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


def _name_tokens(text: str) -> list[str]:
    """Lowercased name parts, without initials or a trailing genitive / possessive s."""
    out = []
    for token in re.findall(r"\w[\w\-]*", text.lower()):
        if len(token) == 1:
            continue  # an initial ("A. Schmidt") says nothing about which person it is
        out.append(token)
    return out


def _same_part(a: str, b: str) -> bool:
    """Name parts match, allowing a genitive -s on either side ("Müllers" = "Müller")."""
    return a == b or a == b + "s" or b == a + "s"


def person_clusters(doc: Document) -> list[list[int]]:
    """Group a document's gold mentions into people (indices into `doc.gold`).

    No dataset here marks which mentions belong to the same person, so this is a
    documented heuristic (ANNOTATION.md, "Per-person recall"):

    - mentions with the same name parts are one person ("Anna Müller", "Anna Müllers");
    - full names with the same first and last part are one person
      ("Anna Müller", "Anna Maria Müller");
    - a one-part mention ("Müller", "Anna") joins a full name whose first or last part it
      matches, but only if exactly one such person exists in the document. "Anna" next to
      "Anna Müller" and "Anna Schmidt" stays on its own.
    """
    parts = [_name_tokens(doc.text[g.start : g.end]) for g in doc.gold]
    parent = list(range(len(parts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i: int, j: int) -> None:
        parent[find(i)] = find(j)

    full = [i for i, p in enumerate(parts) if len(p) > 1]
    for i, a in enumerate(parts):
        for j in range(i + 1, len(parts)):
            b = parts[j]
            if not a or not b:
                continue
            same_parts = len(a) == len(b) and all(map(_same_part, a, b))
            same_ends = (
                len(a) > 1 and len(b) > 1 and _same_part(a[0], b[0]) and _same_part(a[-1], b[-1])
            )
            if same_parts or same_ends:
                join(i, j)
    for i, p in enumerate(parts):
        if len(p) != 1:
            continue
        owners = {
            find(j) for j in full if any(_same_part(p[0], x) for x in (parts[j][0], parts[j][-1]))
        }
        if len(owners) == 1:
            join(i, owners.pop())

    groups: dict[int, list[int]] = {}
    for i in range(len(parts)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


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
    gold_persons: int = 0  # see person_clusters()
    protected_persons: int = 0  # every mention of the person protected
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
    return _score_document(doc, raw_preds, threshold)[0]


def _score_document(
    doc: Document, raw_preds: list[Span], threshold: float
) -> tuple[Counts, tuple[bool, ...]]:
    """Counts for one document, and for each gold mention whether it is protected."""
    preds = normalise(raw_preds, doc.text, threshold)
    c = Counts(gold_mentions=len(doc.gold), pred_spans=len(preds), text_chars=len(doc.text))

    protected = []
    for g in doc.gold:
        covered, total = _covered_chars(g, preds, doc.text)
        c.gold_chars += total
        c.covered_gold_chars += covered
        protected.append(covered == total)
    c.protected_mentions = sum(protected)
    people = person_clusters(doc)
    c.gold_persons = len(people)
    c.protected_persons = sum(all(protected[i] for i in person) for person in people)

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
    return c, tuple(protected)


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
        "person_recall": _ratio(c.protected_persons, c.gold_persons),
        "char_recall": _ratio(c.covered_gold_chars, c.gold_chars),
        "overlap_precision": precision,
        "f2": _fbeta(precision, recall, 2.0),
        "f5": _fbeta(precision, recall, 5.0),
        "strict_precision": s_p,
        "strict_recall": s_r,
        "strict_f1": _fbeta(s_p, s_r, 1.0),
        "fp_chars_per_1k": 1000 * _ratio(c.fp_chars, c.text_chars),
        "gold_mentions": c.gold_mentions,
        "gold_persons": c.gold_persons,
        "pred_spans": c.pred_spans,
        "fp_spans": c.pred_spans - c.pred_spans_overlapping_gold,
    }


@dataclass(frozen=True)
class Evaluation:
    """Documents scored at one threshold. All sequences are in the same document order."""

    docs: tuple[Document, ...]
    threshold: float
    counts: tuple[Counts, ...]
    # Per document, per gold mention (in `doc.gold` order): fully masked?
    protected: tuple[tuple[bool, ...], ...]

    @cached_property
    def total(self) -> Counts:
        out = Counts()
        for c in self.counts:
            out = out + c
        return out

    @property
    def metrics(self) -> dict[str, float]:
        return metrics(self.total)

    def subset(self, ids: Iterable[str]) -> Evaluation:
        """The evaluation restricted to documents `ids`, in that order."""
        index = {d.id: k for k, d in enumerate(self.docs)}
        keep = [index[i] for i in ids]
        return Evaluation(
            docs=tuple(self.docs[k] for k in keep),
            threshold=self.threshold,
            counts=tuple(self.counts[k] for k in keep),
            protected=tuple(self.protected[k] for k in keep),
        )

    def by_tag(self) -> dict[str, Evaluation]:
        """One evaluation per document tag (challenge-set slice), sorted by tag."""
        groups: dict[str, list[str]] = {}
        for d in self.docs:
            for tag in d.tags:
                groups.setdefault(tag, []).append(d.id)
        return {tag: self.subset(ids) for tag, ids in sorted(groups.items())}


def evaluate(
    docs: Iterable[Document], preds: dict[str, list[Span]], threshold: float
) -> Evaluation:
    """Score `docs` at `threshold`. A document missing from `preds` has no predictions."""
    docs = tuple(docs)
    scored = [_score_document(d, preds.get(d.id, []), threshold) for d in docs]
    return Evaluation(
        docs=docs,
        threshold=threshold,
        counts=tuple(c for c, _ in scored),
        protected=tuple(p for _, p in scored),
    )


def evaluate_run(run: Run, docs: dict[str, Document], threshold: float | None = None) -> Evaluation:
    """Score the documents a run has predictions for, at its default threshold by default.

    `docs` maps document id to document for the run's dataset.
    """
    t = run.default_threshold if threshold is None else threshold
    return evaluate((docs[i] for i in run.preds), run.preds, t)


def score(docs: list[Document], preds: dict[str, list[Span]], threshold: float) -> dict[str, float]:
    """Metrics of `docs` at one threshold. `preds` maps document id to spans."""
    return evaluate(docs, preds, threshold).metrics
