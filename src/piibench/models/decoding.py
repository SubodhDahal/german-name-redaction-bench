"""Turn per-token labels into character spans. No ML dependencies, fully unit-tested.

Token classifiers label each token with a tag such as `B-private_person` (BIOES scheme)
or `I-GIVENNAME` (BIO scheme). We take the argmax label per token, keep the tokens whose
label is a person label, and join consecutive ones into spans.
"""

from __future__ import annotations

from piibench.spans import Span

_PREFIXES = ("B-", "I-", "E-", "S-", "L-", "U-")


def split_label(label: str) -> tuple[str, str]:
    """Split "B-private_person" into ("B", "private_person"); "O" into ("", "O")."""
    if label[:2] in _PREFIXES:
        return label[0], label[2:]
    return "", label


def tokens_to_spans(
    tokens: list[tuple[int, int, str, float]], person_labels: frozenset[str], text: str
) -> list[Span]:
    """`tokens` are (char_start, char_end, label, probability) in text order.

    A span starts at a B/S tag or at a person token after a non-person token, and ends
    at an E/S tag or at the next non-person token. Its score is the mean token
    probability. Leading/trailing whitespace (some tokenizers include the space before a
    word) is trimmed.
    """
    spans: list[Span] = []
    current: list | None = None  # [start, end, [probabilities]]

    def close() -> None:
        nonlocal current
        if current:
            start, end, probs = current
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if start < end:
                spans.append(Span(start, end, sum(probs) / len(probs)))
        current = None

    for start, end, label, prob in tokens:
        if start == end:  # special tokens such as <s> have empty offsets
            continue
        prefix, base = split_label(label)
        if base not in person_labels:
            close()
            continue
        if current is None or prefix in ("B", "S", "U"):
            close()
            current = [start, end, [prob]]
        else:
            current[1] = end
            current[2].append(prob)
        if prefix in ("E", "S", "L", "U"):
            close()
    close()
    return spans
