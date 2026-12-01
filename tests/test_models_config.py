"""Tests that need no ML libraries: config consistency and token decoding."""

import importlib.util

import pytest

from piibench.models import load_configs
from piibench.models.decoding import split_label, tokens_to_spans
from piibench.spans import Span

PERSON = frozenset({"private_person"})


def test_every_model_has_an_adapter_file_and_person_labels():
    for name, cfg in load_configs().items():
        assert importlib.util.find_spec(f"piibench.models.{cfg.adapter}"), name
        assert cfg.person_labels, name
        if cfg.adapter.startswith("gliner"):
            assert cfg.person_labels <= set(cfg.query_labels), name


def test_no_title_label_is_mapped_to_person():
    for cfg in load_configs().values():
        assert not {"PREFIX", "TITLE", "prefix", "title"} & cfg.person_labels


def test_revisions_are_pinned():
    for name, cfg in load_configs().items():
        assert cfg.revision and cfg.revision != "main", name


@pytest.mark.parametrize(
    "label, expected",
    [
        ("B-private_person", ("B", "private_person")),
        ("I-SURNAME", ("I", "SURNAME")),
        ("O", ("", "O")),
    ],
)
def test_split_label(label, expected):
    assert split_label(label) == expected


def test_bioes_decoding_with_leading_spaces():
    text = "Hallo Anna Müller und Ben."
    #        0     6    11     18  22
    tokens = [
        (0, 0, "O", 1.0),  # special token
        (0, 5, "O", 0.9),
        (5, 10, "B-private_person", 0.8),  # " Anna" incl. leading space
        (10, 17, "E-private_person", 0.6),
        (17, 21, "O", 0.9),
        (21, 25, "S-private_person", 0.7),
        (25, 26, "O", 0.9),
    ]
    assert tokens_to_spans(tokens, PERSON, text) == [Span(6, 17, 0.7), Span(22, 25, 0.7)]


def test_bio_decoding_starts_new_span_on_b_tag():
    text = "Anna Ben"
    tokens = [(0, 4, "B-GIVENNAME", 1.0), (5, 8, "B-GIVENNAME", 1.0)]
    spans = tokens_to_spans(tokens, frozenset({"GIVENNAME"}), text)
    assert spans == [Span(0, 4), Span(5, 8)]


def test_subword_continuation_without_prefix_joins_span():
    text = "Wiśniewski"
    tokens = [(0, 3, "I-SURNAME", 0.9), (3, 7, "I-SURNAME", 0.8), (7, 10, "I-SURNAME", 0.7)]
    spans = tokens_to_spans(tokens, frozenset({"SURNAME"}), text)
    assert [(s.start, s.end) for s in spans] == [(0, 10)]
