import json

import pytest

from piibench.datasets import DATASETS, EXTERNAL, ai4privacy, challenge, germeval, syntriq


def names(doc):
    return [doc.text[s.start : s.end] for s in doc.gold]


def test_germeval_bio_to_spans():
    tokens = [
        ("Laut", "O"), ("Angela", "B-PER"), ("Merkel", "I-PER"), ("und", "O"),
        ("Kohl", "B-PER"), ("Schröder", "B-PER"), ("war", "O"), ("die", "O"),
        ("Kohl-Ära", "B-PERpart"), ("vorbei", "O"),
    ]  # fmt: skip
    doc = germeval.to_document("x", tokens)
    assert doc.text.startswith("Laut Angela Merkel und")
    assert names(doc) == ["Angela Merkel", "Kohl", "Schröder"]


def test_syntriq_keeps_only_person(tmp_path):
    row = {
        "id": "a", "style": "förmlich und sachlich", "text": "Frau Anna Becker, a@b.de",
        "entities": [
            {"start": 5, "end": 16, "label": "PERSON"},
            {"start": 18, "end": 24, "label": "EMAIL_ADDRESS"},
        ],
    }  # fmt: skip
    (tmp_path / "syntriq").mkdir()
    (tmp_path / syntriq.FILE).write_text(json.dumps(row) + "\n")
    [doc] = syntriq.load(tmp_path)
    assert names(doc) == ["Anna Becker"]
    assert doc.tags == ("formal",)


def test_ai4privacy_merges_given_and_surname(tmp_path):
    row = {
        "uid": 1, "source_text": "Dr. Lea Wolf, Wolfgang",
        "privacy_mask": [
            {"label": "TITLE", "start": 0, "end": 3},
            {"label": "GIVENNAME", "start": 4, "end": 7},
            {"label": "SURNAME", "start": 8, "end": 12},
            {"label": "GIVENNAME", "start": 14, "end": 22},
        ],
    }  # fmt: skip
    (tmp_path / "ai4privacy").mkdir()
    (tmp_path / ai4privacy.FILE).write_text(json.dumps(row) + "\n")
    [doc] = ai4privacy.load(tmp_path)
    assert names(doc) == ["Lea Wolf", "Wolfgang"]


@pytest.mark.parametrize("name", sorted(DATASETS))
def test_real_dataset_gold_spans_are_clean(name):
    """Every gold name is non-empty and has no surrounding whitespace."""
    ds = DATASETS[name]
    if any(not (EXTERNAL / s.path).exists() for s in ds.sources):
        pytest.skip("not downloaded; run `piibench fetch`")
    docs = ds.load()
    assert docs
    assert len({d.id for d in docs}) == len(docs), "document ids must be unique"
    for doc in docs:
        for n in names(doc):
            assert n and n == n.strip(), (doc.id, n)


def test_challenge_markup_across_line_break():
    from piibench.datasets.challenge import parse_markup

    text, [span] = parse_markup("Frau [[Anna Mül-\nler]],")
    assert text == "Frau Anna Mül-\nler,"
    assert text[span.start : span.end] == "Anna Mül-\nler"


def test_english_challenge_set_loads():
    from piibench.datasets.challenge import EN_PATH, load

    docs = load(EN_PATH)
    assert len({d.id for d in docs}) == len(docs)
    assert all(d.tags for d in docs)
    # Possessive clitics stay outside the gold span (ANNOTATION.md).
    for d in docs:
        for g in d.gold:
            assert not d.text[g.start : g.end].endswith(("'s", "’s"))


def test_every_challenge_slice_is_described_and_every_negative_slice_is_used():
    used = {r["slice"] for path in (challenge.DEFAULT_PATH, challenge.EN_PATH)
            for r in challenge.read_rows(path)}  # fmt: skip
    assert used <= set(challenge.slice_descriptions())
    assert challenge.NEGATIVE_SLICES <= used


def test_challenge_rows_round_trip(tmp_path):
    rows = [{"id": "x-01", "slice": "full_name", "text": "Grüße an [[Jürgen Weiß]]"}]
    path = tmp_path / "set.jsonl"
    challenge.write_rows(path, rows)
    assert "Jürgen" in path.read_text(encoding="utf-8")  # not \u-escaped: stays reviewable
    assert challenge.read_rows(path) == rows
    [d] = challenge.load(path)
    assert d.text[d.gold[0].start : d.gold[0].end] == "Jürgen Weiß"
