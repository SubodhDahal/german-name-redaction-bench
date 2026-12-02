"""Review sheets for the challenge sets: export, apply, agreement."""

import json
from pathlib import Path

import pytest

openpyxl = pytest.importorskip("openpyxl")

from piibench import review
from piibench.datasets import challenge
from piibench.predictions import PredictionStore

DE = [
    {"id": "a-01", "slice": "full_name", "text": "Termin mit Frau [[Dr. Anna Müller]] am 14.05."},
    {"id": "a-02", "slice": "full_name", "text": "Guten Tag [[Jonas Weber]], danke."},
    {"id": "a-03", "slice": "common_noun_negative", "text": "Der Koch hat heute frei."},
]
EN = [{"id": "e-01", "slice": "possessive", "text": "[[Jürgen's]] laptop is broken."}]
# export() reads leak hints from saved runs; these tests have none.
NO_RUNS = PredictionStore(Path("/nonexistent"))


@pytest.fixture
def sets(tmp_path, monkeypatch):
    paths = {}
    for name, rows in (("German", DE), ("English", EN)):
        p = tmp_path / f"{name}.jsonl"
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        paths[name] = p
    monkeypatch.setattr(review, "SETS", paths)
    monkeypatch.setattr(review, "REVIEW_DIR", tmp_path / "review")
    monkeypatch.setattr(review, "FIRST", tmp_path / "review" / "first.xlsx")
    monkeypatch.setattr(review, "SECOND", tmp_path / "review" / "second.xlsx")
    monkeypatch.setattr(review, "SECOND_PER_SET", 1)
    return paths


def _fill(path, verdicts):
    """verdicts: {(sheet, id): (verdict, corrected)}"""
    wb = openpyxl.load_workbook(path)
    wb["How to review"]["B3"] = "Test Reviewer"
    for (sheet, doc_id), (verdict, corrected) in verdicts.items():
        ws = wb[sheet]
        for row in ws.iter_rows(min_row=2):
            if row[0].value == doc_id:
                row[5].value, row[6].value = verdict, corrected
    wb.save(path)


def test_rule_checks_find_title_and_possessive_inside_brackets():
    assert "title inside brackets: [[Dr. Anna Müller]]" in review.rule_checks(DE[0])
    assert "possessive 's inside brackets: [[Jürgen's]]" in review.rule_checks(EN[0])
    assert review.rule_checks(DE[1]) == []
    assert review.rule_checks(DE[2]) == []  # a negative text without a name is fine


def test_rule_checks_tell_email_from_chat_mention():
    email = {"slice": "x", "text": "Bitte an jana.[[schulz]]@firma.de schreiben."}
    chat = {"slice": "x", "text": "@[[Jana Schulz]] can you look?"}
    assert any("e-mail" in h for h in review.rule_checks(email))
    assert not any("e-mail" in h for h in review.rule_checks(chat))


def test_export_refuses_to_overwrite(sets):
    review.export(store=NO_RUNS)
    with pytest.raises(FileExistsError):
        review.export(store=NO_RUNS)


def test_apply_writes_fixes_and_drops(sets):
    review.export(store=NO_RUNS)
    _fill(review.FIRST, {
        ("German", "a-01"): ("FIX", "Termin mit Frau Dr. [[Anna Müller]] am 14.05."),
        ("German", "a-02"): ("OK", None),
        ("German", "a-03"): ("DROP", None),
        ("English", "e-01"): ("fix", "[[Jürgen]]'s laptop is broken."),  # case doesn't matter
    })  # fmt: skip
    result = review.apply()
    assert result["_meta"]["reviewer"] == "Test Reviewer"
    de = challenge.read_rows(sets["German"])
    assert [r["id"] for r in de] == ["a-01", "a-02"]
    assert de[0]["text"] == "Termin mit Frau Dr. [[Anna Müller]] am 14.05."
    assert challenge.read_rows(sets["English"])[0]["text"] == "[[Jürgen]]'s laptop is broken."


def test_apply_changes_nothing_if_any_row_is_invalid(sets):
    review.export(store=NO_RUNS)
    before = sets["German"].read_text()
    _fill(review.FIRST, {
        ("German", "a-01"): ("FIX", "Termin mit Frau Dr. [[Anna Müller am 14.05."),  # bad markup
        ("German", "a-02"): ("FIX", None),  # FIX without a correction
        ("German", "a-03"): ("OK", None),
        ("English", "e-01"): ("OK", None),
    })  # fmt: skip
    with pytest.raises(ValueError, match="unbalanced markup") as err:
        review.apply()
    assert "a-02: FIX without a changed corrected text" in str(err.value)
    assert sets["German"].read_text() == before


def test_apply_requires_every_verdict_unless_partial(sets):
    review.export(store=NO_RUNS)
    _fill(review.FIRST, {("German", "a-02"): ("OK", None)})
    with pytest.raises(ValueError, match="no verdict"):
        review.apply()
    assert review.apply(partial=True)["German.jsonl"]["not reviewed"] == 2


def test_agreement_counts_verdicts_and_names(sets):
    review.export(store=NO_RUNS)
    picked = {
        sheet: [
            r[0].value for r in openpyxl.load_workbook(review.SECOND)[sheet].iter_rows(min_row=2)
        ]
        for sheet in ("German", "English")
    }
    # both reviewers agree on everything the second one saw
    same = {(s, i): ("OK", None) for s, ids in picked.items() for i in ids}
    _fill(review.FIRST, same)
    _fill(review.SECOND, same)
    r = review.agreement()
    assert r["texts"] == 2 and r["verdict_agreement"] == 1.0 and r["name_f1"] == 1.0


def test_cohen_kappa():
    assert review.cohen_kappa(["OK", "FIX", "OK", "OK"], ["OK", "FIX", "OK", "OK"]) == 1.0
    assert review.cohen_kappa(["OK", "FIX"], ["FIX", "OK"]) == pytest.approx(-1.0)
