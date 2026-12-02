"""Hand-checked cases for every rule in ANNOTATION.md."""

import math

import pytest
from helpers import doc, pred

from piibench.predictions import Run
from piibench.scoring import (
    Counts,
    count,
    evaluate,
    evaluate_run,
    metrics,
    person_clusters,
    score,
    strip_titles,
)
from piibench.spans import Document, Span, merge_adjacent


def test_perfect_prediction():
    d = doc("Sehr geehrte Frau [[Anna Müller]],")
    m = score([d], {"d": pred(d, "Anna Müller")}, threshold=0.5)
    assert m["leak_free_recall"] == 1.0
    assert m["overlap_precision"] == 1.0
    assert m["strict_f1"] == 1.0
    assert m["fp_chars_per_1k"] == 0.0


def test_half_masked_name_is_a_leak():
    d = doc("Sehr geehrte Frau [[Anna Müller]],")
    m = score([d], {"d": pred(d, "Anna")}, threshold=0.5)
    assert m["leak_free_recall"] == 0.0
    assert m["char_recall"] == pytest.approx(4 / 10)  # "AnnaMüller" without the space
    assert m["overlap_precision"] == 1.0  # the prediction did hit a name


def test_first_and_last_name_predicted_separately_are_merged():
    d = doc("Sehr geehrte Frau [[Anna Müller]],")
    m = score([d], {"d": pred(d, "Anna", "Müller")}, threshold=0.5)
    assert m["leak_free_recall"] == 1.0
    assert m["pred_spans"] == 1
    assert m["strict_f1"] == 1.0


def test_title_in_prediction_is_not_penalised():
    d = doc("Termin mit Frau Dr. [[Anna Müller]] am Montag.")
    m = score([d], {"d": pred(d, "Frau Dr. Anna Müller")}, threshold=0.5)
    assert m["leak_free_recall"] == 1.0
    assert m["overlap_precision"] == 1.0
    assert m["strict_f1"] == 1.0  # titles are stripped before strict matching
    assert m["fp_chars_per_1k"] > 0  # but the extra characters are visible as over-redaction


def test_title_only_prediction_is_a_false_positive():
    d = doc("Termin mit Frau Dr. [[Anna Müller]] am Montag.")
    m = score([d], {"d": pred(d, "Dr.")}, threshold=0.5)
    assert m["leak_free_recall"] == 0.0
    assert m["overlap_precision"] == 0.0
    assert m["strict_precision"] == 0.0


def test_common_noun_false_positive():
    d = doc("Der Koch hat heute frei, aber Herr [[Koch]] ist da.")
    m = score([d], {"d": pred(d, "Koch")}, threshold=0.5)  # first "Koch" = the cook
    assert m["leak_free_recall"] == 0.0
    assert m["overlap_precision"] == 0.0


def test_threshold_drops_low_confidence_predictions():
    d = doc("Hallo [[Jana]],")
    preds = {"d": pred(d, "Jana", score=0.3)}
    assert score([d], preds, threshold=0.5)["leak_free_recall"] == 0.0
    assert score([d], preds, threshold=0.2)["leak_free_recall"] == 1.0


def test_document_without_names_has_undefined_recall():
    d = doc("Der Wolf lebt im Wald.")
    m = score([d], {"d": pred(d, "Wolf")}, threshold=0.5)
    assert math.isnan(m["leak_free_recall"])
    assert m["overlap_precision"] == 0.0


def test_f2_weights_recall_more_than_precision():
    # 2 gold names, both found, plus 2 false positives: P = 0.5, R = 1.0
    d = doc("Der Koch und der Bauer treffen Herrn [[Koch]] und Frau [[Bauer]].")
    preds = pred(d, "Koch", "Bauer")  # the common nouns
    preds += [Span(s.start, s.end) for s in d.gold]
    m = score([d], {"d": preds}, threshold=0.5)
    assert m["overlap_precision"] == 0.5
    assert m["leak_free_recall"] == 1.0
    assert m["f2"] == pytest.approx(5 * 0.5 * 1.0 / (4 * 0.5 + 1.0))


def test_counts_are_additive_across_documents():
    a = doc("Hallo [[Jana]],", id="a")
    b = doc("Hallo [[Ben]],", id="b")
    preds = {"a": pred(a, "Jana"), "b": []}
    total = count(a, preds["a"], 0.5) + count(b, preds["b"], 0.5)
    assert metrics(total) == score([a, b], preds, 0.5)
    assert metrics(total)["leak_free_recall"] == 0.5


@pytest.mark.parametrize(
    "fragment, expected",
    [
        ("Frau Dr. Anna Müller", "Anna Müller"),
        ("Herrn Prof. Dr. med. Anna Müller,", "Anna Müller"),
        ("Jana K.", "Jana K."),
        ("Anna Müller.", "Anna Müller"),
        ("Frau", None),
        ("Dipl.-Ing. Rainer Busch", "Rainer Busch"),
        ("Ms. Becker", "Becker"),
        ("Mr Schmidt", "Schmidt"),
        ("Jürgen's", "Jürgen"),
        ("Ahmed’s", "Ahmed"),
        ("Mr. Kraus'", "Kraus"),
        ("@Jana Schulz", "Jana Schulz"),
        ("Hans", "Hans"),
    ],
)
def test_strip_titles(fragment, expected):
    text = f"x {fragment} y"
    start = text.index(fragment)
    out = strip_titles(Span(start, start + len(fragment)), text)
    assert (text[out.start : out.end] if out else None) == expected


def test_merge_adjacent_keeps_lowest_score():
    text = "Anna Müller, Ben"
    merged = merge_adjacent([Span(0, 4, 0.9), Span(5, 11, 0.6), Span(13, 16, 0.8)], text)
    assert merged == [Span(0, 11, 0.6), Span(13, 16, 0.8)]


def test_strict_mode_agrees_with_nervaluate():
    """Cross-check our strict scores against an independent implementation."""
    nervaluate = pytest.importorskip("nervaluate")
    d = doc("[[Anna Müller]] schreibt an [[Ben]] und Frau [[Koch]] wegen Herrn [[Wolf]].")
    preds = pred(d, "Anna Müller", "Ben und", "Wolf") + pred(
        d, "wegen"
    )  # not adjacent to any other prediction
    ours = score([d], {"d": preds}, threshold=0.5)

    def as_dicts(spans):  # nervaluate uses inclusive end offsets
        return [{"label": "PER", "start": s.start, "end": s.end - 1} for s in spans]

    ev = nervaluate.Evaluator([as_dicts(d.gold)], [as_dicts(preds)], tags=["PER"])
    strict = ev.evaluate()["overall"]["strict"]
    assert ours["strict_precision"] == pytest.approx(strict.precision)
    assert ours["strict_recall"] == pytest.approx(strict.recall)


# ---------------------------------------------------------------- per-person recall


def _people(marked: str) -> list[list[str]]:
    d = doc(marked)
    return sorted(
        sorted(d.text[d.gold[i].start : d.gold[i].end] for i in group)
        for group in person_clusters(d)
    )


def test_person_clusters_join_full_name_surname_and_genitive():
    assert _people(
        "Frau [[Anna Müller]] schreibt. Frau [[Müller]] ruft an. [[Müllers]] Antrag, [[Ben Koch]]."
    ) == [["Anna Müller", "Müller", "Müllers"], ["Ben Koch"]]


def test_person_clusters_join_first_name_and_initials():
    assert _people("[[Jana Schulz]] und [[J. Schulz]]; Gruß, [[Jana]]") == [
        ["J. Schulz", "Jana", "Jana Schulz"]
    ]


def test_person_clusters_leave_ambiguous_first_name_alone():
    assert _people("[[Anna Müller]] und [[Anna Schmidt]]. Danke, [[Anna]]") == [
        ["Anna"],
        ["Anna Müller"],
        ["Anna Schmidt"],
    ]


def test_one_leaked_mention_leaks_the_person():
    d = doc("Frau [[Anna Wolf]] kommt. Später ruft [[Wolf]] an. Auch [[Ben Koch]].")
    m = score([d], {"d": pred(d, "Anna Wolf", "Ben Koch")}, threshold=0.5)
    assert m["leak_free_recall"] == pytest.approx(2 / 3)
    assert m["gold_persons"] == 2
    assert m["person_recall"] == pytest.approx(1 / 2)


def test_f5_weights_recall_more_than_f2():
    d = doc("[[Anna]] und [[Ben]], der Koch und die Wolf-Gruppe")
    m = score([d], {"d": pred(d, "Anna", "Ben", "Koch", "Wolf")}, threshold=0.5)
    assert m["overlap_precision"] == 0.5
    assert m["leak_free_recall"] == 1.0
    assert m["f2"] < m["f5"] < 1.0
    assert m["f5"] == pytest.approx(26 * 0.5 / (25 * 0.5 + 1))


# ---------------------------------------------------------------- Evaluation


def _tagged(marked, id, tag):
    d = doc(marked, id=id)
    return Document(id=d.id, text=d.text, gold=d.gold, tags=(tag,))


def test_evaluation_records_which_mentions_are_protected():
    d = doc("[[Anna Müller]] und [[Ben Koch]] und [[Ute]]")
    ev = evaluate([d], {"d": pred(d, "Anna Müller", "Ben")}, 0.5)
    assert ev.protected == ((True, False, False),)
    assert ev.metrics == score([d], {"d": pred(d, "Anna Müller", "Ben")}, 0.5)


def test_evaluation_subset_keeps_the_requested_order_and_by_tag_groups():
    a = _tagged("Hallo [[Jana]]", "a", "first_name")
    b = _tagged("Der Koch kommt.", "b", "common_noun_negative")
    c = _tagged("Herr [[Wolf]] ruft an.", "c", "first_name")
    ev = evaluate([a, b, c], {"a": pred(a, "Jana"), "b": pred(b, "Koch")}, 0.5)

    assert [d.id for d in ev.subset(["c", "a"]).docs] == ["c", "a"]
    assert ev.subset(["c", "a"]).protected == ((False,), (True,))
    groups = ev.by_tag()
    assert list(groups) == ["common_noun_negative", "first_name"]
    assert groups["first_name"].metrics["leak_free_recall"] == 0.5
    assert groups["common_noun_negative"].metrics["fp_spans"] == 1
    assert ev.total == sum((g.total for g in groups.values()), Counts())


def test_evaluate_run_scores_only_the_documents_the_run_covers():
    a, b = doc("Hallo [[Jana]]", id="a"), doc("Hallo [[Ben]]", id="b")
    run = Run(
        model="m", dataset="x", preds={"a": [Span(6, 10, 0.4)]}, default_threshold=0.5,
        licence=None, environment={}, documents=1, complete=True, meta={},
    )  # fmt: skip
    docs = {"a": a, "b": b}
    assert [d.id for d in evaluate_run(run, docs).docs] == ["a"]
    assert evaluate_run(run, docs).metrics["leak_free_recall"] == 0.0  # 0.4 < 0.5
    assert evaluate_run(run, docs, threshold=0.3).metrics["leak_free_recall"] == 1.0
