import json
import math

import pytest
from helpers import doc, pred

from piibench import report, stats
from piibench.datasets import challenge
from piibench.spans import Span


def test_recall_at_precision_picks_best_qualifying_threshold():
    curve = [
        {"threshold": 0.1, "leak_free_recall": 0.95, "overlap_precision": 0.80},
        {"threshold": 0.5, "leak_free_recall": 0.90, "overlap_precision": 0.91},
        {"threshold": 0.9, "leak_free_recall": 0.70, "overlap_precision": 0.99},
    ]
    assert stats.recall_at_precision(curve, 0.9) == 0.90
    assert math.isnan(stats.recall_at_precision(curve, 0.999))


def test_bootstrap_ci_contains_point_estimate_and_is_degenerate_when_perfect():
    docs = [doc(f"Hallo [[Name{i}]]", id=str(i)) for i in range(50)]
    preds = {d.id: pred(d, d.text[d.gold[0].start : d.gold[0].end]) for d in docs}
    ci = stats.bootstrap_ci(stats.per_document_counts(docs, preds, 0.5))
    assert ci["leak_free_recall"] == (1.0, 1.0)

    half = {d.id: preds[d.id] if i % 2 else [] for i, d in enumerate(docs)}
    lo, hi = stats.bootstrap_ci(stats.per_document_counts(docs, half, 0.5))["leak_free_recall"]
    assert lo < 0.5 < hi


def test_sweep_is_monotone_in_recall():
    d = doc("[[Anna]] und [[Ben]] und [[Cem]]")
    preds = {"d": [Span(s.start, s.end, score) for s, score in zip(d.gold, (0.2, 0.5, 0.9))]}
    recalls = [p["leak_free_recall"] for p in stats.sweep([d], preds)]
    assert recalls == sorted(recalls, reverse=True)
    assert recalls[0] == 1.0


def test_report_end_to_end_with_oracle_model(tmp_path, monkeypatch):
    """A model that returns exactly the gold spans must score 100% everywhere."""
    monkeypatch.setattr(report, "PREDICTIONS", tmp_path / "predictions")
    monkeypatch.setattr(report, "SPEED", tmp_path / "speed")
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    out = tmp_path / "predictions" / "oracle"
    out.mkdir(parents=True)
    docs = challenge.load()
    with (out / "challenge.jsonl").open("w") as f:
        for d in docs:
            spans = [[s.start, s.end, 1.0] for s in d.gold]
            f.write(json.dumps({"id": d.id, "spans": spans, "seconds": 0.01}) + "\n")
    meta = {"model": {"default_threshold": 0.5, "licence": "test"}, "environment": {}}
    (out / "challenge.meta.json").write_text(json.dumps(meta))

    summary = report.collect()
    m = summary["datasets"]["challenge"]["oracle"]["metrics"]
    assert m["leak_free_recall"] == 1.0
    assert m["overlap_precision"] == 1.0
    assert m["strict_f1"] == 1.0
    assert m["fp_chars_per_1k"] == 0.0
    md = report.markdown(summary)
    assert "| oracle | **100.0**" in md
    pytest.importorskip("matplotlib")
    report.write(summary)
    assert (tmp_path / "charts" / "challenge-slices.png").exists()


def test_report_slices_english_challenge_set(tmp_path, monkeypatch):
    """challenge-en is reported per slice, like the German challenge set."""
    monkeypatch.setattr(report, "PREDICTIONS", tmp_path / "predictions")
    monkeypatch.setattr(report, "SPEED", tmp_path / "speed")
    out = tmp_path / "predictions" / "oracle"
    out.mkdir(parents=True)
    docs = challenge.load(challenge.EN_PATH)
    with (out / "challenge-en.jsonl").open("w") as f:
        for d in docs:
            spans = [[s.start, s.end, 1.0] for s in d.gold]
            f.write(json.dumps({"id": d.id, "spans": spans, "seconds": 0.01}) + "\n")
    meta = {"model": {"default_threshold": 0.5, "licence": "test"}, "environment": {}}
    (out / "challenge-en.meta.json").write_text(json.dumps(meta))

    result = report.collect()["datasets"]["challenge-en"]["oracle"]
    assert result["metrics"]["strict_f1"] == 1.0
    assert result["slices"]["possessive"]["leak_free_recall"] == 1.0
    assert result["slices"]["english_word_negative"]["fp_spans"] == 0
