"""The Prediction store: saving, loading and the completeness rule."""

import json

import pytest

from piibench.datasets import DATASETS
from piibench.models import load_configs
from piibench.predictions import PredictionStore
from piibench.spans import Span

CFG = load_configs()["fastino-gliner2-pii-multi"]
CHALLENGE = DATASETS["challenge"]  # no external sources, so no files to hash


def _rows(n):
    return [(f"doc-{i}", [Span(i, i + 5, 0.87654321)], 0.0123456) for i in range(n)]


def test_saved_run_loads_back(tmp_path):
    store = PredictionStore(tmp_path)
    store.save(CFG, "challenge", CHALLENGE, None, {"python": "3.12"}, _rows(3))

    run = store.get(CFG.name, "challenge")
    assert run.complete
    assert run.documents == 3
    assert run.preds == {f"doc-{i}": [Span(i, i + 5, 0.8765)] for i in range(3)}
    assert run.default_threshold == CFG.default_threshold
    assert run.licence == CFG.licence
    assert run.environment == {"python": "3.12"}
    assert run.seconds == pytest.approx(3 * 0.01235)
    assert run.meta["limit"] is None
    assert store.datasets() == ["challenge"]
    assert list(store.runs("challenge")) == [CFG.name]


def test_crash_while_predicting_keeps_the_previous_run(tmp_path):
    store = PredictionStore(tmp_path)
    store.save(CFG, "challenge", CHALLENGE, None, {}, _rows(3))

    def crashing():
        yield from _rows(10)[:2]
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        store.save(CFG, "challenge", CHALLENGE, None, {}, crashing())

    run = store.get(CFG.name, "challenge")
    assert run.complete and run.documents == 3 and len(run.preds) == 3
    assert sorted(p.name for p in (tmp_path / CFG.name).iterdir()) == [
        "challenge.jsonl",
        "challenge.meta.json",
    ]


def test_fewer_rows_than_the_meta_file_records_is_incomplete(tmp_path):
    store = PredictionStore(tmp_path)
    store.save(CFG, "challenge", CHALLENGE, None, {}, _rows(3))
    jsonl = tmp_path / CFG.name / "challenge.jsonl"
    jsonl.write_text("".join(jsonl.read_text().splitlines(keepends=True)[:2]))

    run = store.get(CFG.name, "challenge")
    assert not run.complete
    assert (len(run.preds), run.documents) == (2, 3)


def test_missing_meta_file_is_incomplete_not_an_error(tmp_path):
    out = tmp_path / "some-model"
    out.mkdir()
    (out / "challenge.jsonl").write_text('{"id": "a", "spans": [], "seconds": 0.1}\n')

    run = PredictionStore(tmp_path).get("some-model", "challenge")
    assert not run.complete
    assert run.default_threshold is None and run.documents is None
    assert run.meta == {}


def test_reads_runs_written_before_the_store_existed(tmp_path):
    """Guards the on-disk format: existing GPU runs must keep loading unchanged."""
    out = tmp_path / "fastino-gliner2-pii-multi"
    out.mkdir()
    (out / "challenge.jsonl").write_text(
        '{"id": "full_name-01", "spans": [[18, 33, 0.9844]], "seconds": 0.02118}\n'
        '{"id": "full_name-02", "spans": [[10, 21, 0.9895], [40, 44, 0.31]], "seconds": 0.02}\n'
        '{"id": "negative-01", "spans": [], "seconds": 0.01}\n'
    )
    meta = {
        "model": {"name": "fastino-gliner2-pii-multi", "licence": "Apache-2.0",
                  "default_threshold": 0.5, "max_tokens": 0},
        "dataset": "challenge",
        "documents": 3,
        "limit": None,
        "dataset_sha256": {},
        "environment": {"python": "3.12.16", "cpu": "x86_64"},
    }  # fmt: skip
    (out / "challenge.meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    run = PredictionStore(tmp_path).get("fastino-gliner2-pii-multi", "challenge")
    assert run.complete
    assert run.preds == {
        "full_name-01": [Span(18, 33, 0.9844)],
        "full_name-02": [Span(10, 21, 0.9895), Span(40, 44, 0.31)],
        "negative-01": [],
    }
    assert (run.default_threshold, run.licence) == (0.5, "Apache-2.0")
    assert run.environment == {"python": "3.12.16", "cpu": "x86_64"}


def test_unknown_run_is_none(tmp_path):
    assert PredictionStore(tmp_path).get("nope", "challenge") is None
    assert PredictionStore(tmp_path).datasets() == []
