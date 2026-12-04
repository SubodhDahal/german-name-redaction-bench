import json
import math

from helpers import doc

from piibench import speed


def test_timed_warms_up_untimed_then_times_every_document():
    docs = [doc(f"Hallo [[Name{i}]]", id=str(i)) for i in range(8)]
    calls = []

    def predict(text):
        calls.append(text)
        return []

    out = list(speed.timed(predict, docs))
    assert [d.id for d, _, _ in out] == [d.id for d in docs]
    assert len(calls) == speed.WARMUP + len(docs)
    assert all(seconds >= 0 for _, _, seconds in out)


def test_statistics_combine_characters_and_seconds():
    s = speed.statistics([0.1, 0.3], [100, 300])
    assert s["chars_per_second"] == 1000.0
    assert math.isclose(s["p50_ms"], 200.0)


def test_store_keeps_one_measurement_per_model_and_device(tmp_path):
    store = speed.SpeedStore(tmp_path)
    base = {"model": "m", "device": "cpu", "chars_per_second": 1.0}
    store.save(base)
    store.save(base | {"chars_per_second": 2.0})
    store.save(base | {"device": "cuda:0"})
    assert [(r["device"], r["chars_per_second"]) for r in store.all()] == [
        ("cpu", 2.0),
        ("cuda:0", 1.0),
    ]


def test_store_reads_measurements_written_before_the_environment_was_recorded(tmp_path):
    old = {"model": "m", "device": "cpu", "hardware": "x", "dataset": "syntriq",
           "documents": 200, "chars_per_second": 5.0, "p50_ms": 1.0, "p95_ms": 2.0}  # fmt: skip
    (tmp_path / "m-cpu.json").write_text(json.dumps(old))
    assert speed.SpeedStore(tmp_path).all() == [old]
