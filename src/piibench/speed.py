"""Speed measurements (see CONTEXT.md): how fast a model predicts, one document at a time.

`timed` is the one timing loop. `piibench run` uses it for the seconds saved with every
run, `piibench speed` for speed measurements. Both warm up on the first documents, untimed.

A speed measurement times a model on a fixed sample of one dataset (`piibench speed`,
200 syntriq documents by default). The speed store keeps one JSON file per model and
device, so measuring again replaces the old result:

    <root>/<model>-<device>.json   {"model", "device", "hardware", "dataset", "documents",
                                    "chars_per_second", "p50_ms", "p95_ms", "environment"}

Files written before the environment was recorded lack that field. Union speed is not
measured but worked out from its members' measurements (ensembles.speed).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from piibench import directory
from piibench.datasets import DATASETS
from piibench.models import build, load_configs
from piibench.predictions import RESULTS
from piibench.run import environment, hardware_name, sample
from piibench.spans import Document, Span

Predict = Callable[[str], list[Span]]
# Documents predicted before timing starts (model caches, CUDA kernels, lazy loading).
WARMUP = 5


def timed(predict: Predict, docs: list[Document]) -> Iterator[tuple[Document, list[Span], float]]:
    """Warm up on the first WARMUP documents, then yield (doc, spans, seconds) for each."""
    for d in docs[:WARMUP]:
        predict(d.text)
    for d in docs:
        start = time.perf_counter()
        spans = predict(d.text)
        yield d, spans, time.perf_counter() - start


def statistics(seconds: list[float], chars: list[int]) -> dict[str, float]:
    """Characters per second over all documents, and per-document p50 / p95 in ms."""
    s = np.array(seconds)
    return {
        "chars_per_second": float(sum(chars) / s.sum()) if s.sum() else float("nan"),
        "p50_ms": float(np.percentile(s, 50) * 1000),
        "p95_ms": float(np.percentile(s, 95) * 1000),
    }


class SpeedStore:
    def __init__(self, root: Path):
        self.root = root

    def __repr__(self) -> str:
        return f"SpeedStore({self.root})"

    def save(self, result: dict) -> Path:
        path = self.root / f"{result['model']}-{result['device']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
        return path

    def all(self) -> list[dict]:
        """Every measurement, sorted by file name."""
        return [json.loads(p.read_text()) for p in sorted(self.root.glob("*.json"))]


SPEED_RUNS = SpeedStore(RESULTS / "speed")


def measure(
    name: str,
    predict: Predict,
    docs: list[Document],
    device: str,
    dataset: str,
    store: SpeedStore = SPEED_RUNS,
) -> dict:
    """Time `predict` on `docs` and save the measurement."""
    seconds = [s for _, _, s in timed(predict, docs)]
    result = {
        "model": name,
        "device": device,
        "hardware": hardware_name(device),
        "dataset": dataset,
        "documents": len(docs),
    } | statistics(seconds, [len(d.text) for d in docs])
    result["environment"] = environment(device)
    store.save(result)
    print(f"{name} on {device}: {result['chars_per_second']:,.0f} chars/s")
    return result


def measure_all(
    models: list[str],
    dataset: str,
    device: str,
    limit: int | None,
    with_directory: bool = False,
    store: SpeedStore = SPEED_RUNS,
) -> None:
    """Measure each configured model on a fixed sample of `dataset`.

    With `with_directory`, also the matcher of the largest configured simulated directory
    (directory.py), on the CPU. It is built from the whole dataset, so its size matches
    the quality runs; building it is a one-off and not timed.
    """
    all_docs = DATASETS[dataset].load()
    docs = sample(all_docs, limit)
    configs = load_configs()
    for name in models:
        measure(name, build(configs[name], device), docs, device, dataset, store)
    if with_directory:
        name, matcher = directory.largest_matcher(all_docs)
        measure(name, matcher, docs, "cpu", dataset, store)
