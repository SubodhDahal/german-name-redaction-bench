"""The Prediction store: where runs are saved and loaded (see CONTEXT.md).

A *run* is one model's raw predictions on one dataset. This module is the only place
that knows how a run is laid out on disk:

    <root>/<model>/<dataset>.jsonl      one line per document: {"id", "spans": [[start, end, score]], "seconds"}
    <root>/<model>/<dataset>.meta.json  model config, dataset hashes, environment, document count

Writes are atomic: both files are written next to their final names and only renamed
into place once every document is done, so a crash never leaves a half-written run
behind (the previous run, if any, stays as it was). On reading, a run is *complete* only
if its meta file exists and the number of predicted documents matches the count the
meta file records. Consumers decide what to do with incomplete runs; the report skips
them.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from piibench.spans import Span

if TYPE_CHECKING:
    from piibench.datasets import Dataset
    from piibench.models import ModelConfig

RESULTS = Path(__file__).parents[2] / "results"

# One predicted document: (document id, spans, seconds the model took on it).
Row = tuple[str, list[Span], float]


@dataclass(frozen=True)
class Run:
    model: str
    dataset: str
    # Document id -> predicted person-name spans, everything above the model's score floor.
    preds: dict[str, list[Span]]
    # Model's operating point (config/models.toml); None if the meta file is missing.
    default_threshold: float | None
    licence: str | None
    environment: dict
    # Documents the run set out to predict (meta file); None if the meta file is missing.
    documents: int | None
    complete: bool
    # The whole meta file, for anything not covered above ({} if missing).
    meta: dict
    # Member models if this run is a union ensemble (ensembles.py), else empty.
    members: tuple[str, ...] = ()
    # Derived from the gold data, not a model (directory.py): never a paired reference.
    simulated: bool = False
    # Seconds the model spent predicting, summed over documents (None for derived runs).
    seconds: float | None = None

    @property
    def models(self) -> tuple[str, ...]:
        """The models behind the run: its members if it is a union, else the model itself."""
        return self.members or (self.model,)

    @property
    def is_model(self) -> bool:
        """One model's own run: not a union, not simulated from the gold data."""
        return not self.members and not self.simulated


class PredictionStore:
    def __init__(self, root: Path):
        self.root = root

    def __repr__(self) -> str:
        return f"PredictionStore({self.root})"

    # ------------------------------------------------------------ writing

    def save(
        self,
        cfg: ModelConfig,
        dataset_name: str,
        dataset: Dataset,
        limit: int | None,
        environment: dict,
        rows: Iterable[Row],
    ) -> Run:
        """Write a run from `rows`, which may be a generator that predicts as it goes.

        If iterating `rows` raises, nothing is written and the exception propagates.
        """
        from piibench.datasets import EXTERNAL, sha256

        jsonl, meta_path = self._paths(cfg.name, dataset_name)
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        tmp_jsonl, tmp_meta = _tmp(jsonl), _tmp(meta_path)
        n = 0
        try:
            with tmp_jsonl.open("w", encoding="utf-8") as f:
                for doc_id, spans, seconds in rows:
                    row = {
                        "id": doc_id,
                        "spans": [[s.start, s.end, round(s.score, 4)] for s in spans],
                    }
                    f.write(json.dumps(row | {"seconds": round(seconds, 5)}) + "\n")
                    n += 1
            meta = {
                "model": dataclasses.asdict(cfg)
                | {
                    "person_labels": sorted(cfg.person_labels),
                    "label_descriptions": dict(cfg.label_descriptions),
                },
                "dataset": dataset_name,
                "documents": n,
                "limit": limit,
                "dataset_sha256": {s.path: sha256(EXTERNAL / s.path) for s in dataset.sources},
                "environment": environment,
            }
            tmp_meta.write_text(json.dumps(meta, indent=2) + "\n")
        except BaseException:
            tmp_jsonl.unlink(missing_ok=True)
            tmp_meta.unlink(missing_ok=True)
            raise
        # Predictions first: if we die between the two renames, the old meta file's
        # document count no longer matches and the run reads as incomplete.
        tmp_jsonl.replace(jsonl)
        tmp_meta.replace(meta_path)
        return self._load(cfg.name, dataset_name)

    # ------------------------------------------------------------ reading

    def datasets(self) -> list[str]:
        """Names of all datasets with at least one run, sorted."""
        return sorted({p.stem for p in self.root.glob("*/*.jsonl")})

    def runs(self, dataset: str) -> dict[str, Run]:
        """Every run on `dataset`, complete or not, by model name (sorted)."""
        return {
            p.parent.name: self._load(p.parent.name, dataset)
            for p in sorted(self.root.glob(f"*/{dataset}.jsonl"))
        }

    def get(self, model: str, dataset: str) -> Run | None:
        jsonl, _ = self._paths(model, dataset)
        return self._load(model, dataset) if jsonl.exists() else None

    def _paths(self, model: str, dataset: str) -> tuple[Path, Path]:
        out = self.root / model
        return out / f"{dataset}.jsonl", out / f"{dataset}.meta.json"

    def _load(self, model: str, dataset: str) -> Run:
        jsonl, meta_path = self._paths(model, dataset)
        preds, seconds = {}, 0.0
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            preds[row["id"]] = [Span(s, e, score) for s, e, score in row["spans"]]
            seconds += row.get("seconds", 0.0)
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        documents = meta.get("documents")
        return Run(
            model=model,
            dataset=dataset,
            preds=preds,
            default_threshold=meta.get("model", {}).get("default_threshold"),
            licence=meta.get("model", {}).get("licence"),
            environment=meta.get("environment", {}),
            documents=documents,
            complete=documents is not None and documents == len(preds),
            meta=meta,
            seconds=seconds,
        )


def _tmp(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


PREDICTIONS = PredictionStore(RESULTS / "predictions")
# CPU passes of the same models and datasets (`piibench run --cpu-pass`), kept so the
# report can give the CPU time of a full pass and check the predictions match the device
# the scored runs used. Never scored.
CPU_RUNS = PredictionStore(RESULTS / "predictions-cpu")
# Dev-split runs of the label selection (`piibench labels`), kept apart from the benchmark.
LABEL_RUNS = PredictionStore(RESULTS / "labels" / "predictions")
