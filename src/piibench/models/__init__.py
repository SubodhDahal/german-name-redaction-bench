"""Model registry: reads config/models.toml and config/label_map.toml.

Every adapter is a callable `text -> list[Span]` that returns **person-name spans only**,
with a confidence score. Adapters return everything above a low floor threshold; the
scorer applies the real threshold, so one run supports the whole threshold sweep.

Adapter modules are imported lazily, so you only need the dependencies of the models you
actually run (see the `extra` field in models.toml).
"""

from __future__ import annotations

import importlib
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from piibench.chunking import predict_chunked
from piibench.spans import Span

CONFIG = Path(__file__).parents[3] / "config"

# Zero-shot models return spans down to this confidence; the sweep starts here.
SCORE_FLOOR = 0.1


@dataclass(frozen=True)
class ModelConfig:
    name: str
    adapter: str
    hf_id: str
    revision: str
    licence: str
    max_chars: int
    default_threshold: float
    extra: str
    person_labels: frozenset[str]
    query_labels: tuple[str, ...] = ()
    max_tokens: int = 0
    # GLiNER2 only: (label, description) pairs, passed to the model with the labels.
    label_descriptions: tuple[tuple[str, str], ...] = ()


def load_configs() -> dict[str, ModelConfig]:
    models = tomllib.loads((CONFIG / "models.toml").read_text(encoding="utf-8"))
    labels = tomllib.loads((CONFIG / "label_map.toml").read_text(encoding="utf-8"))
    if set(models) != set(labels):
        raise ValueError(f"models.toml and label_map.toml disagree: {set(models) ^ set(labels)}")
    return {
        name: ModelConfig(
            name=name,
            person_labels=frozenset(labels[name]["person_labels"]),
            query_labels=tuple(labels[name].get("query_labels", ())),
            label_descriptions=tuple(labels[name].get("descriptions", {}).items()),
            **m,
        )
        for name, m in models.items()
    }


def build(cfg: ModelConfig, device: str) -> Callable[[str], list[Span]]:
    """Load a model and return `predict(text) -> person spans`, chunked if needed."""
    module = importlib.import_module(f"piibench.models.{cfg.adapter}")
    model = module.Model(cfg, device)
    if not cfg.max_chars:
        return model
    return lambda text: predict_chunked(
        text, model, cfg.max_chars, overlap=min(100, cfg.max_chars // 4)
    )
