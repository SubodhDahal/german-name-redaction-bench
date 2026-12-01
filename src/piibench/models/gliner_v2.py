"""Adapter for GLiNER2 zero-shot models. Used for: fastino/gliner2-privacy-filter-PII-multi.

The model is asked for all `query_labels` (config/label_map.toml) and we keep the spans
whose label is a person label.
"""

from __future__ import annotations

from gliner2 import GLiNER2
from huggingface_hub import snapshot_download

from piibench.models import SCORE_FLOOR, ModelConfig
from piibench.spans import Span


class Model:
    def __init__(self, cfg: ModelConfig, device: str):
        self.cfg = cfg
        path = snapshot_download(cfg.hf_id, revision=cfg.revision)
        self.model = GLiNER2.from_pretrained(path).to(device)
        self.model.eval()

    def __call__(self, text: str) -> list[Span]:
        result = self.model.extract_entities(
            text,
            list(self.cfg.query_labels),
            threshold=SCORE_FLOOR,
            include_confidence=True,
            include_spans=True,
        )
        # {"entities": {label: [{"text", "confidence", "start", "end"}, ...]}}
        return [
            Span(e["start"], e["end"], e["confidence"])
            for label, found in result["entities"].items()
            if label in self.cfg.person_labels
            for e in found
        ]
