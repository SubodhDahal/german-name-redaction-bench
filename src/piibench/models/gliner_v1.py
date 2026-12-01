"""Adapter for GLiNER (v1) zero-shot models.

Used for: NVIDIA GLiNER-PII, urchade/gliner_multi_pii-v1.

The model is asked for all `query_labels` (config/label_map.toml) and we keep the spans
whose label is a person label.
"""

from __future__ import annotations

from gliner import GLiNER
from huggingface_hub import snapshot_download

from piibench.models import SCORE_FLOOR, ModelConfig
from piibench.spans import Span


class Model:
    def __init__(self, cfg: ModelConfig, device: str):
        self.cfg = cfg
        path = snapshot_download(cfg.hf_id, revision=cfg.revision)
        self.model = GLiNER.from_pretrained(path).to(device)
        self.model.eval()

    def __call__(self, text: str) -> list[Span]:
        entities = self.model.predict_entities(
            text, list(self.cfg.query_labels), threshold=SCORE_FLOOR
        )
        return [
            Span(e["start"], e["end"], e["score"])
            for e in entities
            if e["label"] in self.cfg.person_labels
        ]
