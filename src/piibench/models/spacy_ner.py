"""Adapter for spaCy pipelines. Used for: de_core_news_lg, en_core_web_lg.

spaCy's NER gives no confidence scores, so every span gets 1.0 and the threshold sweep
is flat for this model. It runs on CPU regardless of `device`.
"""

from __future__ import annotations

import spacy

from piibench.models import ModelConfig
from piibench.spans import Span


class Model:
    def __init__(self, cfg: ModelConfig, device: str):
        self.cfg = cfg
        installed = spacy.util.get_package_version(cfg.hf_id)
        if installed != cfg.revision:
            raise RuntimeError(f"{cfg.hf_id} {installed} installed, {cfg.revision} pinned")
        self.nlp = spacy.load(cfg.hf_id)

    def __call__(self, text: str) -> list[Span]:
        return [
            Span(e.start_char, e.end_char, 1.0)
            for e in self.nlp(text).ents
            if e.label_ in self.cfg.person_labels
        ]
