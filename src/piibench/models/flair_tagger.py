"""Adapter for Flair sequence taggers. Used for: flair/ner-german-large, flair/ner-english-large.

Needs its own environment (`uv run --extra flair ...`) because Flair requires
transformers<5. The model file is downloaded at the pinned revision.
"""

from __future__ import annotations

import flair
import torch
from flair.data import Sentence
from flair.models import SequenceTagger
from huggingface_hub import hf_hub_download

from piibench.models import ModelConfig
from piibench.spans import Span


class Model:
    def __init__(self, cfg: ModelConfig, device: str):
        self.cfg = cfg
        flair.device = torch.device(device)
        path = hf_hub_download(cfg.hf_id, "pytorch_model.bin", revision=cfg.revision)
        self.tagger = SequenceTagger.load(path)

    def __call__(self, text: str) -> list[Span]:
        sentence = Sentence(text)
        self.tagger.predict(sentence)
        return [
            Span(s.start_position, s.end_position, s.score)
            for s in sentence.get_spans("ner")
            if s.tag in self.cfg.person_labels
        ]
