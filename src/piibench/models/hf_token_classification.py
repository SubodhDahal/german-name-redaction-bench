"""Adapter for Hugging Face token-classification models.

Used for: OpenAI Privacy Filter, OpenMed multilingual v2, Piiranha v1.

We decode with a plain per-token argmax (see decoding.py) for all three, so they are
treated identically. Note: OpenAI ships an optional Viterbi decoder with calibrated
transition scores in its own `opf` tool; it is not used here, which may slightly
understate the OpenAI and OpenMed models.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from piibench.models import ModelConfig
from piibench.models.decoding import tokens_to_spans
from piibench.spans import Span


class Model:
    def __init__(self, cfg: ModelConfig, device: str):
        self.cfg = cfg
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.revision)
        self.model = AutoModelForTokenClassification.from_pretrained(
            cfg.hf_id, revision=cfg.revision
        ).to(device)
        self.model.eval()
        self.id2label = self.model.config.id2label

    @torch.no_grad()
    def __call__(self, text: str) -> list[Span]:
        enc = self.tokenizer(text, return_offsets_mapping=True, return_tensors="pt")
        n_tokens = enc["input_ids"].shape[1]
        if self.cfg.max_tokens and n_tokens > self.cfg.max_tokens:
            raise ValueError(
                f"{self.cfg.name}: window has {n_tokens} tokens, limit is "
                f"{self.cfg.max_tokens}; lower max_chars in config/models.toml"
            )
        offsets = enc.pop("offset_mapping")[0].tolist()
        logits = self.model(**enc.to(self.device)).logits[0]
        probs, ids = logits.softmax(-1).max(-1)
        tokens = [
            (start, end, self.id2label[i], p)
            for (start, end), i, p in zip(offsets, ids.tolist(), probs.tolist(), strict=True)
        ]
        return tokens_to_spans(tokens, self.cfg.person_labels, text)
