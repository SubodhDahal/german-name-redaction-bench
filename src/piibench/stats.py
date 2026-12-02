"""Confidence intervals, threshold sweeps and speed statistics.

Everything is computed from saved predictions and per-document `Counts` (scoring.py).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from piibench.scoring import Counts, count, metrics
from piibench.spans import Document, Span

THRESHOLDS = [0.0] + [round(0.1 + 0.05 * i, 2) for i in range(18)]  # 0.0, 0.1 ... 0.95
BOOTSTRAP_SAMPLES = 1000
PAIRED_SAMPLES = 10_000  # more samples than for CIs, so small p-values are resolved
CI_METRICS = (
    "leak_free_recall",
    "person_recall",
    "char_recall",
    "overlap_precision",
    "f2",
    "strict_f1",
)


def per_document_counts(
    docs: list[Document], preds: dict[str, list[Span]], threshold: float
) -> list[Counts]:
    return [count(d, preds.get(d.id, []), threshold) for d in docs]


def total(counts: list[Counts]) -> Counts:
    out = Counts()
    for c in counts:
        out = out + c
    return out


def bootstrap_ci(counts: list[Counts], seed: int = 0) -> dict[str, tuple[float, float]]:
    """95% percentile intervals, resampling whole documents with replacement."""
    rng = np.random.default_rng(seed)
    fields = [f.name for f in dataclasses.fields(Counts)]
    matrix = np.array([[getattr(c, f) for f in fields] for c in counts])  # docs x fields
    samples: dict[str, list[float]] = {m: [] for m in CI_METRICS}
    for _ in range(BOOTSTRAP_SAMPLES):
        sums = matrix[rng.integers(0, len(counts), len(counts))].sum(axis=0)
        m = metrics(Counts(**{f: int(v) for f, v in zip(fields, sums, strict=True)}))
        for k in CI_METRICS:
            if not math.isnan(m[k]):
                samples[k].append(m[k])
    return {
        k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (math.nan,) * 2
        for k, v in samples.items()
    }


def paired_bootstrap(
    a: list[Counts],
    b: list[Counts],
    num: str = "protected_mentions",
    den: str = "gold_mentions",
    seed: int = 0,
) -> dict[str, float]:
    """Paired comparison of two models on the same documents.

    `a` and `b` are per-document counts in the same document order. Each bootstrap sample
    draws the same documents for both models, so the difference keeps the pairing: two
    models that miss the same hard names do not look different just because those names
    are hard. `num / den` is the metric compared (default: leak-free mention recall).

    Returns the observed difference a - b, its 95% interval, and a two-sided p-value for
    "no difference" (twice the share of samples on the other side of zero).
    """
    if len(a) != len(b):
        raise ValueError("paired comparison needs the same documents for both models")
    na = np.array([getattr(c, num) for c in a])
    nb = np.array([getattr(c, num) for c in b])
    d = np.array([getattr(c, den) for c in a])
    if d.sum() == 0:
        return {"diff": math.nan, "lo": math.nan, "hi": math.nan, "p": math.nan}
    rng = np.random.default_rng(seed)
    gap = na - nb
    chunks = []
    for _ in range(PAIRED_SAMPLES // 1000):  # 1,000 samples at a time keeps memory small
        idx = rng.integers(0, len(a), (1000, len(a)))
        dens = d[idx].sum(axis=1)
        ok = dens > 0
        chunks.append(gap[idx].sum(axis=1)[ok] / dens[ok])
    diffs = np.concatenate(chunks)
    observed = (na.sum() - nb.sum()) / d.sum()
    if observed == 0 and not diffs.any():
        p = 1.0
    else:
        p = min(1.0, 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return {
        "diff": float(observed),
        "lo": float(np.percentile(diffs, 2.5)),
        "hi": float(np.percentile(diffs, 97.5)),
        "p": float(p),
    }


def sweep(docs: list[Document], preds: dict[str, list[Span]]) -> list[dict[str, float]]:
    """Metrics at every threshold in THRESHOLDS."""
    return [
        {"threshold": t} | metrics(total(per_document_counts(docs, preds, t))) for t in THRESHOLDS
    ]


def recall_at_precision(curve: list[dict[str, float]], min_precision: float = 0.9) -> float:
    """Best leak-free recall at any threshold whose overlap precision is >= min_precision."""
    ok = [p["leak_free_recall"] for p in curve if p["overlap_precision"] >= min_precision]
    return max(ok) if ok else math.nan


def speed(seconds: list[float], chars: list[int]) -> dict[str, float]:
    s = np.array(seconds)
    return {
        "chars_per_second": float(sum(chars) / s.sum()) if s.sum() else math.nan,
        "p50_ms": float(np.percentile(s, 50) * 1000),
        "p95_ms": float(np.percentile(s, 95) * 1000),
    }
