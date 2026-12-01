"""Run models over datasets and save their raw predictions.

Scoring is deliberately *not* done here. Predictions are stored with every span above
the model's score floor, so `piibench report` can rescore at any threshold without
re-running a model, and anyone can audit what a model actually returned.

Output, per model and dataset:
    results/predictions/<model>/<dataset>.jsonl      {"id", "spans": [[start, end, score]], "seconds"}
    results/predictions/<model>/<dataset>.meta.json  model config, hardware, versions, hashes
"""

from __future__ import annotations

import dataclasses
import json
import platform
import random
import subprocess
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from piibench.datasets import DATASETS, EXTERNAL, sha256
from piibench.models import ModelConfig, build
from piibench.spans import Document

RESULTS = Path(__file__).parents[2] / "results"
PREDICTIONS = RESULTS / "predictions"


def sample(docs: list[Document], limit: int | None, seed: int = 0) -> list[Document]:
    """A fixed random subset, identical for every model (for quick runs)."""
    if not limit or limit >= len(docs):
        return docs
    return sorted(random.Random(seed).sample(docs, limit), key=lambda d: d.id)


def resolve_device(device: str) -> str:
    """Resolve "auto" or "cuda" to the CUDA GPU with the most memory ("cuda:N"), else CPU.

    On machines with several GPUs, "cuda" alone means whichever GPU the driver lists
    first, which may be the slowest one.
    """
    if device not in ("auto", "cuda"):
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    if not torch.cuda.is_available():
        if device == "cuda":
            raise RuntimeError("--device cuda requested but no CUDA GPU is available")
        return "cpu"
    best = max(
        range(torch.cuda.device_count()),
        key=lambda i: torch.cuda.get_device_properties(i).total_memory,
    )
    return f"cuda:{best}"


def hardware_name(device: str) -> str:
    if device.startswith("cuda"):
        import torch

        return torch.cuda.get_device_name(torch.device(device))
    return platform.processor() or platform.machine()


def environment(device: str) -> dict:
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "device": device,
        "hardware": hardware_name(device),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    for pkg in ("piibench", "torch", "transformers", "gliner", "gliner2", "flair", "spacy"):
        try:
            env[pkg] = metadata.version("german-name-redaction-bench" if pkg == "piibench" else pkg)
        except metadata.PackageNotFoundError:
            pass
    try:
        import torch

        env["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    try:
        env["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return env


def run_model(cfg: ModelConfig, datasets: list[str], device: str, limit: int | None) -> None:
    print(f"loading {cfg.name} on {device} ({hardware_name(device)})")
    predict = build(cfg, device)
    predict("Sehr geehrte Frau Anna Müller, vielen Dank.")  # warm-up, not timed
    env = environment(device)

    for ds_name in datasets:
        ds = DATASETS[ds_name]
        docs = sample(ds.load(), limit)
        out_dir = PREDICTIONS / cfg.name
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / f"{ds_name}.jsonl").open("w", encoding="utf-8") as f:
            for i, doc in enumerate(docs, 1):
                start = time.perf_counter()
                spans = predict(doc.text)
                seconds = time.perf_counter() - start
                row = {"id": doc.id, "spans": [[s.start, s.end, round(s.score, 4)] for s in spans]}
                f.write(json.dumps(row | {"seconds": round(seconds, 5)}) + "\n")
                if i % 500 == 0:
                    print(f"  {ds_name}: {i}/{len(docs)}")
        meta = {
            "model": dataclasses.asdict(cfg) | {"person_labels": sorted(cfg.person_labels)},
            "dataset": ds_name,
            "documents": len(docs),
            "limit": limit,
            "dataset_sha256": {s.path: sha256(EXTERNAL / s.path) for s in ds.sources},
            "environment": env,
        }
        (out_dir / f"{ds_name}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"  {ds_name}: {len(docs)} documents done")
