"""Run models over datasets and save their raw predictions.

Scoring is deliberately *not* done here. Predictions are stored with every span above
the model's score floor, so `piibench report` can rescore at any threshold without
re-running a model, and anyone can audit what a model actually returned.

Runs are written through the Prediction store (predictions.py), which owns the file
format, under results/predictions/ by default.
"""

from __future__ import annotations

import os
import platform
import random
import subprocess
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from piibench.datasets import DATASETS
from piibench.models import ModelConfig, build
from piibench.predictions import PREDICTIONS, PredictionStore, Row
from piibench.spans import Document, Span


def sample(docs: list[Document], limit: int | None, seed: int = 0) -> list[Document]:
    """A fixed random subset, identical for every model (for quick runs)."""
    if not limit or limit >= len(docs):
        return docs
    return sorted(random.Random(seed).sample(docs, limit), key=lambda d: d.id)


def resolve_device(device: str) -> str:
    """Choose the device and make it the *only* GPU PyTorch can see.

    "auto" or "cuda" picks the NVIDIA GPU with the most memory; "cuda:N" picks GPU N as
    numbered by nvidia-smi. Hiding the other GPUs matters: on a machine with an old
    second GPU, cuDNN refuses to initialise at all if any visible GPU is unsupported.
    Must run before torch initialises CUDA.
    """
    if device == "cpu":
        return "cpu"
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        index = device.split(":")[1] if ":" in device else _largest_gpu()
        if index is None:
            if device != "auto":
                raise RuntimeError(f"--device {device} requested but nvidia-smi found no GPU")
            return "cpu"
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # same numbering as nvidia-smi
        os.environ["CUDA_VISIBLE_DEVICES"] = index
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda:0"
    if device != "auto":
        raise RuntimeError(
            "CUDA is not available to PyTorch (on NixOS: export "
            "LD_LIBRARY_PATH=/run/opengl-driver/lib)"
        )
    return "cpu"


def _largest_gpu() -> str | None:
    """nvidia-smi index of the GPU with the most memory, or None."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    gpus = [line.split(",") for line in out.strip().splitlines()]
    return max(gpus, key=lambda g: int(g[1]))[0].strip() if gpus else None


def hardware_name(device: str) -> str:
    if device.startswith("cuda"):
        import torch

        return torch.cuda.get_device_name(torch.device(device))
    return cpu_name()


def cpu_name() -> str:
    """CPU model name, e.g. "AMD Ryzen 7 5800X". platform.processor() is often empty on Linux."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def environment(device: str) -> dict:
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu_name(),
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


def run_model(
    cfg: ModelConfig,
    datasets: list[str],
    device: str,
    limit: int | None,
    store: PredictionStore = PREDICTIONS,
) -> None:
    print(f"loading {cfg.name} on {device} ({hardware_name(device)})")
    predict = build(cfg, device)
    predict("Sehr geehrte Frau Anna Müller, vielen Dank.")  # warm-up, not timed
    env = environment(device)

    for ds_name in datasets:
        ds = DATASETS[ds_name]
        docs = sample(ds.load(), limit)
        store.save(cfg, ds_name, ds, limit, env, _predict_all(predict, docs, ds_name))
        print(f"  {ds_name}: {len(docs)} documents done")


def _predict_all(
    predict: Callable[[str], list[Span]], docs: list[Document], ds_name: str
) -> Iterator[Row]:
    for i, doc in enumerate(docs, 1):
        start = time.perf_counter()
        spans = predict(doc.text)
        yield doc.id, spans, time.perf_counter() - start
        if i % 500 == 0:
            print(f"  {ds_name}: {i}/{len(docs)}")
