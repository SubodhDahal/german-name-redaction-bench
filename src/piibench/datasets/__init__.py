"""Dataset registry and download.

Third-party files are downloaded from a pinned source and checked against a SHA-256
hash, so everyone benchmarks exactly the same bytes. They are stored in data/external/,
which is git-ignored: this repository never redistributes them.
"""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from piibench.datasets import ai4privacy, challenge, germeval, syntriq
from piibench.spans import Document

EXTERNAL = Path(__file__).parents[3] / "data" / "external"


@dataclass(frozen=True)
class Source:
    path: str  # relative to data/external/
    url: str
    sha256: str


@dataclass(frozen=True)
class Dataset:
    load: Callable[[], list[Document]]
    sources: tuple[Source, ...] = ()
    # Models known to have been trained on this data; their scores get a warning.
    contaminated_for: frozenset[str] = frozenset()
    # Models whose makers built this data or its generator: not trained on it, but tuned
    # for it. Their scores are flagged, and they stay in the paired comparison.
    home_for: frozenset[str] = frozenset()


DATASETS: dict[str, Dataset] = {
    "challenge": Dataset(load=lambda: challenge.load()),
    "challenge-en": Dataset(load=lambda: challenge.load(challenge.EN_PATH)),
    "syntriq": Dataset(
        load=lambda: syntriq.load(EXTERNAL),
        home_for=frozenset(syntriq.HOME_FOR),
        sources=(
            Source(
                syntriq.FILE,
                "https://huggingface.co/datasets/syntriq/german-pii-benchmark/resolve/"
                "f8e92bab65d0fa8486f07d9fabdcd37fd971e493/test.jsonl",
                "3d4aff901acc760b15dc2d28c2a0609c1555433f20879bbcf7ebe6d698b6d1f3",
            ),
        ),
    ),
    "germeval": Dataset(
        load=lambda: germeval.load(EXTERNAL),
        sources=(
            Source(
                germeval.FILE,
                # Official test file, linked from https://sites.google.com/site/germeval2014ner/data
                "https://drive.google.com/uc?export=download&id=1u9mb7kNJHWQCWyweMDRMuTFoOHOfeBTH",
                "ec6e6adce5ed71cee119ae758e569ea4be54c6be5319b3b49dfcdcb05e51301b",
            ),
        ),
    ),
    "germeval-dev": Dataset(
        load=lambda: germeval.load(EXTERNAL, germeval.DEV_FILE, "germeval-dev"),
        sources=(
            Source(
                germeval.DEV_FILE,
                # Official dev file, linked from https://sites.google.com/site/germeval2014ner/data
                "https://drive.google.com/uc?export=download&id=1ZfRcQThdtAR5PPRjIDtrVP7BtXSCUBbm",
                "2ffe8405acc6bb6111b62a88623aa1e1f2e6db16b77fc005c54163541807aa05",
            ),
        ),
    ),
    "ai4privacy": Dataset(
        load=lambda: ai4privacy.load(EXTERNAL),
        sources=(
            Source(
                ai4privacy.FILE,
                "https://huggingface.co/datasets/ai4privacy/pii-masking-400k/resolve/"
                "414d0a3b5798a152588a0828f1c08a5787de10f4/data/validation/de.jsonl",
                "bedc773a1e0a479f3fb1e9a613709551cecc12a639fb45d15718d03dc19bd28b",
            ),
        ),
        contaminated_for=frozenset(ai4privacy.CONTAMINATED_FOR),
        home_for=frozenset(ai4privacy.HOME_FOR),
    ),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(names: list[str]) -> None:
    for name in names:
        for src in DATASETS[name].sources:
            target = EXTERNAL / src.path
            if not target.exists():
                print(f"downloading {name}: {src.url}")
                target.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(src.url, target)
            actual = sha256(target)
            if actual != src.sha256:
                raise RuntimeError(
                    f"{target}: SHA-256 {actual} does not match the pinned {src.sha256}. "
                    "Delete the file and fetch again, or check whether the source changed."
                )
            print(f"ok {name}: {target}")
