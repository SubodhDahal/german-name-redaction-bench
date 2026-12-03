"""Union ensembles: a run made from other runs (config/ensembles.toml).

A union masks a span if any member flags it, each member at its own default threshold.
It is built from the members' saved runs, so no model is run again, and it comes out as
an ordinary `Run`: everything that scores a run scores a union the same way. Its speed
is derived from the members' speed runs, assuming they run one after the other on the
same device.
"""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

from piibench.models import CONFIG
from piibench.predictions import Run
from piibench.spans import Span

ENSEMBLES = CONFIG / "ensembles.toml"


def load(path: Path | None = None) -> dict[str, list[str]]:
    """{ensemble name: member model names} in file order; {} if there is no file."""
    path = path or ENSEMBLES
    if not path.exists():
        return {}
    return {name: e["members"] for name, e in tomllib.loads(path.read_text()).items()}


def union(name: str, members: list[Run]) -> Run:
    """The union of `members`, which must be runs on the same dataset.

    Only documents every member has predictions for are kept. Spans get score 1.0 and
    the union's default threshold is 0.0, so it has no threshold curve of its own.
    """
    if len({m.dataset for m in members}) != 1:
        raise ValueError(f"{name}: members ran on different datasets")
    ids = set.intersection(*(set(m.preds) for m in members))
    preds = {
        i: [
            Span(s.start, s.end, 1.0)
            for m in members
            for s in m.preds[i]
            if s.score >= m.default_threshold
        ]
        for i in sorted(ids)
    }
    return Run(
        model=name,
        dataset=members[0].dataset,
        preds=preds,
        default_threshold=0.0,
        licence=" + ".join(str(m.licence) for m in members),
        environment={},
        documents=len(preds),
        complete=all(m.complete for m in members),
        meta={},
        members=tuple(m.model for m in members),
        simulated=any(m.simulated for m in members),
    )


def unions(runs: dict[str, Run], ensembles: dict[str, list[str]]) -> dict[str, Run]:
    """Every ensemble whose members all have a run in `runs`."""
    return {
        name: union(name, [runs[m] for m in members])
        for name, members in ensembles.items()
        if all(m in runs for m in members)
    }


def speed(speed: list[dict], ensembles: dict[str, list[str]]) -> list[dict]:
    """Speed of each ensemble from its members' runs on the same device, run in sequence.

    Seconds per character add up, so characters per second combine harmonically.
    Per-document percentiles do not add up, so they are left out.
    """
    by_key = {(s["model"], s["device"]): s for s in speed}
    out = []
    for name, members in ensembles.items():
        for device in sorted({s["device"] for s in speed}):
            parts = [by_key.get((m, device)) for m in members]
            if not all(parts):
                continue
            out.append({
                "model": name, "device": device, "hardware": parts[0]["hardware"],
                "chars_per_second": 1 / sum(1 / p["chars_per_second"] for p in parts),
                "p50_ms": math.nan, "p95_ms": math.nan, "derived": True,
            })  # fmt: skip
    return out
