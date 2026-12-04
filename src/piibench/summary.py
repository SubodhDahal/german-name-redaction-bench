"""The Summary (see CONTEXT.md): the scored results of every reported dataset.

`report.collect` builds it; this module saves it as results/summary.json and reads it
back. The report tables and charts are drawn from the summary alone, in the shape it has
in the JSON file, so `piibench report --render-only` can redraw them from the saved file
without scoring again. Rules that renderers need about a result live here, not in each
renderer.

    {"datasets": {dataset: {name: result}}, "paired": …, "skipped": …, "speed": […],
     "directory": …, "device_check": […]}

A result holds "metrics", "ci95", "curve", "at_recall", … and, for a union ensemble,
"members". JSON has no tuples: confidence intervals come back as two-item lists, which
every renderer unpacks the same way. NaN is written and read as JSON's NaN extension.
"""

from __future__ import annotations

import json
from pathlib import Path

from piibench.predictions import RESULTS

SUMMARY = RESULTS / "summary.json"


def save_summary(summary: dict, path: Path = SUMMARY) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, default=str) + "\n")


def load_summary(path: Path = SUMMARY) -> dict:
    return json.loads(path.read_text())


def is_union(result: dict) -> bool:
    """Is the result a union ensemble's (no threshold or curve of its own)?"""
    return "members" in result


def ranked(results: dict[str, dict], best_first: bool = True) -> list[tuple[str, dict]]:
    """(name, result) by leak-free recall; ties keep the order of `results`."""
    sign = -1 if best_first else 1
    return sorted(results.items(), key=lambda kv: sign * kv[1]["metrics"]["leak_free_recall"])
