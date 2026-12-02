"""Static PNG charts for the report (and a blog post).

Colours are a fixed, colour-vision-deficiency-validated categorical palette, assigned to
models in a fixed order (config/models.toml), so a model keeps its colour in every chart.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects

from piibench.models import load_configs

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _colours(models: dict) -> dict[str, str]:
    """Configured models first, in config order, then any others (e.g. test models)."""
    order = list(load_configs()) + sorted(set(models) - set(load_configs()))
    return {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(order)}


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def recall_with_ci(models: dict, dataset: str, path: Path) -> None:
    """Leak-free recall per model with 95% CI, best first. One series, so no legend."""
    ranked = sorted(models.items(), key=lambda kv: kv[1]["metrics"]["leak_free_recall"])
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(ranked) + 1.2))
    for y, (name, r) in enumerate(ranked):
        value = 100 * r["metrics"]["leak_free_recall"]
        lo, hi = (100 * v for v in r["ci95"]["leak_free_recall"])
        ax.plot([lo, hi], [y, y], color=PALETTE[0], linewidth=2, solid_capstyle="round")
        ax.plot(value, y, "o", color=PALETTE[0], markersize=8, markeredgecolor="white", mew=2)
        ax.annotate(f"{value:.1f}", (hi, y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)  # fmt: skip
    ax.set_yticks(range(len(ranked)), [n for n, _ in ranked], color=INK)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Leak-free recall of person names (%), 95% CI", color=INK_2)
    ax.set_title(f"Names fully masked: {dataset}", loc="left", color=INK, fontsize=11)
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def threshold_curves(models: dict, dataset: str, path: Path) -> None:
    """Precision vs leak-free recall across thresholds; dot = default threshold."""
    colours = _colours({n: r for n, r in models.items() if "members" not in r})
    fig, ax = plt.subplots(figsize=(7, 6))
    unions = []
    for name, r in models.items():
        m = r["metrics"]
        if "members" in r:
            # A union has no threshold of its own: one point, in ink, labelled directly
            # (below), so it never takes a categorical colour from a single model.
            x, y = 100 * m["overlap_precision"], 100 * m["leak_free_recall"]
            ax.plot(x, y, "D", color=INK, markersize=7, markeredgecolor="white", mew=2, zorder=5)
            unions.append((name, x, y))
            continue
        pts = [p for p in r["curve"] if not math.isnan(p["overlap_precision"])]
        xs = [100 * p["overlap_precision"] for p in pts]
        ys = [100 * p["leak_free_recall"] for p in pts]
        ax.plot(xs, ys, color=colours[name], linewidth=2, label=name)
        ax.plot(100 * m["overlap_precision"], 100 * m["leak_free_recall"], "o",
                color=colours[name], markersize=8, markeredgecolor="white", mew=2)  # fmt: skip
    ax.set_xlabel("Overlap precision (%)", color=INK_2)
    ax.set_ylabel("Leak-free recall (%)", color=INK_2)
    ax.set_title(f"Threshold trade-off: {dataset} (dot = default threshold, ◆ = union)",
                 loc="left", color=INK, fontsize=11)  # fmt: skip
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, -0.12))  # fmt: skip
    _style(ax)
    fig.tight_layout()
    _label_points(fig, ax, unions)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# Label positions tried in order (offset in points, horizontal alignment).
_LABEL_SPOTS = [((8, 0), "left"), ((8, 11), "left"), ((8, -11), "left"), ((-8, 0), "right"),
                ((-8, 11), "right"), ((-8, -11), "right"), ((8, 22), "left"), ((8, -22), "left")]  # fmt: skip


def _label_points(fig, ax, points: list[tuple[str, float, float]]) -> None:
    """Direct labels that overlap neither each other nor any of the labelled points."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    markers = [to_px((x, y)) for _, x, y in points]
    placed = []
    for name, x, y in sorted(points, key=lambda p: (-p[2], p[1])):
        for offset, ha in _LABEL_SPOTS:
            label = ax.annotate(name, (x, y), xytext=offset, textcoords="offset points",
                                ha=ha, va="center", fontsize=8, color=INK, zorder=6)  # fmt: skip
            box = label.get_window_extent(renderer).expanded(1.05, 1.2)
            hits_marker = any(box.contains(mx, my) for mx, my in markers)
            if not hits_marker and not any(box.overlaps(b) for b in placed):
                break
            label.remove()
        else:  # no free spot: keep the first one
            label = ax.annotate(name, (x, y), xytext=(8, 0), textcoords="offset points",
                                va="center", fontsize=8, color=INK, zorder=6)  # fmt: skip
            box = label.get_window_extent(renderer)
        label.set_path_effects([patheffects.withStroke(linewidth=3, foreground="white")])
        placed.append(box)


def slice_heatmap(models: dict, dataset: str, path: Path, negative: set[str]) -> None:
    """Challenge set: leak-free recall per slice (rows) and model (columns)."""
    from matplotlib.colors import LinearSegmentedColormap

    names = list(models)
    slices = [s for s in next(iter(models.values()))["slices"] if s not in negative]
    grid = [[100 * models[n]["slices"][s]["leak_free_recall"] for n in names] for s in slices]
    fig, ax = plt.subplots(figsize=(1.1 * len(names) + 3, 0.42 * len(slices) + 2))
    cmap = LinearSegmentedColormap.from_list("blue", SEQUENTIAL)
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if v >= 60 else INK)  # fmt: skip
    unions = [j for j, n in enumerate(names) if "members" in models[n]]
    if unions:  # a white gap separates the unions from the single models
        ax.axvline(unions[0] - 0.5, color="white", linewidth=4)
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=8, color=INK)
    ax.set_yticks(range(len(slices)), slices, fontsize=8, color=INK)
    ax.set_title(f"{dataset}: leak-free recall (%) per hard case", loc="left",
                 color=INK, fontsize=11)  # fmt: skip
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def draw_all(summary: dict, out: Path) -> None:
    from piibench.datasets.challenge import NEGATIVE_SLICES
    from piibench.report import SLICED

    out.mkdir(parents=True, exist_ok=True)
    for dataset, models in summary["datasets"].items():
        recall_with_ci(models, dataset, out / f"{dataset}-recall.png")
        threshold_curves(models, dataset, out / f"{dataset}-thresholds.png")
        if dataset in SLICED:
            slice_heatmap(models, dataset, out / f"{dataset}-slices.png", NEGATIVE_SLICES)
