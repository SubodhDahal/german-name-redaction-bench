"""Command line: piibench fetch | run | speed | report."""

from __future__ import annotations

import argparse
import json
import time

from piibench.datasets import DATASETS, fetch
from piibench.models import build, load_configs
from piibench.predictions import CPU_RUNS, PREDICTIONS, RESULTS
from piibench.run import hardware_name, resolve_device, run_model, sample
from piibench.stats import speed


def _names(value: str, available: list[str]) -> list[str]:
    names = available if value == "all" else value.split(",")
    unknown = set(names) - set(available)
    if unknown:
        raise SystemExit(
            f"unknown: {', '.join(sorted(unknown))}; available: {', '.join(available)}"
        )
    return names


def _models(value: str) -> list[str]:
    configs = load_configs()
    if value == "all":
        # Every model that can share this environment; Flair needs its own (see README).
        return [n for n, c in configs.items() if c.extra != "flair"]
    return _names(value, list(configs))


def main() -> None:
    parser = argparse.ArgumentParser(prog="piibench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="download third-party datasets (pinned, hash-checked)")
    p.add_argument("--datasets", default="all")

    p = sub.add_parser("run", help="run models and save raw predictions")
    p.add_argument("--models", default="all")
    p.add_argument("--datasets", default="challenge,challenge-en,syntriq,germeval")
    p.add_argument(
        "--device", default="auto", help="auto (largest GPU, else CPU), cpu, cuda or cuda:N"
    )
    p.add_argument("--limit", type=int, help="fixed random subset of N documents per dataset")
    p.add_argument(
        "--cpu-pass",
        action="store_true",
        help="run on the CPU and save to results/predictions-cpu/ (timing and device check, "
        "never scored); overrides --device",
    )

    p = sub.add_parser("speed", help="measure throughput on one dataset")
    p.add_argument(
        "--models",
        default="all",
        help="model names, or `directory` for the staff-list matcher (included in `all`)",
    )
    p.add_argument("--dataset", default="syntriq")
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=200)

    sub.add_parser("report", help="score predictions and write results/report.md")

    p = sub.add_parser("review", help="challenge-set review sheets (data/challenge/review/)")
    p.add_argument("action", choices=["export", "apply", "agreement"])
    p.add_argument("--force", action="store_true", help="export: overwrite existing sheets")
    p.add_argument("--partial", action="store_true", help="apply: allow rows without a verdict")

    p = sub.add_parser("labels", help="try GLiNER label wordings on the GermEval dev split")
    p.add_argument("--models", default="fastino-gliner2-pii-multi,gliner-multi-pii-v1")
    p.add_argument("--dataset", default="germeval-dev")
    p.add_argument("--device", default="auto")
    p.add_argument("--score-only", action="store_true", help="rescore saved dev predictions")

    args = parser.parse_args()
    if args.command == "fetch":
        fetch(_names(args.datasets, [n for n, d in DATASETS.items() if d.sources]))
    elif args.command == "run":
        datasets = _names(args.datasets, list(DATASETS))
        device = resolve_device("cpu" if args.cpu_pass else args.device)
        store = CPU_RUNS if args.cpu_pass else PREDICTIONS
        configs = load_configs()
        for name in _models(args.models):
            run_model(configs[name], datasets, device, args.limit, store)
    elif args.command == "speed":
        measure_speed(args)
    elif args.command == "report":
        from piibench import report

        report.write(report.collect())
    elif args.command == "labels":
        choose_labels(args)
    elif args.command == "review":
        review_sheets(args)


def review_sheets(args: argparse.Namespace) -> None:
    from piibench import review

    if args.action == "export":
        for path in review.export(force=args.force):
            print(f"wrote {path}")
    elif args.action == "apply":
        result = review.apply(partial=args.partial)
        print(f"applied review by {result.pop('_meta')}")
        for name, counts in result.items():
            print(f"  {name}: {dict(counts)}")
    else:
        print(json.dumps(review.agreement(), indent=2))


def choose_labels(args: argparse.Namespace) -> None:
    from piibench import labels

    configs = load_configs()
    models = {name: configs[name] for name in _models(args.models)}
    if not args.score_only:
        device = resolve_device(args.device)
        for name, variants in labels.load_variants().items():
            if name not in models:
                continue
            for variant, settings in variants.items():
                cfg = labels.variant_config(models[name], variant, settings)
                run_model(cfg, [args.dataset], device, None, labels.LABEL_RUNS)
    labels.OUT.mkdir(parents=True, exist_ok=True)
    text = labels.report(models, args.dataset) + "\n" + labels.union_check(configs, args.dataset)
    (labels.OUT / "report.md").write_text(text + "\n")
    print(text)


def measure_speed(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    all_docs = DATASETS[args.dataset].load()
    docs = sample(all_docs, args.limit)
    configs = load_configs()
    names = args.models.split(",")
    with_directory = "directory" in names or args.models == "all"
    models = [n for n in names if n != "directory"]
    for name in _models(",".join(models)) if models else []:
        _time(name, build(configs[name], device), docs, device, args.dataset)
    if with_directory:
        _time_directory(all_docs, docs, args.dataset)


def _time_directory(all_docs: list, docs: list, dataset: str) -> None:
    """The staff-list matcher (directory.py), on CPU, with the largest configured directory.

    The directory is built from the whole dataset, so its size matches the quality runs.
    Building it is a one-off and not timed.
    """
    from piibench import directory

    settings = directory.load()
    coverage = max(settings.coverages) if settings else 1.0
    seed = settings.seed if settings else 0
    match = directory.Matcher(directory.sample(directory.entries(all_docs), coverage, seed))
    _time(directory.name(coverage), match, docs, "cpu", dataset)


def _time(name: str, predict, docs: list, device: str, dataset: str) -> None:
    for d in docs[:5]:  # warm-up
        predict(d.text)
    seconds = []
    for d in docs:
        start = time.perf_counter()
        predict(d.text)
        seconds.append(time.perf_counter() - start)
    result = {"model": name, "device": device, "hardware": hardware_name(device),
              "dataset": dataset, "documents": len(docs)} | speed(
        seconds, [len(d.text) for d in docs])  # fmt: skip
    out = RESULTS / "speed" / f"{name}-{device}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{name} on {device}: {result['chars_per_second']:,.0f} chars/s")
