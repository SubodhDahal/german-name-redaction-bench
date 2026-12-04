"""Command line: piibench fetch | run | speed | report."""

from __future__ import annotations

import argparse
import json

from piibench.datasets import DATASETS, fetch
from piibench.models import load_configs
from piibench.predictions import CPU_RUNS, PREDICTIONS
from piibench.run import resolve_device, run_model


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

    p = sub.add_parser("report", help="score predictions and write results/report.md")
    p.add_argument(
        "--render-only",
        action="store_true",
        help="redraw report.md and charts from results/summary.json without scoring",
    )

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
        from piibench import speed

        names = args.models.split(",")
        models = [n for n in names if n != "directory"]
        speed.measure_all(
            _models(",".join(models)) if models else [],
            args.dataset,
            resolve_device(args.device),
            args.limit,
            with_directory="directory" in names or args.models == "all",
        )
    elif args.command == "report":
        from piibench import report

        if args.render_only:
            from piibench.summary import load_summary

            report.render(load_summary())
        else:
            report.write(report.collect())
    elif args.command == "labels":
        from piibench import labels

        configs = load_configs()
        models = {name: configs[name] for name in _models(args.models)}
        device = None if args.score_only else resolve_device(args.device)
        print(labels.select(models, args.dataset, device))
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
