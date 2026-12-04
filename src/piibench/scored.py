"""A Scored dataset: the runs on one dataset, each scored once (see CONTEXT.md).

Everything that compares runs on a dataset (the report's tables, the paired comparison,
the simulated directory, the label selection's union check, the review hints) starts
here, so the rules for which runs count live in one place:

- An *incomplete* run (predictions.py) is skipped.
- A *partial* run is complete but lacks some of the dataset's *expected documents*; it is
  skipped too, so no table compares models on different documents. By default the
  expected documents are those the complete model runs cover together: a `--limit`
  sample is the same for every model, so a sampled dataset is not partial. Callers can
  ask for more, e.g. the whole split.
- Union ensembles are built from the runs that are kept.

Each kept run is scored once, at its default threshold, into an `Evaluation`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from piibench import ensembles, stats
from piibench.datasets import DATASETS
from piibench.predictions import Run
from piibench.scoring import Evaluation, evaluate_run
from piibench.spans import Document


@dataclass(frozen=True)
class ScoredRun:
    run: Run
    evaluation: Evaluation


@dataclass(frozen=True)
class ScoredDataset:
    dataset: str
    # Document id -> document, for the whole dataset ({} if no run was kept).
    docs: dict[str, Document]
    # Kept runs and unions, by name: saved runs in the order given, then unions.
    scored: dict[str, ScoredRun]
    # One note per skipped run: "model (n/m documents)".
    skipped: tuple[str, ...]
    # Document ids every kept run covers.
    documents: frozenset[str]

    def evaluate(self, run: Run) -> Evaluation:
        """Score a run that is not part of the dataset's runs (e.g. a directory union)."""
        return evaluate_run(run, self.docs)

    def shared_documents(self) -> list[Document]:
        """The documents every kept run covers, sorted by id."""
        return [self.docs[i] for i in sorted(self.documents)]

    def paired(self) -> dict | None:
        """Compare every run with the best single model, on the same documents.

        The reference is the model run (not a union, not simulated, not trained on this
        data) with the highest leak-free recall. Contaminated runs are left out.
        """
        singles = [n for n, s in self.scored.items() if s.run.is_model and not contaminated(s.run)]
        if len(singles) < 2:
            return None
        ref = max(singles, key=lambda n: self.scored[n].evaluation.metrics["leak_free_recall"])
        reference = self.scored[ref]
        rows = {}
        for name, s in self.scored.items():
            if name == ref or contaminated(s.run):
                continue
            ids = [i for i in reference.run.preds if i in s.run.preds]
            a, b = s.evaluation.subset(ids), reference.evaluation.subset(ids)
            only_model = only_ref = 0
            for mine, theirs in zip(a.protected, b.protected, strict=True):
                only_model += sum(x and not y for x, y in zip(mine, theirs, strict=True))
                only_ref += sum(y and not x for x, y in zip(mine, theirs, strict=True))
            rows[name] = stats.paired_bootstrap(a.counts, b.counts) | {
                "only_model": only_model,
                "only_reference": only_ref,
            }
        return {"reference": ref, "rows": rows}


def score_dataset(
    dataset: str,
    runs: dict[str, Run],
    ensemble_defs: dict[str, list[str]] | None = None,
    *,
    docs: dict[str, Document] | None = None,
    expected: Iterable[str] | None = None,
) -> ScoredDataset:
    """Keep the comparable runs on `dataset`, add unions, and score each run once.

    `runs` are saved runs by name, complete or not. `docs` defaults to the dataset itself
    (loaded only if a run is kept); `expected` to the documents the complete model runs
    cover together.
    """
    complete = {n: r for n, r in runs.items() if r.complete}
    if expected is None:
        expected = set().union(*(r.preds.keys() for r in complete.values() if r.is_model))
    expected = frozenset(expected)
    kept = {n: r for n, r in complete.items() if expected <= r.preds.keys()}
    skipped = tuple(_note(r, expected) for n, r in runs.items() if n not in kept)
    kept |= ensembles.unions(kept, ensemble_defs or {})
    if docs is None:
        docs = {d.id: d for d in DATASETS[dataset].load()} if kept else {}
    scored = {n: ScoredRun(r, evaluate_run(r, docs)) for n, r in kept.items()}
    model_runs = [s.run for s in scored.values() if s.run.is_model]
    documents = (
        frozenset.intersection(*(frozenset(r.preds) for r in model_runs))
        if model_runs
        else frozenset(docs)
    )
    return ScoredDataset(dataset, docs, scored, skipped, documents)


def _note(run: Run, expected: frozenset[str]) -> str:
    """'model (n/m documents)' for a skipped run."""
    if run.documents is None:
        return f"{run.model} ({len(run.preds)} documents, no meta file)"
    if not run.complete:
        return f"{run.model} ({len(run.preds)}/{run.documents} documents)"
    return f"{run.model} ({len(expected & run.preds.keys())}/{len(expected)} documents)"


def contaminated(run: Run) -> bool:
    """Was the model (or any member of a union) trained on the run's dataset?"""
    return any(m in DATASETS[run.dataset].contaminated_for for m in run.models)


def home(run: Run) -> bool:
    """Was the model (or any member of a union) built by the makers of the run's dataset?"""
    return any(m in DATASETS[run.dataset].home_for for m in run.models)
