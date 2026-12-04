import dataclasses
import math

import pytest
from helpers import doc, pred

from piibench import directory, ensembles, report, scored, stats, summary
from piibench.datasets import DATASETS, challenge
from piibench.models import ModelConfig
from piibench.predictions import PredictionStore, Run
from piibench.scoring import evaluate
from piibench.spans import Span


def test_recall_at_precision_picks_best_qualifying_threshold():
    curve = [
        {"threshold": 0.1, "leak_free_recall": 0.95, "overlap_precision": 0.80},
        {"threshold": 0.5, "leak_free_recall": 0.90, "overlap_precision": 0.91},
        {"threshold": 0.9, "leak_free_recall": 0.70, "overlap_precision": 0.99},
    ]
    assert stats.recall_at_precision(curve, 0.9) == 0.90
    assert math.isnan(stats.recall_at_precision(curve, 0.999))


def test_bootstrap_ci_contains_point_estimate_and_is_degenerate_when_perfect():
    docs = [doc(f"Hallo [[Name{i}]]", id=str(i)) for i in range(50)]
    preds = {d.id: pred(d, d.text[d.gold[0].start : d.gold[0].end]) for d in docs}
    ci = stats.bootstrap_ci(evaluate(docs, preds, 0.5).counts)
    assert ci["leak_free_recall"] == (1.0, 1.0)

    half = {d.id: preds[d.id] if i % 2 else [] for i, d in enumerate(docs)}
    lo, hi = stats.bootstrap_ci(evaluate(docs, half, 0.5).counts)["leak_free_recall"]
    assert lo < 0.5 < hi


def test_sweep_is_monotone_in_recall():
    d = doc("[[Anna]] und [[Ben]] und [[Cem]]")
    preds = {"d": [Span(s.start, s.end, score) for s, score in zip(d.gold, (0.2, 0.5, 0.9))]}
    recalls = [p["leak_free_recall"] for p in stats.sweep([d], preds)]
    assert recalls == sorted(recalls, reverse=True)
    assert recalls[0] == 1.0


def test_report_end_to_end_with_oracle_model(tmp_path, monkeypatch):
    """A model that returns exactly the gold spans must score 100% everywhere."""
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    store = PredictionStore(tmp_path / "predictions")
    _write_run(store, "oracle", "challenge", challenge.load(), lambda d: d.gold)

    summary = report.collect(store)
    m = summary["datasets"]["challenge"]["oracle"]["metrics"]
    assert m["leak_free_recall"] == 1.0
    assert m["overlap_precision"] == 1.0
    assert m["strict_f1"] == 1.0
    assert m["fp_chars_per_1k"] == 0.0
    md = report.markdown(summary)
    assert "| oracle | **100.0**" in md
    pytest.importorskip("matplotlib")
    report.write(summary)
    assert (tmp_path / "charts" / "challenge-slices.png").exists()


def test_report_slices_english_challenge_set(tmp_path):
    """challenge-en is reported per slice, like the German challenge set."""
    store = PredictionStore(tmp_path / "predictions")
    docs = challenge.load(challenge.EN_PATH)
    _write_run(store, "oracle", "challenge-en", docs, lambda d: d.gold)

    result = report.collect(store)["datasets"]["challenge-en"]["oracle"]
    assert result["metrics"]["strict_f1"] == 1.0
    assert result["slices"]["possessive"]["leak_free_recall"] == 1.0
    assert result["slices"]["english_word_negative"]["fp_spans"] == 0


# ---------------------------------------------------------------- paired test, ensembles


def _counts(docs, hits):
    """Per-document counts for a model that protects the names of docs in `hits`."""
    preds = {d.id: pred(d, d.text[d.gold[0].start : d.gold[0].end]) for d in docs if d.id in hits}
    return evaluate(docs, preds, 0.5).counts


def test_paired_bootstrap_identical_models_show_no_difference():
    docs = [doc(f"Hallo [[Name{i}]]", id=str(i)) for i in range(40)]
    a = _counts(docs, {str(i) for i in range(30)})
    r = stats.paired_bootstrap(a, a)
    assert (r["diff"], r["lo"], r["hi"], r["p"]) == (0.0, 0.0, 0.0, 1.0)


def test_paired_bootstrap_detects_a_consistent_gap_but_not_a_single_name():
    docs = [doc(f"Hallo [[Name{i}]]", id=str(i)) for i in range(100)]
    strong = _counts(docs, {str(i) for i in range(95)})
    weak = _counts(docs, {str(i) for i in range(75)})
    r = stats.paired_bootstrap(strong, weak)
    assert r["diff"] == pytest.approx(0.20)
    assert r["lo"] > 0 and r["p"] < 0.001

    one_more = _counts(docs, {str(i) for i in range(76)})
    assert stats.paired_bootstrap(one_more, weak)["p"] > 0.05


def test_paired_bootstrap_needs_the_same_documents():
    docs = [doc(f"Hallo [[Name{i}]]", id=str(i)) for i in range(4)]
    with pytest.raises(ValueError):
        stats.paired_bootstrap(_counts(docs, set()), _counts(docs[:3], set()))


def _run(model, preds, threshold, dataset="challenge", licence="test"):
    return Run(
        model=model, dataset=dataset, preds=preds, default_threshold=threshold,
        licence=licence, environment={}, documents=len(preds), complete=True, meta={},
    )  # fmt: skip


def test_union_applies_each_members_threshold_and_keeps_shared_documents():
    a = _run("a", {"1": [Span(0, 4, 0.6), Span(10, 14, 0.3)], "2": [Span(0, 3, 0.9)]}, 0.5)
    b = _run("b", {"1": [Span(20, 24, 1.0)], "3": [Span(0, 2, 1.0)]}, 0.0, licence="MIT")
    u = ensembles.union("a+b", [a, b])
    assert u.preds == {"1": [Span(0, 4, 1.0), Span(20, 24, 1.0)]}
    assert (u.default_threshold, u.members, u.licence) == (0.0, ("a", "b"), "test + MIT")
    assert u.complete and u.documents == 1


def test_union_of_runs_on_different_datasets_is_refused():
    with pytest.raises(ValueError, match="different datasets"):
        ensembles.union("x", [_run("a", {}, 0.5), _run("b", {}, 0.5, dataset="syntriq")])


def test_union_is_contaminated_if_any_member_is():
    clean = _run("gliner-multi-pii-v1", {}, 0.5, dataset="ai4privacy")
    trained = _run("piiranha-v1", {}, 0.0, dataset="ai4privacy")
    assert not scored.contaminated(clean)
    assert scored.contaminated(ensembles.union("u", [clean, trained]))


def test_home_data_is_flagged_only_on_the_vendors_own_benchmark():
    tarn = "tarn-german-pii-base"
    assert scored.home(_run(tarn, {}, 0.0, dataset="syntriq"))
    assert not scored.home(_run(tarn, {}, 0.0, dataset="germeval"))
    assert not scored.contaminated(_run(tarn, {}, 0.0, dataset="syntriq"))
    other = _run("gliner-multi-pii-v1", {}, 0.5, dataset="syntriq")
    assert scored.home(ensembles.union("u", [other, _run(tarn, {}, 0.0, dataset="syntriq")]))


def test_every_home_or_contaminated_model_is_a_configured_model():
    from piibench.models import load_configs

    names = set(load_configs())
    for ds in DATASETS.values():
        assert ds.home_for <= names and ds.contaminated_for <= names


def test_ensemble_speed_adds_time_per_character():
    speed = [
        {"model": "a", "device": "cpu", "hardware": "x", "chars_per_second": 100.0},
        {"model": "b", "device": "cpu", "hardware": "x", "chars_per_second": 300.0},
        {"model": "a", "device": "cuda:0", "hardware": "y", "chars_per_second": 1.0},
    ]
    out = ensembles.speed(speed, {"a+b": ["a", "b"]})
    assert len(out) == 1  # b has no GPU run
    assert out[0]["chars_per_second"] == pytest.approx(75.0)


def _write_run(store, model, dataset, docs, spans_for, threshold=0.5):
    """Save a run of a made-up model that predicts `spans_for(doc)` (Spans, score 1.0)."""
    cfg = ModelConfig(
        name=model, adapter="test", hf_id="test", revision="0", licence="test", max_chars=0,
        default_threshold=threshold, extra="", person_labels=frozenset({"PER"}),
    )  # fmt: skip
    rows = [(d.id, list(spans_for(d)), 0.01) for d in docs]
    store.save(cfg, dataset, DATASETS[dataset], None, {}, rows)


def test_report_scores_union_and_paired_comparison(tmp_path):
    """Two models that each miss different names: the union misses none."""
    store = PredictionStore(tmp_path / "predictions")
    docs = [d for d in challenge.load() if d.gold]

    def gold(d, keep):
        return [s for k, s in enumerate(d.gold) if keep(k)]

    _write_run(store, "left", "challenge", docs, lambda d: gold(d, lambda k: k == 0))
    _write_run(store, "right", "challenge", docs, lambda d: gold(d, lambda k: k > 0))

    summary = report.collect(store, {"both": ["left", "right"]})
    results = summary["datasets"]["challenge"]
    assert results["both"]["metrics"]["leak_free_recall"] == 1.0
    assert results["both"]["members"] == ["left", "right"]
    comparison = summary["paired"]["challenge"]
    assert comparison["reference"] == "left"  # most documents have one name
    assert comparison["rows"]["both"]["only_reference"] == 0
    assert comparison["rows"]["both"]["only_model"] == comparison["rows"]["right"]["only_model"]
    md = report.markdown(summary)
    assert "| both (union) | **100.0**" in md
    assert "### Paired comparison with left" in md


def test_report_skips_and_lists_incomplete_runs(tmp_path):
    """A crashed run is neither scored on the documents it finished nor fatal."""
    store = PredictionStore(tmp_path / "predictions")
    docs = challenge.load()
    _write_run(store, "oracle", "challenge", docs, lambda d: d.gold)
    _write_run(store, "rerun", "challenge", docs, lambda d: d.gold)
    jsonl = tmp_path / "predictions" / "rerun" / "challenge.jsonl"  # crashed rerun: old meta
    jsonl.write_text("".join(jsonl.read_text().splitlines(keepends=True)[:10]))
    crashed = tmp_path / "predictions" / "crashed"  # crashed first run: no meta at all
    crashed.mkdir()
    (crashed / "challenge.jsonl").write_text('{"id": "x", "spans": [], "seconds": 0.1}\n')

    summary = report.collect(store)
    assert list(summary["datasets"]["challenge"]) == ["oracle"]
    md = report.markdown(summary)
    assert (
        "Skipped, incomplete or partial run: crashed (1 documents, no meta file), "
        f"rerun (10/{len(docs)} documents)." in md
    )


def test_partial_run_is_skipped_not_scored_on_fewer_documents(tmp_path):
    """A complete run of fewer documents than the others is not compared with them."""
    store = PredictionStore(tmp_path / "predictions")
    docs = [d for d in challenge.load() if d.gold]
    _write_run(store, "full", "challenge", docs, lambda d: d.gold)
    _write_run(store, "sampled", "challenge", docs[:20], lambda d: d.gold)

    summary = report.collect(store, {"both": ["full", "sampled"]})
    assert list(summary["datasets"]["challenge"]) == ["full"]
    assert summary["skipped"]["challenge"] == [f"sampled (20/{len(docs)} documents)"]


def test_runs_that_all_cover_the_same_sample_are_not_partial():
    """A --limit sample is the same for every model, so it is compared as usual."""
    docs = {d.id: d for d in challenge.load()}
    sample = sorted(docs)[:30]
    runs = {m: _run(m, {i: [] for i in sample}, 0.5) for m in ("a", "b")}
    sd = scored.score_dataset("challenge", runs, {"a+b": ["a", "b"]}, docs=docs)
    assert list(sd.scored) == ["a", "b", "a+b"] and not sd.skipped
    assert sd.documents == frozenset(sample)
    assert len(sd.scored["a+b"].evaluation.docs) == 30


def test_expected_documents_can_demand_the_whole_split():
    docs = {d.id: d for d in challenge.load()}
    runs = {"a": _run("a", {i: [] for i in sorted(docs)[:30]}, 0.5)}
    sd = scored.score_dataset("challenge", runs, docs=docs, expected=docs)
    assert not sd.scored and sd.skipped == (f"a (30/{len(docs)} documents)",)


def test_run_kind_and_underlying_models():
    a, b = _run("a", {}, 0.5), _run("b", {}, 0.5)
    u = ensembles.union("u", [a, b])
    assert a.is_model and a.models == ("a",)
    assert not u.is_model and u.models == ("a", "b")
    assert not dataclasses.replace(a, simulated=True).is_model


def test_device_check_times_both_passes_and_counts_differing_documents(tmp_path):
    """A CPU pass is never scored, but the report times it and compares its spans."""
    store = PredictionStore(tmp_path / "predictions")
    cpu = PredictionStore(tmp_path / "predictions-cpu")  # found next to `store` by default
    docs = [d for d in challenge.load() if d.gold]
    _write_run(store, "m", "challenge", docs, lambda d: d.gold)
    changed = docs[0].id
    _write_run(cpu, "m", "challenge", docs, lambda d: [] if d.id == changed else d.gold)
    _write_run(cpu, "cpu-only", "challenge", docs, lambda d: d.gold)  # no scored run: ignored

    summary = report.collect(store)
    assert list(summary["datasets"]["challenge"]) == ["m"]
    [row] = summary["device_check"]
    assert (row["model"], row["documents"], row["same_documents"]) == ("m", len(docs), True)
    assert row["documents_with_different_spans"] == 1
    assert row["seconds"] == row["cpu_seconds"] == pytest.approx(0.01 * len(docs))
    md = report.markdown(summary)
    assert "## Full passes on both devices" in md
    assert f"- m on challenge: 1 of {len(docs):,} documents" in md


def test_device_check_ignores_spans_below_the_threshold():
    below, above = Span(0, 4, 0.4), Span(5, 9, 0.9)
    assert report._kept([below, above], 0.5) == report._kept([above], 0.5) == [(5, 9)]


def test_rendering_from_the_saved_summary_matches_rendering_in_memory(tmp_path):
    """summary.json is the seam: everything drawn from it must survive a round trip."""
    store = PredictionStore(tmp_path / "predictions")
    docs = [d for d in challenge.load() if d.gold]
    _write_run(store, "left", "challenge", docs, lambda d: d.gold[:1])
    _write_run(store, "right", "challenge", docs, lambda d: d.gold[1:])
    _write_run(store, "nothing", "challenge", docs, lambda d: [])  # NaN precision
    settings = directory.Settings(coverages=(0.5,), seed=0, bases=("left",))
    built = report.collect(store, {"both": ["left", "right"]}, settings)

    summary.save_summary(built, tmp_path / "summary.json")
    loaded = summary.load_summary(tmp_path / "summary.json")
    assert report.markdown(loaded) == report.markdown(built)


def test_ranked_puts_the_best_first_and_keeps_ties_in_order():
    results = {n: {"metrics": {"leak_free_recall": r}} for n, r in
               (("a", 0.5), ("b", 0.9), ("c", 0.5), ("d", 0.1))}  # fmt: skip
    assert [n for n, _ in summary.ranked(results)] == ["b", "a", "c", "d"]
    assert [n for n, _ in summary.ranked(results, best_first=False)] == ["d", "a", "c", "b"]
    assert summary.is_union({"members": ["a", "b"]}) and not summary.is_union({})
