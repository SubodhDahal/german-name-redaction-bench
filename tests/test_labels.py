"""The GLiNER label-wording selection (piibench labels): config checks and the rule."""

import pytest

from piibench import labels
from piibench.models import load_configs


def _m(recall, precision):
    return {"leak_free_recall": recall, "overlap_precision": precision}


def test_every_variant_is_consistent_and_has_a_baseline():
    configs = load_configs()
    for model, variants in labels.load_variants().items():
        assert model in configs, model
        assert labels.BASELINE in variants, model
        base = variants[labels.BASELINE]
        assert set(base["person_labels"]) == configs[model].person_labels, model
        assert tuple(base["query_labels"]) == configs[model].query_labels, model
        for name, v in variants.items():
            assert set(v["person_labels"]) <= set(v["query_labels"]), (model, name)
            if "descriptions" in v:
                assert set(v["descriptions"]) == set(v["query_labels"]), (model, name)
                assert configs[model].adapter == "gliner_v2", (model, name)


def test_variant_config_overrides_labels_only():
    base = load_configs()["fastino-gliner2-pii-multi"]
    settings = labels.load_variants()["fastino-gliner2-pii-multi"]["no-person-described"]
    cfg = labels.variant_config(base, "no-person-described", settings)
    assert cfg.name == "fastino-gliner2-pii-multi@no-person-described"
    assert "person" not in cfg.person_labels
    assert dict(cfg.label_descriptions)["last_name"].startswith("Family name")
    assert (cfg.revision, cfg.default_threshold) == (base.revision, base.default_threshold)


@pytest.mark.parametrize(
    "results, expected",
    [
        # more precise and recall within 0.5 points: chosen
        ({"current": _m(0.930, 0.40), "a": _m(0.926, 0.70), "b": _m(0.931, 0.50)}, "a"),
        # most precise variant loses too much recall: next best eligible one
        ({"current": _m(0.930, 0.40), "a": _m(0.920, 0.90), "b": _m(0.931, 0.50)}, "b"),
        # nothing beats the current precision: keep current
        ({"current": _m(0.930, 0.60), "a": _m(0.940, 0.55)}, "current"),
    ],
)
def test_choose_applies_the_rule(results, expected):
    assert labels.choose(results) == expected


def test_union_check_skips_incomplete_runs(tmp_path):
    """A crashed run (no meta file, fewer documents) must not shrink the comparison."""
    import json

    from piibench.datasets import DATASETS, challenge
    from piibench.predictions import PredictionStore

    store = PredictionStore(tmp_path)
    configs = load_configs()
    docs = challenge.load()
    for model in ("fastino-gliner2-pii-multi", "flair-ner-german-large"):
        rows = [(d.id, list(d.gold), 0.01) for d in docs]
        store.save(configs[model], "challenge", DATASETS["challenge"], None, {}, rows)
    out = tmp_path / "nvidia-gliner-pii"  # crashed after 10 documents, before the store existed
    out.mkdir()
    with (out / "challenge.jsonl").open("w") as f:
        for d in docs[:10]:
            f.write(json.dumps({"id": d.id, "spans": [[s.start, s.end, 1.0] for s in d.gold]}))
            f.write("\n")

    text = labels.union_check(configs, "challenge", store)
    assert (
        "Skipped, incomplete or partial run: nvidia-gliner-pii (10 documents, no meta file)" in text
    )
    assert "| fastino-gliner2-pii-multi + flair-ner-german-large | 0 |" in text
    assert "nvidia-gliner-pii |" not in text
