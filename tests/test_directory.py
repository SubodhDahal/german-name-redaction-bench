from helpers import doc

from piibench import directory, report, stats
from piibench.directory import Matcher, entries, sample, spellings
from piibench.predictions import PredictionStore
from piibench.spans import merge_adjacent


def masked(matcher: Matcher, text: str) -> list[str]:
    """Masked text pieces, merged the way the scorer merges them."""
    return [text[s.start : s.end] for s in merge_adjacent(matcher(text), text)]


def known(*names: str) -> Matcher:
    return Matcher([frozenset(n.lower().split()) for n in names])


def test_spellings_fold_umlauts_both_ways():
    assert spellings("Müller") == {"müller", "mueller", "muller"}
    assert "strasser" in spellings("Straßer")


def test_matcher_ignores_case_and_umlaut_spelling():
    m = known("Anna Müller")
    assert masked(m, "ok anna und MUELLER und Muller") == ["anna", "MUELLER", "Muller"]


def test_matcher_allows_genitive_but_not_any_trailing_s():
    m = known("Anna Wolf")
    assert masked(m, "Annas Notiz und Wolfs Antrag") == ["Annas", "Wolfs"]
    # Only a genitive -s is stripped, and only from tokens longer than three letters.
    assert masked(known("Jo Li"), "Jos und Lis") == []


def test_matcher_masks_particles_only_when_they_lead_into_a_name():
    m = known("Hans-Peter von der Heide", "Elena de la Cruz", "Ute Koch")
    text = "Hans-Peter von der Heide und Frau de la Cruz. Der Koch kommt."
    # "Der" alone is an article, not a name particle; "Koch" still matches (no context).
    assert masked(m, text) == ["Hans-Peter von der Heide", "de la Cruz", "Koch"]
    # A preposition before a lone name isn't a particle.
    assert masked(known("Jana Schulz"), "Grüße von Jana") == ["Jana"]


def test_matcher_masks_name_internal_punctuation_and_rare_lone_particles():
    m = known("Gerhardt Thies", "Peter Alberthal", "Louis van Gaal", "Jana Schulz")
    assert masked(m, "Ich, Thies, Gerhardt, geboren") == ["Thies, Gerhardt"]
    assert masked(m, "Danach soll sich van Gaal melden") == ["van Gaal"]
    assert masked(m, "Grüße von Jana") == ["Jana"]


def test_matcher_matches_hyphen_parts():
    m = known("Petra Müller-Lüdenscheidt")
    assert masked(m, "Frau Müller hat angerufen") == ["Müller"]
    assert masked(known("Petra Müller"), "Frau Müller-Lüdenscheidt") == ["Müller-Lüdenscheidt"]


def test_matcher_masks_initials_and_apostrophe_prefixes_next_to_a_name():
    m = known("Hans-Jürgen Wiese", "Jana Kurz", "Lisa-Marie Connor")
    assert masked(m, "Gruß, H.-J. Wiese") == ["H.-J. Wiese"]
    assert masked(m, "ok, Jana K. übernimmt") == ["Jana K."]
    assert masked(known("Ludwig"), "als Ludwig XIV. regierte") == ["Ludwig XIV."]
    assert masked(m, "Lisa-Marie O'Connor") == ["Lisa-Marie O'Connor"]


def test_entries_use_each_persons_longest_mention_without_titles():
    d = doc("Frau Dr. [[Katharina Weber]] schreibt. [[Weber]] weiß es.")
    assert entries([d]) == [frozenset({"katharina", "weber"})]


def test_a_nickname_that_cannot_be_linked_is_its_own_entry():
    d = doc("[[Katharina Weber]] schreibt. [[Katha]] weiß es.")
    assert entries([d]) == [frozenset({"katharina", "weber"}), frozenset({"katha"})]


def test_entries_are_deduplicated_across_documents():
    docs = [doc("Hallo [[Jana Schulz]]", id="1"), doc("Gruß, [[Jana Schulz]]", id="2")]
    assert entries(docs) == [frozenset({"jana", "schulz"})]


def test_smaller_directories_are_subsets_of_larger_ones():
    people = [frozenset({f"name{i}"}) for i in range(20)]
    half, most, full = (sample(people, c, seed=0) for c in (0.5, 0.8, 1.0))
    assert len(half) == 10 and len(most) == 16 and set(full) == set(people)
    assert set(half) <= set(most) <= set(full)
    assert sample(people, 0.5, seed=0) == half


def test_full_directory_protects_every_gold_name():
    docs = [doc("Termin mit [[Anna Müller]] und [[Ben]]", id="1")]
    run = directory.run("challenge", docs, 1.0, seed=0)
    assert run.simulated and run.model == "directory-100"
    assert [docs[0].text[s.start : s.end] for s in run.preds["1"]] == ["Anna", "Müller", "Ben"]


def test_cost_at_recall_picks_the_most_precise_qualifying_threshold():
    curve = [
        {"threshold": 0.1, "leak_free_recall": 0.99, "overlap_precision": 0.60,
         "fp_chars_per_1k": 30.0},
        {"threshold": 0.3, "leak_free_recall": 0.98, "overlap_precision": 0.75,
         "fp_chars_per_1k": 12.0},
        {"threshold": 0.5, "leak_free_recall": 0.95, "overlap_precision": 0.90,
         "fp_chars_per_1k": 4.0},
    ]  # fmt: skip
    assert stats.cost_at_recall(curve, 0.98)["threshold"] == 0.3
    assert stats.cost_at_recall(curve, 0.95)["overlap_precision"] == 0.90
    assert stats.cost_at_recall(curve, 0.995) is None


def test_report_adds_directory_rows_and_cost_table(tmp_path):
    from test_stats_and_report import _write_run

    from piibench.datasets import challenge

    store = PredictionStore(tmp_path / "predictions")
    docs = challenge.load()
    # A model that finds only the first name of every document.
    _write_run(store, "first-only", "challenge", docs, lambda d: d.gold[:1])
    settings = directory.Settings(coverages=(0.5, 1.0), seed=0, bases=("first-only",))

    summary = report.collect(store, ensemble_defs={}, directory_settings=settings)
    rows = summary["directory"]["challenge"]["rows"]
    by_key = {(r["base"], r["coverage"]): r for r in rows}
    base = by_key[("first-only", 0.0)]
    assert base["leaked"] > 0
    # Adding a directory never leaks more, and a full directory leaks nothing.
    assert by_key[("first-only", 0.5)]["leaked"] <= base["leaked"]
    assert by_key[("first-only", 1.0)]["leaked"] == 0
    assert by_key[(None, 1.0)]["leaked"] == 0
    # A full directory has no outsiders; a half one leaks only outsiders.
    assert by_key[(None, 1.0)]["outside"] == 0
    half = by_key[(None, 0.5)]
    assert half["outside"] > 0 and half["leaked"] == half["leaked_outside"]
    # The simulated directory never becomes the paired reference.
    assert "directory" not in str(summary["paired"].get("challenge", {}).get("reference"))

    md = report.markdown(summary)
    assert "### Simulated company directory" in md
    assert "### Cost of a recall target" in md


def test_cost_table_marks_unreachable_targets():
    r = {"metrics": {"leak_free_recall": 0.9}, "at_recall": {"0.99": None}}
    assert "| m | – |" in "\n".join(report._cost_table({"m": r}))


def test_speed_times_the_directory_matcher_on_cpu(tmp_path):
    from piibench import speed

    store = speed.SpeedStore(tmp_path / "speed")
    speed.measure_all([], "challenge", "cpu", 20, with_directory=True, store=store)
    [result] = store.all()
    assert (result["model"], result["device"], result["documents"]) == ("directory-100", "cpu", 20)
    assert result["chars_per_second"] > 0
    assert result["dataset"] == "challenge" and "python" in result["environment"]


def test_largest_matcher_uses_the_largest_coverage():
    settings = directory.Settings(coverages=(0.5, 0.8), seed=0, bases=())
    name, _ = directory.largest_matcher([], settings)
    assert name == "directory-80"
