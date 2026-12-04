"""A simulated company directory: mask every name the company already knows.

A company assistant can know its colleagues' names (HR system, identity provider), which
no off-the-shelf model does. This module simulates that list and a dictionary matcher on
top of it, so the benchmark can measure what a directory adds to a model.

The directory is simulated from the gold names of the dataset itself (config/directory.toml):

- Each person in a document (scoring.person_clusters) becomes one entry: the tokens of their
  longest mention, standing in for the full name an HR system stores. A mention the
  person heuristic can't link to a full name ("Katha" next to "Katharina Weber") becomes
  an entry of its own, so the directory knows that nickname. A real directory stores
  official names, so this is optimistic for nicknames and first names used alone.
- Entries are de-duplicated across documents and shuffled with a fixed seed. A directory
  with coverage c holds the first c of them, so 50% is a subset of 80%, which is a subset
  of 100%. The rest stand for customers and other outsiders the company doesn't know.

The matcher masks every token that matches a directory token, ignoring case and allowing
umlaut spellings (Müller = Mueller = Muller) and a genitive -s ("Müllers"). Name particles
("von der", "de la") are masked when they lead into a matched name. It knows nothing
about context, so a colleague named Koch also masks "der Koch".

Directory runs are derived from the data, never saved, and marked `simulated`: they are
not models and never serve as the reference of a paired comparison.
"""

from __future__ import annotations

import random
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from piibench.models import CONFIG
from piibench.predictions import Run
from piibench.scoring import TITLE_WORDS, person_clusters
from piibench.spans import Document, Span

DIRECTORY = CONFIG / "directory.toml"

TOKEN = re.compile(r"\w[\w\-]*")
# Particles that can start the particle run of a name ("von der Heide", "de la Cruz").
LEAD_PARTICLES = frozenset(
    {"von", "vom", "van", "zu", "de", "del", "della", "di", "da", "dos", "du", "la", "le",
     "ten", "ter", "al", "el", "bin", "ibn"}
)  # fmt: skip
# Particles that may follow a lead particle but never start a run ("der" alone is an article).
PARTICLES = LEAD_PARTICLES | {"der", "den", "dem", "las", "los"}
# Lead particles that are also everyday words ("Grüße von Jana", "da ist Ben"): masked only
# after a first name or title, or as part of a longer run ("von der Heide").
WORD_PARTICLES = frozenset({"von", "vom", "zu", "da", "la", "le"})
_FOLD = [("ä", "ae"), ("ö", "oe"), ("ü", "ue")]
_TITLES = {t.rstrip(".") for t in TITLE_WORDS}


@dataclass(frozen=True)
class Settings:
    coverages: tuple[float, ...]
    seed: int
    # Runs or unions (config/ensembles.toml) the directory is added to.
    bases: tuple[str, ...]


def load(path: Path | None = None) -> Settings | None:
    """config/directory.toml; None if there is no file."""
    path = path or DIRECTORY
    if not path.exists():
        return None
    raw = tomllib.loads(path.read_text())
    return Settings(tuple(raw["coverages"]), raw["seed"], tuple(raw["bases"]))


def spellings(token: str) -> set[str]:
    """Lowercase spellings of a name token: Müller -> {müller, mueller, muller}."""
    low = token.lower().replace("ß", "ss")
    out = {low}
    for umlaut, digraph in _FOLD:
        out |= {s.replace(umlaut, digraph) for s in out} | {
            s.replace(umlaut, digraph[0]) for s in out
        }
    return out


def _name_parts(token: str) -> list[str]:
    """The token and its hyphen parts, without initials ("Hans-Peter" -> 3 parts)."""
    parts = [token, *token.split("-")] if "-" in token else [token]
    return [p for p in parts if len(p) > 1]


def _is_name_token(token: str) -> bool:
    low = token.lower()
    return len(token) > 1 and low not in PARTICLES and low not in _TITLES


def mention_entries(doc: Document) -> list[frozenset[str]]:
    """For each gold mention of `doc`, the directory entry of its person (may be empty)."""
    out: list[frozenset[str]] = [frozenset()] * len(doc.gold)
    for person in person_clusters(doc):
        longest = max(
            (doc.text[doc.gold[i].start : doc.gold[i].end] for i in person),
            key=lambda s: len(TOKEN.findall(s)),
        )
        entry = frozenset(t.lower() for t in TOKEN.findall(longest) if _is_name_token(t))
        for i in person:
            out[i] = entry
    return out


def entries(docs: list[Document]) -> list[frozenset[str]]:
    """One entry per person, de-duplicated across documents, in first-seen order."""
    seen: dict[frozenset[str], None] = {}
    for doc in docs:
        for entry in mention_entries(doc):
            if entry:
                seen.setdefault(entry, None)
    return list(seen)


def sample(all_entries: list[frozenset[str]], coverage: float, seed: int) -> list[frozenset[str]]:
    """The first `coverage` of the entries after a seeded shuffle (nested across coverages)."""
    order = sorted(all_entries, key=lambda e: sorted(e))
    random.Random(seed).shuffle(order)
    return order[: round(coverage * len(order))]


class Matcher:
    def __init__(self, directory: list[frozenset[str]]):
        self.known: set[str] = set()
        for entry in directory:
            for token in entry:
                for part in _name_parts(token):
                    if _is_name_token(part):
                        self.known |= spellings(part)

    def matches(self, token: str) -> bool:
        for part in _name_parts(token):
            forms = spellings(part)
            if len(part) > 3 and part.lower().endswith("s"):  # genitive: Müllers, Annas
                forms |= spellings(part[:-1])
            if forms & self.known:
                return True
        return False

    def __call__(self, text: str) -> list[Span]:
        tokens = list(TOKEN.finditer(text))
        hit = [self.matches(t.group()) for t in tokens]
        spans = [Span(t.start(), t.end()) for t, h in zip(tokens, hit, strict=True) if h]
        for i in (i for i, h in enumerate(hit) if h):
            spans += self._before(text, tokens, hit, i) + self._after(text, tokens, hit, i)
            # "Thies, Gerhardt", "Peter/Pietro Alberthal": punctuation inside a name.
            if i + 1 < len(tokens) and hit[i + 1]:
                gap = Span(tokens[i].end(), tokens[i + 1].start())
                if _JOINER.fullmatch(text[gap.start : gap.end]):
                    spans.append(gap)
        return sorted(set(spans))

    @staticmethod
    def _before(text: str, tokens: list, hit: list[bool], i: int) -> list[Span]:
        """Initials, O' prefixes and name particles that lead into matched token `i`."""

        def gap(j: int) -> str:
            return text[tokens[j].end() : tokens[j + 1].start()]

        # Initials and O'/D' prefixes: "H.-J. Wiese", "P. J. Hartmann", "O'Connor".
        j = i
        while (
            j > 0
            and not hit[j - 1]
            and _is_initial(tokens[j - 1].group())
            and _INITIAL_GAP.fullmatch(gap(j - 1))
        ):
            j -= 1
        if j < i:
            return [Span(tokens[j].start(), tokens[i].start())]
        # Particles: "Hans-Peter von der Heide", "Frau de la Cruz", but not "Grüße von Jana".
        while (
            j > 0
            and not hit[j - 1]
            and tokens[j - 1].group().lower() in PARTICLES
            and gap(j - 1).isspace()
        ):
            j -= 1
        while j < i and tokens[j].group().lower() not in LEAD_PARTICLES:
            j += 1
        if j == i:
            return []
        after_name = j > 0 and hit[j - 1] and gap(j - 1).isspace()
        after_title = j > 0 and tokens[j - 1].group().lower() in _TITLES
        distinct = tokens[j].group().lower() not in WORD_PARTICLES
        if after_name or after_title or distinct or i - j > 1:
            return [Span(tokens[j].start(), tokens[i].start())]
        return []

    @staticmethod
    def _after(text: str, tokens: list, hit: list[bool], i: int) -> list[Span]:
        """A trailing initial or regnal number: "Jana K.", "Ludwig XIV." (the dot included)."""
        k = i + 1
        if k >= len(tokens) or hit[k]:
            return []
        if not (_is_initial(tokens[k].group()) or _ROMAN.fullmatch(tokens[k].group())):
            return []
        end = tokens[k].end()
        if text[tokens[i].end() : tokens[k].start()].isspace() and text[end : end + 1] == ".":
            return [Span(tokens[i].end(), end + 1)]
        return []


# Between an initial and the next name part: "A. ", "H.-", "O'", "P. ".
_INITIAL_GAP = re.compile(r"\.?-?\s*|['’]")
# Punctuation between two parts of one name.
_JOINER = re.compile(r"\s*[,/]\s*")
_ROMAN = re.compile(r"[IVX]{1,4}")


def _is_initial(token: str) -> bool:
    return len(token) == 1 and token.isupper()


def largest_matcher(docs: list[Document], settings: Settings | None = None) -> tuple[str, Matcher]:
    """The matcher of the largest configured directory over `docs`, and its name.

    `settings` defaults to config/directory.toml; without one, the directory holds everyone.
    """
    settings = settings or load()
    coverage = max(settings.coverages) if settings else 1.0
    seed = settings.seed if settings else 0
    return name(coverage), Matcher(sample(entries(docs), coverage, seed))


def run(dataset: str, docs: list[Document], coverage: float, seed: int) -> Run:
    """The directory matcher's predictions on `docs`, as a simulated run."""
    all_entries = entries(docs)
    directory = sample(all_entries, coverage, seed)
    match = Matcher(directory)
    preds = {d.id: match(d.text) for d in docs}
    return Run(
        model=name(coverage),
        dataset=dataset,
        preds=preds,
        default_threshold=0.0,
        licence="n/a",
        environment={},
        documents=len(preds),
        complete=True,
        meta={
            "coverage": coverage,
            "seed": seed,
            "entries": len(directory),
            "all_entries": len(all_entries),
            "tokens": len(set().union(*directory)) if directory else 0,
            "all_tokens": len(set().union(*all_entries)) if all_entries else 0,
            "directory": directory,
        },
        simulated=True,
    )


def name(coverage: float) -> str:
    return f"directory-{round(100 * coverage)}"
