# Annotation and scoring conventions

This benchmark measures one thing: **does a person's name reach the LLM?**
Everything below follows from that question. Each rule is written so that a reviewer
can check it against the code in `src/piibench/scoring.py` and the challenge set in
`data/challenge/`.

## What is a person name (`PER`)

| Case | Gold span | Example (gold in **bold**) |
|---|---|---|
| Full name | first + last name | **Anna Müller** |
| First name only | the first name | Hallo **Jana**, |
| Surname only | the surname | Herr **Wolf** ruft zurück |
| Titles, salutations | **excluded** | Frau Dr. **Anna Müller**, Herrn **Becker** |
| Hyphenated / multi-part | whole name incl. particles | **Hans-Peter von der Heide**, **Lea Müller-Lüdenscheidt** |
| Genitive / possessive | name incl. suffix | **Müllers** Antrag |
| English possessive `'s` | **excluded** (a clitic, not part of the name) | **Jürgen**'s laptop, **Hans**' approval |
| English honorifics | **excluded**, like German titles | Ms. **Becker**, Mr **Schmidt** |
| Chat mention | the name, without `@` | @**Jana Schulz** |
| Initials attached to a name | included | **A. Schmidt**, **Jana K.** |
| Name inside an e-mail address | **not** `PER` (it is an e-mail) | jana.schulz@firma.de |
| Street named after a person | **not** `PER` (it is an address) | Krausestraße 4, Goethestraße |
| Company containing a surname | **not** `PER` (it is an organisation) | Müller GmbH, Bäckerei Schmidt |
| Surname used as a common noun | **not** `PER` | der Koch, ein Wolf, im Sommer |
| Famous / public figures | `PER` | **Angela Merkel** |

Adjacent name parts that a dataset labels separately (e.g. `GIVENNAME` + `SURNAME`)
are merged into one `PER` mention when only whitespace separates them, so every dataset
counts mentions the same way.

## How predictions are scored

All model labels that denote a person name are mapped to `PER` in
`config/label_map.toml`; every other label is dropped before scoring. Adjacent `PER`
predictions separated only by whitespace are merged (so `FIRSTNAME` + `LASTNAME` from a
model counts as one prediction).

1. **Leak-free mention recall (headline).** A gold mention is *protected* only if every
   non-whitespace character of it is covered by some prediction. A half-masked name
   ("Anna [PER]") counts as a leak.
2. **Character recall.** Share of gold name characters (excluding whitespace) that are
   covered. Shows *how much* of the leaking names leaked.
3. **Overlap precision.** A prediction is correct if it overlaps any gold mention. A
   prediction that additionally covers an adjacent title ("Dr. Anna Müller") is therefore
   not penalised: redacting "Dr." harms nothing.
4. **F2** from leak-free recall and overlap precision. F2 weights recall twice as much
   as precision, matching the cost asymmetry of redaction. **F5** (as in the Kaggle PII
   Data Detection competition) is reported next to it, to show whether a ranking depends
   on how heavily recall is weighted.
5. **Strict precision / recall / F1** (exact boundaries), for comparability with the NER
   literature. Before comparing, leading titles and salutations (see `TITLE_WORDS` in
   `scoring.py`, German and English), a trailing English possessive `'s` and surrounding
   punctuation (incl. `@`) are stripped from predictions, for the same reason as in rule 3.
6. **False-positive characters per 1,000 characters** of input: how much harmless text
   gets destroyed.

7. **Per-person recall.** A person counts as protected only if *every* mention of them in
   the document is protected, following the Text Anonymization Benchmark (Pilán et al.,
   2022): if "Frau Wolf" is masked twice and leaks once, the person leaks. See below for
   how mentions are grouped into people.

Scores are reported with 95% bootstrap confidence intervals, resampling whole documents.

### Grouping mentions into people

No dataset here marks which mentions refer to the same person, so `person_clusters()` in
`scoring.py` groups gold mentions within one document by name:

- Same name parts, allowing a genitive `-s`: "Anna Müller" = "Anna Müllers".
- Full names with the same first and last part: "Anna Müller" = "Anna Maria Müller".
  Initials are ignored: "J. Schulz" = "Jana Schulz".
- A one-part mention ("Müller", "Anna") joins the full name whose first or last part it
  matches, **only if exactly one** such person is in the document.

This is an approximation. It cannot tell apart two people with the same name, and it
does not link mentions across documents (GermEval sentences are separate documents, so
there per-person recall is almost the same as leak-free recall). It matters mainly on
Syntriq, where about half the people are named more than once.

### Comparing two models

Overlapping confidence intervals do not show that two models are equal. The report
therefore compares every model with the best single model on each dataset using a
**paired bootstrap**: both models are resampled on the same documents, 10,000 times, and
the report gives the difference in leak-free recall, its 95% interval and a two-sided
p-value. It also counts names that only one of the two protects. p-values are not
corrected for multiple comparisons. Models trained on a dataset are left out of its
comparison.

### Ensembles

`config/ensembles.toml` defines unions of models: a span is masked if any member flags
it, each at its own default threshold. Unions are scored from the members' saved
predictions, so they never see test data the members did not. Their speed is derived
from the members' speed runs, assuming the members run one after the other.

## Choosing settings without touching test data

Every model runs at the threshold its model card suggests, with the labels in
`config/label_map.toml`. Two choices were checked afterwards, on the **GermEval dev
split** (`germeval-dev`, 2,200 sentences, 711 names), which is never reported as a result:

1. **GLiNER label wording** (`piibench labels`, variants in `config/label_variants.toml`).
   The rule was fixed before the first run: keep variants whose dev leak-free recall is at
   most 0.5 points below the current label set's, then pick the highest overlap
   precision. If no variant beats the current precision, the labels stay as they are.
   Only a winning variant would run on the test sets.
2. **Which models to combine.** `config/ensembles.toml` was written after seeing test
   results, so every pairwise union of the four strongest models is also scored on dev
   (`results/labels/report.md`). The recommended union should be the one with the fewest
   leaked names there.
