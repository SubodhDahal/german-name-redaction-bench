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
   as precision, matching the cost asymmetry of redaction.
5. **Strict precision / recall / F1** (exact boundaries), for comparability with the NER
   literature. Before comparing, leading titles and salutations (see `TITLE_WORDS` in
   `scoring.py`, German and English), a trailing English possessive `'s` and surrounding
   punctuation (incl. `@`) are stripped from predictions, for the same reason as in rule 3.
6. **False-positive characters per 1,000 characters** of input: how much harmless text
   gets destroyed.

Scores are reported with 95% bootstrap confidence intervals, resampling whole documents.
