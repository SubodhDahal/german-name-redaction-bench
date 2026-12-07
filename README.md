# german-name-redaction-bench

Which open model should redact **German person names** on-premise, before text goes to
an LLM?

Two settings are covered: German text, and English text written in a company based in
Germany, where English is the company language and German colleagues work alongside
international ones (`challenge-en`).

This repository compares open PII and NER models on that single question. It is built to
be read: one small file per model adapter, one scoring module, pinned model revisions and
dependencies, and tests for every piece of scoring logic.

- **PII** (personally identifiable information) is anything that identifies a person: a
  name, an e-mail address, a phone number, an IBAN. PII models are trained to find these
  in text so they can be masked.
- **NER** (named entity recognition) is the general task of tagging names of people,
  organisations and places in text. NER models are not built for privacy, but their
  person label lets them redact names too. GLiNER models are NER models that are prompted
  with label names; here they are prompted with PII labels.

Only person names are scored, so both kinds of model compete on the same task.

> Status: first full run done (December 2026). The raw predictions from that run are committed in `results/predictions/`, so `piibench fetch` followed by `piibench report` reproduces every number without running a model. See "Known caveats".

## How this was built

I designed the evaluation: the question, the datasets, the metrics and the decision
rules. Each rule was fixed before the run it applied to, and the few choices made after
seeing results are listed under "Known caveats". Claude Opus 5.5 wrote the code and
generated the two challenge sets under my direction. I reviewed both sets myself
(German at B2 level).

Nobody has peer-reviewed the method or the results, so the repository is set up to be
checked: model revisions and dependencies are pinned, every piece of scoring logic has
tests, and `piibench run` followed by `piibench report` regenerates every number.

## What is compared

| Model | Hugging Face id | Licence | Why it is here |
|---|---|---|---|
| OpenAI Privacy Filter | `openai/privacy-filter` | Apache-2.0 | PII model, "primarily English" |
| OpenMed multilingual v2 | `OpenMed/privacy-filter-multilingual-v2` | Apache-2.0 | Multilingual fine-tune of the above, incl. German |
| Fastino GLiNER2 PII multi | `fastino/gliner2-privacy-filter-PII-multi` | Apache-2.0 | Multilingual zero-shot PII, incl. German |
| NVIDIA GLiNER-PII | `nvidia/gliner-PII` | NVIDIA Open Model License | English PII, reference point |
| Piiranha v1 | `iiiorg/piiranha-v1-detect-personal-information` | CC BY-NC-ND 4.0 | Multilingual PII, incl. German |
| GLiNER multi PII v1 | `urchade/gliner_multi_pii-v1` | Apache-2.0 | Strongest public result on the Syntriq leaderboard |
| Flair NER German large | `flair/ner-german-large` | None stated; non-commercial (see note) | Classic German NER baseline |
| spaCy `de_core_news_lg` | spaCy model | MIT | Classic German NER baseline |
| Flair NER English large | `flair/ner-english-large` | None stated; non-commercial (see note) | English NER baseline (`challenge-en`) |
| spaCy `en_core_web_lg` | spaCy model | MIT | English NER baseline (`challenge-en`) |
| Tarn German PII base | `syntriq/tarn-german-pii-base` | Apache-2.0 | Syntriq's own model; tops its own benchmark |
| Tarn German PII large | `syntriq/tarn-german-pii-large` | Apache-2.0 | Syntriq's own model, larger encoder |
| Tarn German PII GLiNER | `syntriq/tarn-german-pii-gliner-base` | Apache-2.0 | Syntriq's German fine-tune of GLiNER multi PII v1 |
| nobody-pii-de | `naeyn/nobody-pii-de` | Apache-2.0 | German-first fine-tune of GLiNER multi PII v1 |

Exact revisions are pinned in `config/models.toml`.

**Licence note.** Piiranha (CC BY-NC-ND) and the ai4privacy dataset are restricted to
non-commercial use. The Flair library is MIT, but the two Flair model cards state no
licence, and Flair lists both models in its
[Flair 1.0 collection](https://huggingface.co/collections/flair/flair-10-all-classic-models-6ab4f54320e275364f404780),
labelled "Noncommercial use only". They are included here because this is non-commercial research. If
your use is commercial, leave them out with `--models` / `--datasets`.

## What is measured

See [ANNOTATION.md](ANNOTATION.md) for the full rules. In short, the headline number is
**leak-free mention recall**: the share of person names that are fully masked. It is
reported alongside per-person recall, overlap precision, F2, F5, strict F1, over-redaction
and speed, with bootstrap confidence intervals and a paired bootstrap test against the
best model on each dataset.

Five **union ensembles** (mask a span if either model flags it) are scored from the
members' saved predictions; see `config/ensembles.toml`. Three were chosen on the
GermEval dev split before their test numbers were seen (`piibench labels` scores every
pair of eight candidates there):

- Flair + GLiNER multi: fewest leaked names, the rule fixed in advance (13 of 711).
- Flair + nobody-pii-de: most precise pair within 3 leaks of that (16 leaks, 85% against
  56% precision). This rule was written after seeing the dev table.
- GLiNER2 + nobody-pii-de: fewest leaks among pairs whose licences allow commercial use
  (15, tied with GLiNER2 + Tarn base and broken on over-redaction). Also written after
  seeing the dev table.

The other two (GLiNER2 + Flair, GLiNER2 + nvidia-gliner) were picked after seeing test
results, so their numbers are a little optimistic.

Two more tables per dataset look at redaction as part of a product:

- **Cost of a recall target.** For leak-free recall of 95, 98 and 99%, the threshold that
  gets there with the highest precision, and how much harmless text it masks. The
  threshold is chosen on the scored data, so this is a best case.
- **Simulated company directory.** A company assistant can know its colleagues' names,
  which no model does. A dictionary matcher (`src/piibench/directory.py`) masks every
  name in a directory of known people, simulated from the dataset's gold names at 50%, 80%
  and 100% coverage (`config/directory.toml`), alone and added to three bases.

## Known caveats

Read these before quoting any number.

- **No outside review.** Claude Opus 5.5 wrote the code under my direction, and nobody
  has peer-reviewed the method or the results (see "How this was built").
- **Choices made after seeing results.** Two of the five unions (GLiNER2 + Flair and
  GLiNER2 + nvidia-gliner) came from the single-model ranking, so their numbers are a
  little optimistic. The other three were chosen on the GermEval dev split before their
  test numbers were seen, two of them by rules written after seeing the dev results. Two staff-list matcher gaps (the comma in "Surname, Firstname"
  and lone particles like "van Gaal") were fixed after seeing what a full directory
  missed. Recall-target thresholds are picked on the same data they are scored on, so
  they are a best case.

- **Decoding.** The three token classifiers (OpenAI Privacy Filter, OpenMed, Piiranha)
  are decoded with a plain per-token argmax. OpenAI also ships an optional Viterbi decoder
  with calibrated biases, which is not used here, so these models may be slightly
  understated.
- **Generic `person` label.** GLiNER models queried with `person` also tag pronouns
  (`er`, `sie`, `ich`) and generic person nouns (`Menschen`, `Mutter`). On GermEval
  this is most of their false positives. It leaks nothing, but it over-redacts. Other
  wordings were tried on the GermEval dev split only (`piibench labels`); none met the
  rule fixed in advance, so the original labels stay. Label descriptions do cut GLiNER2's
  false positives, at a cost in recall; see `results/labels/report.md`.
- **Contamination.** OpenMed v2 was trained on ai4privacy, and Piiranha uses its exact
  label scheme. Their ai4privacy numbers are flagged in the report and should not be
  compared with the other models. Flair's German model card lists only CoNLL-03 as
  training data, with no mention of GermEval.
- **Piiranha on natural German text.** It finds almost no names outside ai4privacy-style
  text. This was checked against the reference `transformers` pipeline, so it is model
  behaviour, not an adapter bug.
- **Vendor models and home data.** Syntriq trained Tarn on data from the generators that
  produced its own benchmark, so Tarn's `syntriq` scores carry a 🏠 flag; its fair test is
  GermEval and the two challenge sets. nobody-pii-de was trained on another ai4privacy
  release, so it is flagged the same way on `ai4privacy`. nobody-pii-de is scored as the
  bare GLiNER model, without the rules and boundary fixes of its `nobody` pipeline.
  Tarn's token classifiers are decoded with the same argmax as the other token
  classifiers, not the `aggregation_strategy="simple"` of their model card.
- **InnoGE deckname is not included.** It is a licensed container with no public
  weights, so it can't be pinned or rerun here. Its own published results are on GermEval
  and German legal text (LER), so GermEval would be home data for it too.
- **GermEval is not untouched by this benchmark either.** GLiNER labels and three of the
  unions were chosen on the GermEval *dev* split; the test split was not used for any
  choice.
- **Per-person recall** groups mentions into people by name (ANNOTATION.md). No dataset
  marks this, so it is an approximation.
- **The directory is simulated from gold names.** It knows each person by their longest
  mention, including nicknames it can't link to a full name, so it is a best case for the
  people it holds. It matches single tokens, so it also protects outsiders who share a
  first name or surname with a known person. Synthetic data repeats names more than real
  text (Syntriq's 1,545 people share 1,231 name tokens), which inflates that effect; the
  report shows leaks among outsiders separately.
- **Challenge sets.** Both (`challenge`, `challenge-en`) were generated by Claude Opus 5.5 and
  reviewed by the author (German at B2 level), with no changes. No native speaker has
  checked them yet (see `data/challenge/README.md`). `challenge-en` is the only English
  data in the benchmark, so English results rest on 168 names.

## Datasets

See [DATASETS.md](DATASETS.md). Only the challenge set written for this project is
included. Third-party data is downloaded from its original source.

## Usage

```bash
uv sync --extra all                     # models: hf, gliner, gliner2, spacy (CUDA if available)
uv run --extra all piibench fetch       # download third-party datasets into data/external/
uv run --extra all piibench run --datasets challenge,challenge-en,syntriq,germeval
uv run --extra all piibench run --datasets ai4privacy --limit 2000   # optional, non-commercial

# Flair needs transformers<5, which conflicts with the `hf` extra, so it gets its own
# environment (.venv-flair). Predictions are saved per model, so the report picks up both.
export UV_PROJECT_ENVIRONMENT=.venv-flair
uv run --extra flair piibench run --models flair-ner-german-large --datasets challenge,challenge-en,syntriq,germeval
uv run --extra flair piibench run --models flair-ner-german-large --datasets ai4privacy --limit 2000   # optional, non-commercial
uv run --extra flair piibench run --models flair-ner-english-large --datasets challenge-en
uv run --extra flair piibench speed --models flair-ner-german-large --device auto
unset UV_PROJECT_ENVIRONMENT

# Speed is measured separately from quality, on GPU and on CPU. `all` includes the
# staff-list matcher (`--models directory`), which always runs on CPU.
uv run --extra all piibench speed --device auto
uv run --extra all piibench speed --device cpu

# Full CPU passes of the same runs, saved to results/predictions-cpu/ and never scored.
# The report times each full pass on both devices and counts documents whose spans differ.
# Repeat each `run` line above with --cpu-pass (Flair in its own environment, as above).
uv run --extra all piibench run --datasets challenge,challenge-en,syntriq,germeval --cpu-pass

uv run --extra all piibench report      # results/report.md, results/summary.json, results/charts/
uv run --extra all piibench report --render-only  # redraw report.md and charts from summary.json

# Settings checks on the GermEval dev split (never part of the report): GLiNER label
# wording, and unions of the strongest models. Needs dev runs of the union candidates,
# Flair included (see ANNOTATION.md, "Choosing settings without touching test data").
uv run --extra all piibench fetch --datasets germeval-dev
uv run --extra all piibench run --models fastino-gliner2-pii-multi,nvidia-gliner-pii,gliner-multi-pii-v1 --datasets germeval-dev
UV_PROJECT_ENVIRONMENT=.venv-flair uv run --extra flair piibench run --models flair-ner-german-large --datasets germeval-dev
uv run --extra all piibench labels      # results/labels/report.md
uv run pytest                           # scoring, chunking, decoding, loaders, report
```

Always pass the same `--extra` to `uv run`: without it, uv re-syncs the environment and
removes the model libraries.

`--device auto` (the default) picks the GPU with the most memory and hides all others
from PyTorch, so on a machine with several GPUs the benchmark does not silently run on
the smallest one (and an old second GPU cannot break cuDNN). The GPU name is recorded in
every `results/predictions/*/*.meta.json`. Use `--device cuda:N` (nvidia-smi numbering)
to choose one explicitly.

On NixOS, PyTorch wheels cannot find the NVIDIA driver by themselves; export
`LD_LIBRARY_PATH=/run/opengl-driver/lib` first, or the benchmark falls back to CPU.

`--limit N` runs on a fixed random subset of N documents (the same subset for every
model), for quick checks.

`--cpu-pass` runs on the CPU whatever `--device` says and saves to
`results/predictions-cpu/` instead of `results/predictions/`. The scored runs stay where
they are, so a CPU pass never changes a score. The report's "Full passes on both devices"
table compares the two.

## Architecture

![piibench architecture: the CLI fetches datasets, runs models into the prediction store, and scores saved runs into results/summary.json, from which the report and charts are drawn](docs/architecture.svg)

The main path is `fetch` → `run` → `report`. Runs keep every span above a low score
floor, so the threshold is applied only at scoring. `report --render-only` redraws the
report from `results/summary.json` without scoring again. `labels` and `review` reuse the
runner and the Scored dataset.

## Layout

```
config/models.toml        model ids, pinned revisions, adapters, thresholds, licences
config/label_map.toml     which model labels count as a person name
config/ensembles.toml     unions of models, scored from saved predictions
config/directory.toml     simulated company directory: coverages, seed, bases
config/label_variants.toml GLiNER label wordings tried on the GermEval dev split
data/challenge/           German and English name challenge sets (this repo, MIT)
src/piibench/spans.py     the two data types everything else uses
src/piibench/scoring.py   all metrics, scored once per run (read this first)
src/piibench/chunking.py  shared splitting of long documents
src/piibench/datasets/    one loader per dataset
src/piibench/models/      one adapter per model family
src/piibench/run.py       runs models over datasets
src/piibench/predictions.py saves and loads runs (raw predictions + settings)
src/piibench/ensembles.py union ensembles, built from saved runs
src/piibench/scored.py    the runs on one dataset that can be compared, each scored once
src/piibench/directory.py simulated company directory and its dictionary matcher
src/piibench/stats.py     bootstrap confidence intervals, threshold sweep
src/piibench/speed.py     timing loop, speed measurements and their store
src/piibench/report.py    scores runs into the summary, draws tables and charts from it
src/piibench/summary.py   saves and loads results/summary.json, rules renderers share
src/piibench/labels.py    label-wording and union checks on the GermEval dev split
src/piibench/review.py    challenge-set review sheets: export, apply, agreement
CONTEXT.md                glossary: run, prediction store, union ensemble, challenge set
tests/                    hand-checked cases for all of the above
```

## Licence

Code and the challenge set are released under the MIT License. Models and third-party datasets
keep their own licences and are not redistributed here.
