# german-name-redaction-bench

Which open model should redact **German person names** on-premise, before text goes to
an LLM?

This repository compares open PII and NER models on that single question. It is built to
be read: one small file per model adapter, one scoring module, pinned model revisions and
dependencies, and tests for every piece of scoring logic.

> Status: work in progress. No results are published yet.

## What is compared

| Model | Hugging Face id | Licence | Why it is here |
|---|---|---|---|
| OpenAI Privacy Filter | `openai/privacy-filter` | Apache-2.0 | PII model, "primarily English" |
| OpenMed multilingual v2 | `OpenMed/privacy-filter-multilingual-v2` | Apache-2.0 | Multilingual fine-tune of the above, incl. German |
| Fastino GLiNER2 PII multi | `fastino/gliner2-privacy-filter-PII-multi` | Apache-2.0 | Multilingual zero-shot PII, incl. German |
| NVIDIA GLiNER-PII | `nvidia/gliner-PII` | NVIDIA Open Model License | English PII, reference point |
| Piiranha v1 | `iiiorg/piiranha-v1-detect-personal-information` | CC BY-NC-ND 4.0 | Multilingual PII, incl. German |
| GLiNER multi PII v1 | `urchade/gliner_multi_pii-v1` | Apache-2.0 | Strongest public result on the Syntriq leaderboard |
| Flair NER German large | `flair/ner-german-large` | MIT | Classic German NER baseline |
| spaCy `de_core_news_lg` | spaCy model | MIT | Classic German NER baseline |

Exact revisions are pinned in `config/models.toml`.

**Licence note.** Piiranha (CC BY-NC-ND) and the ai4privacy dataset are restricted to
non-commercial use. They are included here because this is non-commercial research. If
your use is commercial, leave them out with `--models` / `--datasets`.

## What is measured

See [ANNOTATION.md](ANNOTATION.md) for the full rules. In short, the headline number is
**leak-free mention recall**: the share of person names that are fully masked. It is
reported alongside overlap precision, F2, strict F1, over-redaction and speed, each with
bootstrap confidence intervals.

## Datasets

See [DATASETS.md](DATASETS.md). Only the challenge set written for this project is
included. Third-party data is downloaded from its original source.

## Usage

```bash
uv sync --extra all              # or pick extras: hf, gliner, gliner2, spacy
uv run piibench fetch            # download third-party datasets into data/external/
uv run piibench run --models all --datasets challenge,syntriq,germeval

# Flair needs transformers<5, which conflicts with the `hf` extra, so it gets its own run.
# Predictions are written per model, so the report picks both runs up.
uv run --extra flair piibench run --models flair-ner-german-large --datasets challenge,syntriq,germeval
uv run piibench report           # Markdown tables + charts in results/
uv run pytest                    # tests for scoring, chunking, label mapping, loaders
```

## Layout

```
config/models.toml        model ids, pinned revisions, adapters, thresholds, licences
config/label_map.toml     which model labels count as a person name
data/challenge/           German name challenge set (this repo, Apache-2.0)
src/piibench/spans.py     the two data types everything else uses
src/piibench/scoring.py   all metrics (read this first)
src/piibench/chunking.py  shared splitting of long documents
src/piibench/datasets/    one loader per dataset
src/piibench/models/      one adapter per model family
src/piibench/run.py       runs models over datasets, writes raw predictions
src/piibench/report.py    turns predictions into tables and charts
tests/                    hand-checked cases for all of the above
```

## Licence

Code and the challenge set are released under Apache-2.0. Models and third-party datasets
keep their own licences and are not redistributed here.
