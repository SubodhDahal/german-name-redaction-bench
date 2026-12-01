# german-name-redaction-bench

Which open model should redact **German person names** on-premise, before text goes to
an LLM?

This repository compares open PII and NER models on that single question. It is built to
be read: one small file per model adapter, one scoring module, pinned model revisions and
dependencies, and tests for every piece of scoring logic.

> Status: first full run done (December 2026). Results are regenerated locally and not committed; see "Known caveats".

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

## Known caveats

Read these before quoting any number.

- **Decoding.** The three token classifiers (OpenAI Privacy Filter, OpenMed, Piiranha)
  are decoded with a plain per-token argmax. OpenAI also ships an optional Viterbi decoder
  with calibrated biases, which is not used here, so these models may be slightly
  understated.
- **Generic `person` label.** GLiNER models queried with `person` also tag pronouns
  (`er`, `sie`, `ich`) and generic person nouns (`Menschen`, `Mutter`). On GermEval
  this is most of their false positives. It leaks nothing, but it over-redacts. Labels
  were fixed before the run and were not tuned on test data.
- **Contamination.** OpenMed v2 was trained on ai4privacy, and Piiranha uses its exact
  label scheme. Their ai4privacy numbers are flagged in the report and should not be
  compared with the other models.
- **Piiranha on natural German text.** It finds almost no names outside ai4privacy-style
  text. This was checked against the reference `transformers` pipeline, so it is model
  behaviour, not an adapter bug.
- **Challenge set.** It was drafted with an LLM and is pending human review
  (`data/challenge/README.md`).

## Datasets

See [DATASETS.md](DATASETS.md). Only the challenge set written for this project is
included. Third-party data is downloaded from its original source.

## Usage

```bash
uv sync --extra all                     # models: hf, gliner, gliner2, spacy (CUDA if available)
uv run --extra all piibench fetch       # download third-party datasets into data/external/
uv run --extra all piibench run --datasets challenge,syntriq,germeval
uv run --extra all piibench run --datasets ai4privacy --limit 2000   # optional, non-commercial

# Flair needs transformers<5, which conflicts with the `hf` extra, so it gets its own
# environment (.venv-flair). Predictions are saved per model, so the report picks up both.
export UV_PROJECT_ENVIRONMENT=.venv-flair
uv run --extra flair piibench run --models flair-ner-german-large --datasets challenge,syntriq,germeval
uv run --extra flair piibench speed --models flair-ner-german-large --device auto
unset UV_PROJECT_ENVIRONMENT

# Speed is measured separately from quality, on GPU and on CPU.
uv run --extra all piibench speed --device auto
uv run --extra all piibench speed --device cpu

uv run --extra all piibench report      # results/report.md, results/summary.json, results/charts/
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
src/piibench/stats.py     bootstrap confidence intervals, threshold sweep, speed
src/piibench/report.py    turns predictions into tables and charts
tests/                    hand-checked cases for all of the above
```

## Licence

Code and the challenge set are released under Apache-2.0. Models and third-party datasets
keep their own licences and are not redistributed here.
