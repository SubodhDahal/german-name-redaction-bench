# Datasets

This repository ships **only** the challenge set it created (`data/challenge/`).
Third-party datasets are downloaded by you into `data/external/` (git-ignored) from their
original source, under their own licences. `piibench fetch` does this for the datasets
that allow automated download.

| Key | Dataset | Text type | Person labels used | Licence | Notes |
|---|---|---|---|---|---|
| `challenge` | German name challenge set (this repo) | Business e-mails, letters, tickets | `PER` | Apache-2.0 | Hard cases per slice. LLM-drafted, human-reviewed; see `data/challenge/README.md`. |
| `syntriq` | [syntriq/german-pii-benchmark](https://huggingface.co/datasets/syntriq/german-pii-benchmark) (`test.jsonl`, revision `f8e92ba`) | Synthetic German business documents, incl. OCR, AT/CH styles | `PERSON` | Apache-2.0 | Main dataset. LLM-generated; Syntriq's own models have a home advantage. |
| `germeval` | [GermEval 2014 NER](https://sites.google.com/site/germeval2014ner/data), test split | Wikipedia and news sentences | `B/I-PER` (outer layer only) | CC-BY 4.0 | Real-text reference, not business text. Pre-tokenised; we rejoin tokens with single spaces. `PERderiv` / `PERpart` are not names and are ignored. |
| `ai4privacy` | [ai4privacy/pii-masking-400k](https://huggingface.co/datasets/ai4privacy/pii-masking-400k), `data/validation/de.jsonl` | Synthetic template text | `GIVENNAME`, `SURNAME` | Custom, **non-commercial only** | ⚠️ **Contaminated for OpenMed v2**, which was trained on ai4privacy data. Reported separately with that warning. |

## Citations

- GermEval 2014: Benikova, Biemann, Reznicek (2014). *NoSta-D Named Entity Annotation for
  German: Guidelines and Dataset.* LREC 2014.
- syntriq/german-pii-benchmark: Syntriq GmbH (2026). Hugging Face.
- ai4privacy: AI4Privacy, *PII Masking 400k*. Hugging Face.
