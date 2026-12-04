# Domain glossary

Terms used in the code, docs and architecture discussions. Scoring terms (leak-free
recall, protected mention, overlap precision, …) are defined in ANNOTATION.md.

**Run**
: One model's saved predictions on one dataset, plus the settings it ran with (default
  threshold, licence, environment, number of documents). A run is *complete* only if
  it finished every document it set out to predict; an incomplete run is never scored
  as if it were complete.

**Prediction store**
: Where runs are saved and loaded (`src/piibench/predictions.py`). It alone knows the
  on-disk format (`<root>/<model>/<dataset>.jsonl` + `.meta.json`) and decides whether
  a run is complete. Benchmark runs live under `results/predictions/`; the dev-split
  runs of the label selection live under `results/labels/predictions/`.

**Partial run**
: A complete run that lacks some of the documents its dataset's runs are expected to
  cover. It is skipped like an incomplete run, so no table compares models on different
  documents. A `--limit` sample is the same for every model, so a sampled dataset is not
  partial; the label selection's union check expects the whole split.

**Scored dataset**
: The runs on one dataset that can be compared, plus their unions, each scored once
  (`src/piibench/scored.py`). It decides which runs are skipped (incomplete or partial)
  and answers the paired comparison; the report, the label selection's union check and
  the review hints all start from it.

**CPU pass**
: A second run of a model on a dataset, made on the CPU with `piibench run --cpu-pass`
  and saved under `results/predictions-cpu/`. It is never scored. The report uses it to
  time a full pass on the CPU and to count documents whose spans differ from the scored
  run, which is usually on the GPU.

**Summary**
: The scored results of every reported dataset, built by `piibench report` and saved as
  `results/summary.json` (`src/piibench/summary.py`). The report tables and charts are
  drawn from the summary alone, in its JSON shape, so `piibench report --render-only`
  redraws them without scoring again.

**Speed measurement**
: A model timed one document at a time on a fixed sample of one dataset (`piibench speed`,
  200 syntriq documents by default), kept apart from runs in the speed store
  (`src/piibench/speed.py`, `results/speed/<model>-<device>.json`). Measuring again
  replaces it. Every timing in the benchmark, of a speed measurement or of a run, uses
  the same loop, which warms the model up on the first documents first. A union's speed
  is worked out from its members' measurements.

**Union ensemble**
: A run built from other runs (`src/piibench/ensembles.py`, config/ensembles.toml): a
  span is masked if any member flags it, each member at its own default threshold. It
  is scored like any other run, at threshold 0.0, on the documents all members share.

**Simulated company directory**
: A list of known people built from a dataset's gold names (`src/piibench/directory.py`,
  config/directory.toml), standing in for the staff list a company assistant could use.
  Its dictionary matcher produces a *simulated* run: derived from the data, never saved,
  never the reference of a paired comparison. *Coverage* is the share of the dataset's
  people in the directory; the rest are *outsiders*.

**Cost of a recall target**
: For a target leak-free recall, the threshold that reaches it with the highest overlap
  precision, read from a run's threshold curve (`stats.cost_at_recall`).

**Challenge set**
: Texts written for this benchmark (`data/challenge/`, `src/piibench/datasets/challenge.py`),
  names marked as `[[name]]`. Each text belongs to one *slice* (a hard case, described in
  data/challenge/README.md). *Negative slices* hold texts without names and measure
  false positives instead of recall.
