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

**Union ensemble**
: A run built from other runs (`src/piibench/ensembles.py`, config/ensembles.toml): a
  span is masked if any member flags it, each member at its own default threshold. It
  is scored like any other run, at threshold 0.0, on the documents all members share.

**Challenge set**
: Texts written for this benchmark (`data/challenge/`, `src/piibench/datasets/challenge.py`),
  names marked as `[[name]]`. Each text belongs to one *slice* (a hard case, described in
  data/challenge/README.md). *Negative slices* hold texts without names and measure
  false positives instead of recall.
