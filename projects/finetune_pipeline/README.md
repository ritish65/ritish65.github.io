# Project 7 — Fine-tuning Data Pipeline

Everything that must happen *before* GPU training: data curation, deduplication,
PII compliance, formatting, contamination-free splitting, and honest
base-vs-fine-tuned evaluation.

## Why it's built this way (interview talking points)

- **Model quality is bounded by data quality** — most fine-tuning work is curation,
  not training. Every stage here emits auditable stats: what was dropped, why, how much.
- **Near-dedup via shingle overlap** — exact dedup is trivial; near-duplicates
  (paraphrases, copy-edits) are what actually cause memorization and train/eval
  leakage. Jaccard similarity over token shingles catches them.
- **PII scrubbing integrated, not aspirational** — the pipeline injects the
  `llmops_toolkit` redactor; examples are scrubbed *and kept* rather than dropped,
  because deleting every PII-touching medical example would gut the dataset.
  Cross-project reuse is intentional architecture.
- **Contamination detection is the credibility check** — if train overlaps eval,
  your metrics are fiction. Shingle-similarity leakage detection runs on every
  split. Most portfolio projects never think of this; production teams live it.
- **Before/after comparison with regression detection** — aggregate improvement
  hides per-case regressions, and regressions are what users scream about.
  `compare.py` reports improved vs regressed cases and a ship/no-ship verdict.
- **Honest scope** — no fake "I trained a 7B model" claims. This is the pipeline
  that feeds training infra (axolotl/TRL/vertex); the data contracts, validation,
  and evaluation are the engineering.

## Run

```
python projects/finetune_pipeline/demo.py
python -m pytest projects/finetune_pipeline -v
```

The demo curates the noisy sample dataset (`data/raw_samples.jsonl` — seeded with
exact dupes, near-dupes, junk, and PII) and shows each filter catching its target.

## Files

```
pipeline.py   quality filters, exact+near dedup, PII integration, formatting, splitting, contamination
compare.py    base vs fine-tuned eval comparison with per-case regression detection
data/         noisy raw samples (the demo's input) + curated output
tests/        filter correctness, dedup boundaries, leakage detection, comparison semantics
```
