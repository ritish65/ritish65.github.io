# Project 4 — Intelligent Claims Processing Automation

A revenue-cycle automation pipeline: extract structured data from claim
documents, validate with a config-driven rules engine, detect duplicates across
the batch, route each claim (auto-approve / review / reject) with explainable
reasons, and report operational metrics.

## Why it's built this way (interview talking points)

- **Extraction carries confidence scores** — every extracted field knows how
  much to trust itself; downstream routing keys off that contract. This is how
  you integrate ML/LLM extraction honestly: low-confidence output routes to
  humans instead of silently corrupting adjudication.
- **Rules are data, not scattered if-statements** — each rule is a named,
  severitized (error/warning), independently testable unit in a registry.
  Payer-specific rule packs plug in without touching engine code.
- **Real domain validation** — NPI check-digit verification per the CMS spec
  (Luhn with 80840 prefix), ICD-10/CPT format rules, cross-field consistency
  (total = sum of service lines), timely filing windows, unit plausibility.
- **Cross-claim intelligence** — duplicate detection across the batch
  (same member + DOS + CPT set), because fraud/waste signals are relational,
  not per-document.
- **Explainable routing** — every disposition carries human-readable reasons
  and review priority scoring. In claims, "the model said so" is not an
  acceptable audit trail.
- **Operational metrics** — auto-adjudication rate, rejection-reason
  distribution, review queue depth/priority, throughput in claims/sec.

## Run

```
python projects/claims_automation/demo.py
python -m pytest projects/claims_automation -v
```

## Sample batch output (8 synthetic claims)

```
AUTO-APPROVE: 1   REVIEW: 5   REJECT: 2
rejection reasons: valid_npi, total_matches_lines, diagnosis_present
review queue: duplicate pair, high-dollar knee surgery, timely filing, unit outlier
```

## Files

```
models.py      claim/service-line/issue/disposition domain model
extract.py     regex/rule extraction with per-field confidence
rules.py       validation rules registry + NPI check-digit + batch dedupe
routing.py     disposition logic with reasons and priority scoring
pipeline.py    batch processing + operational metrics report
data/claims/   8 synthetic claims covering every routing path
```
