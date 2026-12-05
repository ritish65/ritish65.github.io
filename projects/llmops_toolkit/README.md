# Project 3 — LLMOps & Guardrails Toolkit

The infrastructure layer that makes GenAI features safe to ship in
compliance-sensitive environments: versioned prompts, regression evals,
PII redaction, hallucination detection, output validation, and cost/latency
observability.

## Why it's built this way (interview talking points)

- **Prompts are code** — `prompt_registry.py` versions them immutably with
  content hashing and strict template rendering (missing/extra variables are
  errors, not silent corruption). Prompt changes go through the same eval gate
  as code changes.
- **PII redaction happens before the model** — not after. Detection combines
  regex with validation heuristics (Luhn checksum for cards, SSN structural
  rules) to kill false positives. Two modes: irreversible redaction (default)
  and reversible tokenization via a vault for re-identification workflows.
- **Hallucination detection is deterministic where possible** — numbers in the
  answer must exist in the sources (the most dangerous hallucination vector in
  medicine/finance), entities must be source-traceable, citations must be valid
  and present on factual sentences. No "LLM judging itself" circularity.
- **Never parse-and-pray** — every structured LLM response is validated against
  a schema at the trust boundary. The validator tolerates markdown fences and
  prose-wrapped JSON because real models do that.
- **Observability is non-optional** — per-feature call counts, error rates,
  token usage, cost in USD, mean/p95 latency, exported as JSONL spans and a
  rendered dashboard.

## Run

```
python projects/llmops_toolkit/demo.py     # full safe-shipping workflow demo
python -m pytest projects/llmops_toolkit -v
```

## Files

```
pii.py               PII scan/redact/tokenize with checksum validation
grounding.py         numeric fidelity, entity fidelity, citation coverage/validity
validation.py        dependency-free JSON-schema-ish output validation
prompt_registry.py   immutable versioned prompts, strict rendering, content hashing
eval_harness.py      regression suites, composable scorers, ship gates, cost tracking
tracing.py           spans, aggregation, JSONL export, text dashboard
prompts/             prompt template files (v1/v2 to demonstrate versioning)
evals/               regression case files (JSONL)
```
