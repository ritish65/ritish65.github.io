# Project 1 — Agentic Clinical Documentation Assistant

A multi-agent system that drafts clinical encounter notes from transcripts using a
**planner → extractor → drafter → critic** pipeline with a self-correction loop,
hard safety guardrails, and a human-in-the-loop checkpoint before finalization.

## Why it's built this way (interview talking points)

- **Custom state-graph runtime** (`graph.py`, ~100 lines) — nodes, edges, conditional
  routing, step budgets, execution traces. Same primitives as LangGraph, implemented
  from scratch to demonstrate the orchestration model is understood, not just imported.
- **Tools for facts, LLM for language** — ICD-10 coding, vitals extraction, drug
  interaction checks, and allergy parsing are deterministic tools. The LLM only writes
  narrative. Hallucinating a wrong ICD-10 code is a patient-safety bug, so the
  architecture makes it impossible by construction.
- **Critic loop with a hard revision budget** — the critic's open issues route the
  graph back to the drafter; `max_revisions` and the graph step budget prevent
  runaway agent loops (a real production failure mode).
- **Safety node is non-negotiable** — `safety_check` can fail the pipeline regardless
  of what any LLM wrote. Guardrails are enforced by code, not prompts.
- **Human-in-the-loop** — the note cannot finalize without explicit approval;
  rejection halts the graph via a control-flow exception.

## Run

```
python projects/clinical_docs_agent/demo.py            # auto-approved run
python projects/clinical_docs_agent/demo.py --review   # interactive review checkpoint
python -m pytest projects/clinical_docs_agent -v
```

Offline by default (rule-based mock LLM). Set `OPENAI_API_KEY` to use a real model.

## Files

```
graph.py      state-graph runtime: nodes, edges, conditional routing, traces, budgets
state.py      typed shared state flowing through the pipeline
tools.py      deterministic clinical tools (ICD-10, vitals, interactions, negation-aware)
agents.py     planner / extractor / drafter / critic / safety / human-review / finalize
pipeline.py   graph assembly, mock LLM scripting, entrypoint
tests/        graph semantics, tool correctness, critic loop, HITL rejection
```
