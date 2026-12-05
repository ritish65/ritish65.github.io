# AI Engineering Projects — Ritish Khandelwal

Seven production-style projects covering the modern AI engineering surface:
GenAI, agentic AI, RAG, LLMOps, inference optimization, and fine-tuning.
Every project is **fully runnable offline** (deterministic mock LLM, zero cost)
and switches to a real provider automatically when `OPENAI_API_KEY` is set.

Pure Python 3.10+ standard library — no pip install required. Tests use `pytest`.

```
python -m pytest projects/ -v        # run all 110 tests
python projects/<project>/demo.py    # run a project demo
```

## Projects

| # | Project | What it demonstrates |
|---|---------|----------------------|
| 1 | [clinical_docs_agent](clinical_docs_agent/) | Multi-agent orchestration (planner → extractor → drafter → critic loop), custom state-graph runtime, tool use, human-in-the-loop checkpoints |
| 2 | [medical_rag](medical_rag/) | Hybrid retrieval (dense + BM25 + reciprocal rank fusion), from-scratch reranker, query rewriting, TTL caching, eval harness measuring hit-rate/MRR/faithfulness |
| 3 | [llmops_toolkit](llmops_toolkit/) | Versioned prompt registry, regression eval harness, PII redaction, hallucination/grounding checks, schema validation, cost/latency tracing with dashboard |
| 4 | [claims_automation](claims_automation/) | Document extraction pipeline, config-driven rules engine, exception routing, batch processing with auto-adjudication metrics |
| 5 | [agent_platform](agent_platform/) | Real MCP protocol (JSON-RPC over stdio), dynamic tool discovery, agent memory with decay, context compaction, streaming |
| 6 | [inference_engine](inference_engine/) | Continuous batching vs naive (3.3x TTFT win), PagedAttention-style KV cache, admission control, TTFT/TPOT/throughput benchmarking |
| 7 | [finetune_pipeline](finetune_pipeline/) | Data curation, shingle near-dedup, PII scrubbing integration, train/eval contamination detection, base-vs-tuned regression analysis |

## Design principles (the things interviewers ask about)

- **Provider abstraction** (`common/llm.py`) — all LLM access behind one protocol;
  deterministic offline tests; one-line swap to a real provider.
- **Evals before vibes** — projects 2 and 3 include quantitative eval harnesses
  with pass/fail thresholds, not just eyeballing outputs.
- **Guardrails as first-class citizens** — PII redaction, grounding checks, and
  schema validation are enforced in the pipeline, not bolted on.
- **Observability** — token usage, cost, and latency are instrumented at the
  LLM boundary and aggregated into reports.
