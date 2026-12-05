# Project 2 — Medical Knowledge RAG Platform

A retrieval-augmented generation platform over a medical knowledge base with
hybrid retrieval, reranking, query rewriting, caching, and a quantitative eval
harness with ship/no-ship quality gates.

## Why it's built this way (interview talking points)

- **Hybrid retrieval** — dense embeddings (semantic) + BM25 (exact terminology)
  fused with Reciprocal Rank Fusion. Medical text needs both: embeddings miss
  exact drug names/codes; BM25 misses paraphrases. RRF is used because dense and
  sparse scores are on incomparable scales — rank fusion is robust to that.
- **BM25 implemented from scratch** (`bm25.py`) — Robertson IDF, length
  normalization, k1/b parameters. Understanding beats importing.
- **Reranker as a second stage** (`rerank.py`) — retrieval optimizes recall,
  reranking optimizes precision. Interpretable feature-weighted model stands in
  for a cross-encoder: same architecture, fully testable offline.
- **Query rewriting** — layperson terms expand to clinical synonyms
  ("heart attack" → "myocardial infarction") via expansion, not replacement,
  preserving recall. Eval set proves it matters.
- **Evals as a gate, not a vanity metric** — `evals/runner.py` measures
  hit-rate@k, MRR, citation coverage, and required-term presence against
  hard thresholds, and exits nonzero if quality regresses.
- **Latency instrumentation per stage** — retrieval vs generation split on
  every answer; TTL cache demonstrates the repeat-query latency win.

## Run

```
python projects/medical_rag/demo.py                          # demo questions
python projects/medical_rag/demo.py "your own question"      # custom question
python projects/medical_rag/evals/runner.py                  # eval gate
python -m pytest projects/medical_rag -v                     # tests
```

Offline by default (deterministic hashing embeddings + extractive mock LLM).
Set `OPENAI_API_KEY` to use real embeddings + generation.

## Current eval results (offline, 8-doc knowledge base)

```
retrieval_hit_rate  1.00  (threshold 0.75)  PASS
mrr                 1.00  (threshold 0.55)  PASS
citation_coverage   1.00  (threshold 0.90)  PASS
term_presence       0.92  (threshold 0.70)  PASS
```

## Files

```
chunking.py     sentence-aware chunking with overlap
embeddings.py   hashing embedder (offline) + OpenAI adapter, cosine
bm25.py         BM25 sparse retrieval from scratch
vectorstore.py  in-memory cosine vector store
hybrid.py       reciprocal rank fusion
rerank.py       feature-based second-stage reranker
query.py        query rewriting/expansion + TTL cache
pipeline.py     retrieve -> fuse -> rerank -> cite-generation, instrumentation
evals/          evalset.jsonl + runner with quality gates
```
