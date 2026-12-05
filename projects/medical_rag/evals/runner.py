"""RAG evaluation harness.

Measures what actually matters for retrieval quality, quantitatively:

  retrieval_hit_rate@k — did a relevant doc's chunk make the final reranked top-k?
  mrr                  — mean reciprocal rank of the first relevant chunk
  citation_coverage    — fraction of inline [n] citations that reference real sources
  term_presence        — fraction of cases where clinically-required terms appear
                         in the generated answer (a groundedness/helpfulness proxy)
  latency              — retrieval vs generation stage breakdown
  cache_hit_rate       — on a repeated pass over the evalset

Ship/no-ship thresholds are enforced as assertions — evals are a gate, not a vanity metric.

    python projects/medical_rag/evals/runner.py
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from medical_rag.pipeline import RAGPipeline

# Minimum acceptable quality gates for this knowledge base.
THRESHOLDS = {
    "retrieval_hit_rate": 0.75,
    "mrr": 0.55,
    "citation_coverage": 0.90,
    "term_presence": 0.70,
}


def load_evalset(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(pipeline: RAGPipeline, cases: list[dict], top_k: int = 5) -> dict:
    hit, rr_sum, cite_ok, cite_total = 0, 0.0, 0, 0
    term_ok = 0
    latencies = []
    details = []

    for case in cases:
        ans = pipeline.query(case["question"], final_k=top_k)
        retrieved_docs = [c["doc_id"] for c in ans.citations]
        relevant = set(case["relevant_docs"])

        # hit rate & MRR over the final reranked list
        first_rank = None
        for rank, doc_id in enumerate(retrieved_docs, start=1):
            if doc_id in relevant:
                first_rank = rank
                break
        if first_rank:
            hit += 1
            rr_sum += 1.0 / first_rank

        # citation validity
        refs_in_text = [int(r) for r in re.findall(r"\[(\d)\]", ans.text)]
        valid_refs = {c["ref"] for c in ans.citations}
        cite_total += len(refs_in_text)
        cite_ok += sum(1 for r in refs_in_text if r in valid_refs)

        # required clinical terms present in answer
        answer_lower = ans.text.lower()
        required = case.get("required_terms", [])
        if all(t.lower() in answer_lower for t in required):
            term_ok += 1

        latencies.append(ans.latency_ms)
        details.append({
            "question": case["question"],
            "rewritten": ans.rewritten_query,
            "hit": bool(first_rank),
            "rank": first_rank,
            "answer_preview": ans.text[:140],
        })

    n = len(cases)
    mean_ret = sum(l["retrieve_ms"] for l in latencies) / n
    mean_gen = sum(l["generate_ms"] for l in latencies) / n
    return {
        "n_cases": n,
        "retrieval_hit_rate": hit / n,
        "mrr": rr_sum / n,
        "citation_coverage": cite_ok / cite_total if cite_total else 0.0,
        "term_presence": term_ok / n,
        "mean_retrieve_ms": round(mean_ret, 2),
        "mean_generate_ms": round(mean_gen, 2),
        "details": details,
    }


def main() -> int:
    here = os.path.dirname(__file__)
    kb = os.path.join(here, "..", "data", "knowledge")
    pipeline = RAGPipeline(cache_ttl=600)
    n_chunks = pipeline.index_directory(kb)
    print(f"indexed {n_chunks} chunks from knowledge base\n")

    cases = load_evalset(os.path.join(here, "evalset.jsonl"))
    report = evaluate(pipeline, cases)

    # second pass to measure cache benefit
    for case in cases:
        pipeline.query(case["question"])

    print(f"{'metric':<24}{'value':>8}   {'threshold':>9}   status")
    print("-" * 55)
    failures = []
    for metric, threshold in THRESHOLDS.items():
        value = report[metric]
        ok = value >= threshold
        if not ok:
            failures.append(metric)
        print(f"{metric:<24}{value:>8.2f}   {threshold:>9.2f}   {'PASS' if ok else 'FAIL'}")

    print(f"\nlatency: retrieve {report['mean_retrieve_ms']}ms mean, "
          f"generate {report['mean_generate_ms']}ms mean")
    print(f"cache hit rate on repeat pass: {pipeline.cache.hit_rate:.0%}")

    print("\nsample answers:")
    for d in report["details"][:3]:
        print(f"  Q: {d['question']}")
        print(f"     hit={d['hit']} rank={d['rank']}  A: {d['answer_preview']}...")
        if d["rewritten"] != d["question"]:
            print(f"     rewritten: {d['rewritten']}")

    if failures:
        print(f"\nEVAL GATE FAILED: {failures}")
        return 1
    print("\nEVAL GATE PASSED — retrieval quality is ship-worthy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
