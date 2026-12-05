"""Demo: index the medical knowledge base and answer questions with citations.

    python projects/medical_rag/demo.py
    python projects/medical_rag/demo.py "your question here"
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from medical_rag.pipeline import RAGPipeline

QUESTIONS = [
    "What are first-line medications for high blood pressure?",
    "What increases bleeding risk for patients on warfarin?",
    "What is the door-to-balloon time target for a heart attack?",
]


def main():
    kb = os.path.join(os.path.dirname(__file__), "data", "knowledge")
    pipeline = RAGPipeline()
    n = pipeline.index_directory(kb)
    print(f"indexed {n} chunks from {kb}\n")

    custom = [a for a in sys.argv[1:] if not a.startswith("--")]
    questions = custom or QUESTIONS

    for q in questions:
        ans = pipeline.query(q)
        print("=" * 70)
        print(f"Q: {q}")
        if ans.rewritten_query != q:
            print(f"   (rewritten: {ans.rewritten_query})")
        print(f"\nA: {ans.text}\n")
        print("sources:")
        for c in ans.citations[:3]:
            print(f"  [{c['ref']}] {c['doc_id']} / {c['chunk_id']}")
        print(f"\nretrieve: {ans.latency_ms['retrieve_ms']}ms · "
              f"generate: {ans.latency_ms['generate_ms']}ms · "
              f"cache: {'hit' if ans.cache_hit else 'miss'}")
        print()

    # repeat to demonstrate cache
    print("repeating first question to demonstrate cache...")
    ans = pipeline.query(questions[0])
    print(f"cache: {'hit' if ans.cache_hit else 'miss'} "
          f"(retrieve: {ans.latency_ms['retrieve_ms']}ms)")


if __name__ == "__main__":
    main()
