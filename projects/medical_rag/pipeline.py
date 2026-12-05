"""RAG pipeline: retrieve -> fuse -> rerank -> generate with citations.

Instrumentation is built in — every query returns a latency breakdown and
cache/retrieval metadata, because you can't optimize what you don't measure.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from common.llm import LLM, get_llm, RuleBasedLLM
from .bm25 import BM25Index
from .chunking import chunk_text, Chunk
from .embeddings import get_embedder, Embedder
from .hybrid import reciprocal_rank_fusion
from .query import rewrite_query, TTLCache
from .rerank import rerank
from .vectorstore import VectorStore


@dataclass
class Answer:
    question: str
    rewritten_query: str
    text: str
    citations: list[dict]          # [{ref, chunk_id, doc_id, excerpt}]
    latency_ms: dict[str, float]   # stage-level breakdown
    cache_hit: bool = False


class RAGPipeline:
    def __init__(self, llm: LLM | None = None, embedder: Embedder | None = None,
                 cache_ttl: float = 300.0):
        self.llm = llm or get_llm()
        if isinstance(self.llm, RuleBasedLLM) and not self.llm.handlers:
            self._register_mock_handlers(self.llm)
        self.embedder = embedder or get_embedder()
        self.store = VectorStore()
        self.bm25 = BM25Index()
        self.cache = TTLCache(ttl_seconds=cache_ttl)

    # ---------------- indexing ----------------

    def index_documents(self, docs: dict[str, str]) -> int:
        """docs: {doc_id: text}. Returns number of chunks indexed."""
        all_chunks: list[Chunk] = []
        for doc_id, text in docs.items():
            all_chunks.extend(chunk_text(doc_id, text))
        vectors = self.embedder.embed([c.text for c in all_chunks])
        self.store.upsert(all_chunks, vectors)
        for c in all_chunks:
            self.bm25.add(c.chunk_id, c.text)
        return len(all_chunks)

    def index_directory(self, path: str) -> int:
        docs = {}
        for fname in sorted(os.listdir(path)):
            if fname.endswith(".md"):
                with open(os.path.join(path, fname), encoding="utf-8") as f:
                    docs[fname[:-3]] = f.read()
        return self.index_documents(docs)

    # ---------------- retrieval ----------------

    def retrieve(self, question: str, dense_k: int = 10, sparse_k: int = 10,
                 final_k: int = 5) -> tuple[list[tuple[Chunk, float]], str, bool, dict]:
        rewritten = rewrite_query(question)
        cached = self.cache.get(rewritten)
        if cached is not None:
            return cached, rewritten, True, {}

        qvec = self.embedder.embed([rewritten])[0]
        dense_hits = self.store.search(qvec, top_k=dense_k)
        sparse_hits = self.bm25.search(rewritten, top_k=sparse_k)

        fused = reciprocal_rank_fusion([
            [h.chunk.chunk_id for h in dense_hits],
            [cid for cid, _ in sparse_hits],
        ])
        candidates = [(self.store.chunks[cid], score) for cid, score in fused[:12]]
        reranked = rerank(rewritten, candidates, top_k=final_k)
        self.cache.set(rewritten, reranked)
        return reranked, rewritten, False, {
            "dense_top": dense_hits[0].chunk.chunk_id if dense_hits else None,
            "sparse_top": sparse_hits[0][0] if sparse_hits else None,
        }

    # ---------------- generation ----------------

    def query(self, question: str, final_k: int = 5) -> Answer:
        t0 = time.perf_counter()
        results, rewritten, cache_hit, meta = self.retrieve(question, final_k=final_k)
        t_retrieve = time.perf_counter()

        if not results:
            return Answer(question, rewritten,
                          "I don't have enough information in the knowledge base to answer that.",
                          [], {"retrieve_ms": 0, "generate_ms": 0}, cache_hit)

        citations = []
        context_blocks = []
        for i, (chunk, score) in enumerate(results, start=1):
            citations.append({
                "ref": i,
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "excerpt": chunk.text[:200],
            })
            context_blocks.append(f"[{i}] {chunk.text}")
        context = "\n\n".join(context_blocks)

        prompt = (
            "Answer the medical question using ONLY the numbered sources below. "
            "Cite claims inline as [1], [2] etc. If the sources are insufficient, say so.\n\n"
            f"QUESTION: {question}\n\nSOURCES:\n{context}"
        )
        resp = self.llm.complete(
            prompt,
            system="You are a careful clinical knowledge assistant. "
                   "Every factual claim must carry a citation. Never exceed the sources.",
        )
        t_generate = time.perf_counter()

        return Answer(
            question=question,
            rewritten_query=rewritten,
            text=resp.text,
            citations=citations,
            latency_ms={
                "retrieve_ms": round((t_retrieve - t0) * 1000, 2),
                "generate_ms": round((t_generate - t_retrieve) * 1000, 2),
            },
            cache_hit=cache_hit,
        )

    # ---------------- offline mock behavior ----------------

    @staticmethod
    def _register_mock_handlers(llm: RuleBasedLLM) -> None:
        """Deterministic offline generation: extractive synthesis from the sources.

        The mock composes an answer from the highest-overlap source sentences and
        preserves correct inline citations — mirroring what a faithful LLM should do.
        """
        import re as _re
        from .embeddings import content_tokens

        def answer_handler(match, prompt):
            question = prompt.split("QUESTION:")[1].split("SOURCES:")[0].strip()
            sources_blob = prompt.split("SOURCES:")[1]
            blocks = _re.findall(r"\[(\d)\]\s*(.+?)(?=\n\n\[\d\]|\Z)", sources_blob, _re.DOTALL)
            q_terms = set(content_tokens(question))
            scored_sents = []
            for ref, block in blocks:
                for sent in _re.split(r"(?<=[.!?])\s+", block.strip()):
                    overlap = len(q_terms & set(content_tokens(sent)))
                    if overlap > 0:
                        scored_sents.append((overlap, ref, sent.strip()))
            if not scored_sents:
                return "The provided sources do not contain enough information to answer this question."
            scored_sents.sort(key=lambda x: x[0], reverse=True)
            seen, picked = set(), []
            for _, ref, sent in scored_sents:
                key = sent[:60]
                if key in seen or len(picked) >= 3:
                    continue
                seen.add(key)
                picked.append(f"{sent} [{ref}]")
            return " ".join(picked)

        llm.register(r"Answer the medical question", answer_handler)
