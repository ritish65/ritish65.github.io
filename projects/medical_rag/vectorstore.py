"""In-memory vector store with cosine search.

Small-corpus appropriate; the interface mirrors what you'd implement against
pgvector / Pinecone / FAISS in production (upsert, search by vector, top-k).
"""
from __future__ import annotations

from dataclasses import dataclass

from .embeddings import cosine
from .chunking import Chunk


@dataclass
class SearchHit:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self):
        self.chunks: dict[str, Chunk] = {}
        self.vectors: dict[str, list[float]] = {}

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        assert len(chunks) == len(vectors)
        for chunk, vec in zip(chunks, vectors):
            self.chunks[chunk.chunk_id] = chunk
            self.vectors[chunk.chunk_id] = vec

    def search(self, query_vec: list[float], top_k: int = 10) -> list[SearchHit]:
        scored = [
            SearchHit(chunk=self.chunks[cid], score=cosine(query_vec, vec))
            for cid, vec in self.vectors.items()
        ]
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    def __len__(self) -> int:
        return len(self.chunks)
