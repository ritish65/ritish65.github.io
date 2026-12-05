"""Feature-based reranker.

After hybrid fusion retrieves candidates, a reranker re-scores query–chunk pairs
with features a single embedding/BM25 pass can't combine well. In production
this slot holds a cross-encoder; here it's an interpretable feature-weighted
linear model — same architecture, zero dependencies, fully testable.

Features:
  - exact phrase presence (high precision signal)
  - content-term coverage of the query
  - bigram overlap ratio
  - fused retrieval score (the original RRF rank position)
  - length normalization penalty (very long chunks dilute relevance)
"""
from __future__ import annotations

import math

from .chunking import Chunk
from .embeddings import content_tokens

WEIGHTS = {
    "phrase": 2.5,
    "coverage": 3.0,
    "bigram": 1.5,
    "retrieval": 2.0,
}


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return set(zip(tokens, tokens[1:]))


def rerank(query: str, candidates: list[tuple[Chunk, float]], top_k: int = 5) -> list[tuple[Chunk, float]]:
    """candidates: (chunk, fused_rank_score) pairs. Returns rescored top-k."""
    q_tokens = content_tokens(query)
    q_bigrams = _bigrams(q_tokens)
    q_phrase = " ".join(q_tokens)

    scored: list[tuple[Chunk, float]] = []
    n = max(1, len(candidates))
    for rank, (chunk, fused_score) in enumerate(candidates):
        c_tokens = content_tokens(chunk.text)
        c_set = set(c_tokens)
        c_bigrams = _bigrams(c_tokens)

        coverage = len([t for t in q_tokens if t in c_set]) / max(1, len(q_tokens))
        bigram_overlap = len(q_bigrams & c_bigrams) / max(1, len(q_bigrams))
        phrase = 1.0 if q_phrase in " ".join(c_tokens) else 0.0
        retrieval = 1.0 - (rank / n)  # higher for better original ranks
        len_penalty = 1.0 / (1.0 + math.log1p(max(0, len(c_tokens) - 120)) * 0.15)

        score = (
            WEIGHTS["phrase"] * phrase
            + WEIGHTS["coverage"] * coverage
            + WEIGHTS["bigram"] * bigram_overlap
            + WEIGHTS["retrieval"] * retrieval
        ) * len_penalty
        scored.append((chunk, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]
