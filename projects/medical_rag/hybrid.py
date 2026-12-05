"""Hybrid retrieval: dense + sparse fusion via Reciprocal Rank Fusion (RRF).

RRF is preferred over score-normalized linear combination because dense and
sparse scores live on incomparable scales; rank fusion is robust to that.
    score(d) = sum over rankers of 1 / (k + rank(d))
"""
from __future__ import annotations


def reciprocal_rank_fusion(
    rankings: list[list[str]],  # each: ordered list of chunk_ids, best first
    k: int = 60,
) -> list[tuple[str, float]]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)
