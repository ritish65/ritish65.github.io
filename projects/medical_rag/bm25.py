"""BM25 sparse retrieval, implemented from scratch.

BM25 remains competitive with (and often complementary to) dense embeddings for
medical text, where exact terminology matching matters — drug names, eponyms,
abbreviations. Hybrid sparse+dense is the industry-standard answer.
"""
from __future__ import annotations

import math
from collections import Counter

from .embeddings import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self.doc_tokens: list[list[str]] = []
        self.doc_len: list[int] = []
        self.df: Counter = Counter()   # document frequency per term
        self.avgdl = 0.0

    def add(self, doc_id: str, text: str) -> None:
        tokens = tokenize(text)
        self.doc_ids.append(doc_id)
        self.doc_tokens.append(tokens)
        self.doc_len.append(len(tokens))
        for term in set(tokens):
            self.df[term] += 1
        self.avgdl = sum(self.doc_len) / max(1, len(self.doc_len))

    def idf(self, term: str) -> float:
        n = len(self.doc_ids)
        df = self.df.get(term, 0)
        # Robertson IDF, floor at 0 to avoid negative scores for common terms
        return max(0.0, math.log((n - df + 0.5) / (df + 0.5) + 1e-9))

    def score(self, query: str, index: int) -> float:
        tokens = self.doc_tokens[index]
        tf = Counter(tokens)
        dl = self.doc_len[index] or 1
        total = 0.0
        for term in tokenize(query):
            if term not in tf:
                continue
            f = tf[term]
            denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
            total += self.idf(term) * (f * (self.k1 + 1)) / denom
        return total

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        scored = [(self.doc_ids[i], self.score(query, i)) for i in range(len(self.doc_ids))]
        scored = [s for s in scored if s[1] > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
