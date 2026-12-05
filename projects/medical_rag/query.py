"""Query understanding: rewriting/expansion + result caching."""
from __future__ import annotations

import re
import time

# Layperson -> clinical synonym expansion map. Real systems generate rewrites
# with an LLM; the offline deterministic version uses a curated map.
SYNONYM_MAP = {
    "heart attack": "myocardial infarction",
    "high blood pressure": "hypertension",
    "sugar diabetes": "diabetes mellitus",
    "blood thinner": "anticoagulant",
    "stroke": "cerebrovascular accident",
    "kidney failure": "renal failure",
    "heart failure": "cardiac failure chf",
    "short of breath": "dyspnea",
    "cant breathe": "dyspnea",
    "can't breathe": "dyspnea",
    "water pill": "diuretic",
    "chest infection": "pneumonia respiratory infection",
}


def rewrite_query(query: str) -> str:
    """Expand lay terminology with clinical synonyms. Keeps original terms too —
    expansion rather than replacement preserves recall."""
    lower = query.lower()
    additions = []
    for lay, clinical in SYNONYM_MAP.items():
        if lay in lower:
            additions.append(clinical)
    if additions:
        return query + " " + " ".join(additions)
    return query


class TTLCache:
    """Simple time-to-live cache for retrieval results. In production: Redis."""

    def __init__(self, ttl_seconds: float = 300.0):
        self.ttl = ttl_seconds
        self._store: dict[str, tuple[float, object]] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str):
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        ts, value = entry
        if time.time() - ts > self.ttl:
            del self._store[key]
            self.misses += 1
            return None
        self.hits += 1
        return value

    def set(self, key: str, value) -> None:
        self._store[key] = (time.time(), value)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
