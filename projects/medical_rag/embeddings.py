"""Embedding providers.

Default: HashingEmbedder — deterministic local embeddings using the hashing trick
over token unigrams+bigrams with L2 normalization. Not semantic like a transformer
model, but captures lexical similarity well enough for offline dev/testing, and
the provider interface means a real embedding model drops in without other changes.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import json
import urllib.request
from typing import Protocol

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "of", "to", "in", "for",
    "on", "and", "or", "with", "by", "at", "as", "it", "its", "be", "been",
    "this", "that", "these", "those", "what", "which", "how", "when", "can",
    "do", "does", "did", "i", "you", "we", "they", "he", "she", "patient",
}


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class HashingEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = content_tokens(text)
        features = list(tokens)
        features += [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]  # bigrams
        for feat in features:
            h = int(hashlib.md5(feat.encode()).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if (h >> 8) % 2 == 0 else -1.0
            weight = 1.6 if " " in feat else 1.0  # bigrams carry more signal
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small", dim: int = 1536):
        self.model = model
        self.dim = dim
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not set")

    def embed(self, texts: list[str]) -> list[list[float]]:
        body = json.dumps({"model": self.model, "input": texts}).encode()
        req = urllib.request.Request(
            "https://api.openai.com/v1/embeddings",
            data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode())
        return [d["embedding"] for d in sorted(payload["data"], key=lambda x: x["index"])]


def get_embedder() -> Embedder:
    if os.environ.get("OPENAI_API_KEY"):
        return OpenAIEmbedder()
    return HashingEmbedder()


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)
