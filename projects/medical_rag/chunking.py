"""Sentence-aware chunking with overlap.

Chunking strategy is one of the highest-leverage RAG decisions: too small and
context is fragmented; too large and retrieval precision + prompt budget suffer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    position: int


def chunk_text(doc_id: str, text: str, max_chars: int = 600, overlap_chars: int = 120) -> list[Chunk]:
    """Split on sentence boundaries, pack into chunks of <= max_chars with overlap."""
    sentences = [s.strip() for s in SENTENCE_SPLIT.split(text) if s.strip()]
    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0

    def flush():
        if current:
            body = " ".join(current)
            chunks.append(Chunk(
                chunk_id=f"{doc_id}::c{len(chunks)}",
                doc_id=doc_id,
                text=body,
                position=len(chunks),
            ))

    for sent in sentences:
        if current_len + len(sent) + 1 > max_chars and current:
            flush()
            # overlap: keep trailing sentences within overlap budget
            overlap: list[str] = []
            olen = 0
            for s in reversed(current):
                if olen + len(s) > overlap_chars:
                    break
                overlap.insert(0, s)
                olen += len(s) + 1
            current = overlap
            current_len = olen
        current.append(sent)
        current_len += len(sent) + 1
    flush()
    return chunks
