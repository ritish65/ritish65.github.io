"""Paged KV-cache manager — the memory model behind vLLM's PagedAttention.

Why paging matters: transformer KV caches grow with sequence length, and naive
systems pre-allocate contiguous max-length buffers per sequence — wasting 60-80%
of GPU memory on reservations that never get used. PagedAttention borrows the
OS virtual-memory idea: fixed-size blocks, allocated on demand, freed on finish.

This is a capacity-correct model of that system: block allocation, per-sequence
block tables, growth on decode, and exact memory accounting.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SequenceKV:
    seq_id: int
    blocks: list[int] = field(default_factory=list)
    tokens_stored: int = 0

    def capacity(self, block_size: int) -> int:
        return len(self.blocks) * block_size


class PagedKVCache:
    def __init__(self, total_blocks: int, block_size: int = 16):
        """total_blocks: GPU memory budget in blocks. block_size: tokens per block."""
        self.total_blocks = total_blocks
        self.block_size = block_size
        self.free_blocks: list[int] = list(range(total_blocks))
        self.sequences: dict[int, SequenceKV] = {}
        self.peak_utilization = 0.0

    # ---------------- allocation ----------------

    def allocate(self, seq_id: int) -> SequenceKV:
        if seq_id in self.sequences:
            raise KeyError(f"sequence {seq_id} already allocated")
        kv = SequenceKV(seq_id=seq_id)
        self.sequences[seq_id] = kv
        return kv

    def _ensure_capacity(self, kv: SequenceKV, tokens_needed: int) -> bool:
        """Grow block table so `tokens_needed` fit. Returns False if out of memory."""
        while kv.capacity(self.block_size) < tokens_needed:
            if not self.free_blocks:
                return False
            kv.blocks.append(self.free_blocks.pop())
            self._update_peak()
        return True

    def can_fit(self, seq_id: int, total_tokens: int) -> bool:
        """Admission control check without mutating state."""
        kv = self.sequences.get(seq_id)
        existing_capacity = kv.capacity(self.block_size) if kv else 0
        extra = max(0, total_tokens - existing_capacity)
        blocks_needed = -(-extra // self.block_size)  # ceil
        return blocks_needed <= len(self.free_blocks)

    def store(self, seq_id: int, n_tokens: int) -> bool:
        """Append n_tokens of KV state. Returns False if out of memory."""
        kv = self.sequences[seq_id]
        target = kv.tokens_stored + n_tokens
        if not self._ensure_capacity(kv, target):
            return False
        kv.tokens_stored = target
        return True

    def free(self, seq_id: int) -> int:
        kv = self.sequences.pop(seq_id, None)
        if kv is None:
            return 0
        self.free_blocks.extend(kv.blocks)
        return len(kv.blocks)

    # ---------------- accounting ----------------

    @property
    def used_blocks(self) -> int:
        return self.total_blocks - len(self.free_blocks)

    @property
    def utilization(self) -> float:
        return self.used_blocks / self.total_blocks

    @property
    def fragmentation_waste(self) -> int:
        """Tokens of allocated-but-unused capacity (the partial-block cost)."""
        waste = 0
        for kv in self.sequences.values():
            waste += kv.capacity(self.block_size) - kv.tokens_stored
        return waste

    def _update_peak(self) -> None:
        self.peak_utilization = max(self.peak_utilization, self.utilization)


class NaiveKVCache:
    """Baseline for comparison: pre-allocate max_seq_len per sequence, contiguous.
    Demonstrates WHY paging was a breakthrough — measure the waste."""

    def __init__(self, total_memory_tokens: int, max_seq_len: int = 2048):
        self.total_memory_tokens = total_memory_tokens
        self.max_seq_len = max_seq_len
        self.reserved: dict[int, int] = {}  # seq_id -> reserved tokens

    def can_fit(self, seq_id: int, total_tokens: int) -> bool:
        return self.max_seq_len <= self.total_memory_tokens - sum(self.reserved.values())

    def allocate(self, seq_id: int) -> None:
        self.reserved[seq_id] = self.max_seq_len

    def free(self, seq_id: int) -> None:
        self.reserved.pop(seq_id, None)

    def waste_for(self, actual_tokens: int) -> int:
        return self.max_seq_len - actual_tokens
