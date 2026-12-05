"""LLM serving engine — discrete-event simulation of production inference.

The simulation models what actually dominates LLM serving economics:

  prefill    processes all prompt tokens in one parallel forward pass — compute-bound
  decode     generates ONE token per sequence per forward pass — memory-bandwidth-bound.
             Batching many sequences per decode step amortizes weight reads, which is
             why continuous batching is the single highest-leverage serving optimization.

Two schedulers, same everything else:
  NaiveBatching        fixed batches, batch runs until ALL sequences finish — the
                       straggler problem: short sequences idle-wait for long ones
  ContinuousBatching   iteration-level scheduling (orca/vLLM style): sequences join
                       at the next iteration, leave the moment they finish

Virtual time: each forward pass costs base_overhead + per-token cost. Deterministic,
fast, and honest about being a model of the hardware, not the hardware.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .kvcache import PagedKVCache


# ---------------- workload ----------------

@dataclass
class Request:
    req_id: int
    prompt_len: int
    max_output_tokens: int
    arrival: float = 0.0
    # filled in by the engine:
    first_token_time: float = 0.0
    finish_time: float = 0.0
    output_len: int = 0
    tokens: list[str] = field(default_factory=list)

    @property
    def ttft(self) -> float:
        return self.first_token_time - self.arrival if self.first_token_time else 0.0

    @property
    def tpot(self) -> float:
        if self.output_len < 2:
            return 0.0
        return (self.finish_time - self.first_token_time) / max(1, self.output_len - 1)


def make_workload(n: int, seed: int = 7, prompt_range=(20, 200),
                  output_range=(20, 150), arrival_spread: float = 400.0) -> list[Request]:
    rng = random.Random(seed)
    reqs = []
    for i in range(n):
        reqs.append(Request(
            req_id=i,
            prompt_len=rng.randint(*prompt_range),
            max_output_tokens=rng.randint(*output_range),
            arrival=rng.uniform(0, arrival_spread),
        ))
    return sorted(reqs, key=lambda r: r.arrival)


# ---------------- cost model ----------------

@dataclass
class CostModel:
    """Virtual-time cost of forward passes, in ms."""
    prefill_per_token: float = 0.05     # parallel, compute-bound — cheap per token
    decode_base: float = 4.0            # weight read dominates decode — fixed per step
    decode_per_seq: float = 0.3         # marginal cost per additional batched sequence

    def prefill_cost(self, n_tokens: int) -> float:
        return self.prefill_per_token * n_tokens

    def decode_cost(self, batch_size: int) -> float:
        return self.decode_base + self.decode_per_seq * batch_size


# ---------------- engine core ----------------

@dataclass
class EngineStats:
    makespan: float = 0.0
    total_output_tokens: int = 0
    decode_iterations: int = 0
    prefill_iterations: int = 0
    idle_decode_waste: float = 0.0   # virtual ms spent decoding padding/stragglers
    peak_kv_utilization: float = 0.0

    @property
    def throughput_tokens_per_ms(self) -> float:
        return self.total_output_tokens / self.makespan if self.makespan else 0.0


def _gen_token(req: Request, step: int) -> str:
    # deterministic pseudo-generation — the serving machinery is the point, not the text
    return f"tok{req.req_id}_{step}"


def run_naive_batching(requests: list[Request], batch_size: int = 8,
                       cost: CostModel | None = None) -> tuple[list[Request], EngineStats]:
    cost = cost or CostModel()
    clock = 0.0
    stats = EngineStats()
    pending = sorted(requests, key=lambda r: r.arrival)

    for batch_start in range(0, len(pending), batch_size):
        batch = pending[batch_start:batch_start + batch_size]
        # batch can't start before all members arrived
        clock = max(clock, max(r.arrival for r in batch))

        # prefill each sequence (batched but cost per token)
        for r in batch:
            clock += cost.prefill_cost(r.prompt_len)
            stats.prefill_iterations += 1
            r.first_token_time = clock
            r.tokens.append(_gen_token(r, 0))
            r.output_len = 1

        # decode until ALL finish — the straggler problem lives here
        longest = max(r.max_output_tokens for r in batch)
        for step in range(1, longest):
            clock += cost.decode_cost(len(batch))
            stats.decode_iterations += 1
            for r in batch:
                if step < r.max_output_tokens:
                    r.tokens.append(_gen_token(r, step))
                    r.output_len += 1
                else:
                    # finished sequences still occupy the batch slot — pure waste
                    stats.idle_decode_waste += cost.decode_per_seq
        for r in batch:
            r.finish_time = clock

    stats.makespan = clock
    stats.total_output_tokens = sum(r.output_len for r in requests)
    return requests, stats


def run_continuous_batching(requests: list[Request], kv: PagedKVCache | None = None,
                            cost: CostModel | None = None,
                            max_batch: int = 16) -> tuple[list[Request], EngineStats]:
    cost = cost or CostModel()
    kv = kv or PagedKVCache(total_blocks=4096, block_size=16)
    clock = 0.0
    stats = EngineStats()

    waiting = sorted(requests, key=lambda r: r.arrival)
    running: list[Request] = []
    prefilled_tokens: dict[int, int] = {}
    arrived_idx = 0

    while arrived_idx < len(waiting) or running:
        # 1. admit newly arrived requests that fit in KV memory (admission control)
        while arrived_idx < len(waiting):
            nxt = waiting[arrived_idx]
            if nxt.arrival > clock:
                break
            needed = nxt.prompt_len + nxt.max_output_tokens  # conservative worst-case admission
            if len(running) >= max_batch or not kv.can_fit(nxt.req_id, needed):
                break
            kv.allocate(nxt.req_id)
            kv.store(nxt.req_id, nxt.prompt_len)
            running.append(nxt)
            prefilled_tokens[nxt.req_id] = nxt.prompt_len
            # prefill happens now — cost charged this iteration
            clock += cost.prefill_cost(nxt.prompt_len)
            stats.prefill_iterations += 1
            nxt.first_token_time = clock
            nxt.tokens.append(_gen_token(nxt, 0))
            nxt.output_len = 1
            arrived_idx += 1

        if not running:
            if arrived_idx < len(waiting):
                nxt = waiting[arrived_idx]
                needed = nxt.prompt_len + nxt.max_output_tokens
                if not kv.can_fit(nxt.req_id, needed) and not kv.sequences:
                    # can never fit even in a totally empty cache — reject it
                    nxt.finish_time = nxt.arrival
                    nxt.output_len = 0
                    arrived_idx += 1
                    continue
                clock = max(clock, nxt.arrival)
                continue
            break

        # 2. one decode iteration: every running sequence gets exactly one token
        clock += cost.decode_cost(len(running))
        stats.decode_iterations += 1
        finished = []
        for r in running:
            step = r.output_len
            r.tokens.append(_gen_token(r, step))
            r.output_len += 1
            if r.output_len >= r.max_output_tokens:
                r.finish_time = clock
                finished.append(r)

        # 3. finished sequences leave IMMEDIATELY — memory freed, slots reused
        for r in finished:
            running.remove(r)
            kv.free(r.req_id)

        # 4. blocked-but-arrived requests retry next iteration; advance clock to
        #    next arrival if we're memory/batch-limited and idle-ish
        if arrived_idx < len(waiting) and waiting[arrived_idx].arrival > clock and not running:
            clock = waiting[arrived_idx].arrival

    stats.makespan = clock
    stats.total_output_tokens = sum(r.output_len for r in requests)
    stats.peak_kv_utilization = kv.peak_utilization
    return requests, stats


# ---------------- aggregate metrics ----------------

def summarize(requests: list[Request], stats: EngineStats) -> dict:
    ttfts = sorted(r.ttft for r in requests)
    tpots = [r.tpot for r in requests if r.tpot > 0]
    n = len(requests)
    return {
        "mean_ttft_ms": round(sum(ttfts) / n, 2),
        "p50_ttft_ms": round(ttfts[n // 2], 2),
        "p99_ttft_ms": round(ttfts[int(n * 0.99) - 1], 2),
        "mean_tpot_ms": round(sum(tpots) / len(tpots), 2) if tpots else 0.0,
        "throughput_tokens_per_s": round(stats.throughput_tokens_per_ms * 1000, 1),
        "makespan_ms": round(stats.makespan, 1),
        "decode_iterations": stats.decode_iterations,
        "idle_waste_ms": round(stats.idle_decode_waste, 1),
        "peak_kv_utilization": round(stats.peak_kv_utilization, 3),
    }
