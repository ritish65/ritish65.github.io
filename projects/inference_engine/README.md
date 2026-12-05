# Project 6 — LLM Inference Engine: Continuous Batching & Paged KV Cache

A discrete-event simulation of production LLM serving: the scheduling and memory
systems behind vLLM/TGI, with honest virtual-time benchmarking of the two ideas
that define modern inference economics.

## Why it's built this way (interview talking points)

- **Prefill vs decode asymmetry** — the model processes prompt tokens in parallel
  (compute-bound) but generates one token per sequence per step (memory-bandwidth-bound,
  dominated by weight reads). Every serving optimization follows from this asymmetry,
  and the cost model here encodes it explicitly.
- **Continuous batching** — iteration-level scheduling (Orca/vLLM style): sequences
  join the batch at the next iteration and leave *the moment they finish*. Compared
  head-to-head with naive static batching on identical workloads, measuring the
  straggler/padding waste that static batching can't avoid.
- **PagedAttention-style memory** — fixed-size KV blocks allocated on demand instead
  of contiguous max-length reservations, with exact accounting of utilization and
  fragmentation waste. Includes the naive pre-allocation baseline that demonstrates
  *why* paging was a breakthrough (60-80% memory waste on reservations).
- **Admission control & failure honesty** — memory pressure limits concurrency;
  oversized requests are rejected instead of deadlocking the engine. Serving
  systems fail in these edges in production.
- **The metrics that matter** — TTFT (time to first token, what users feel),
  TPOT (time per output token), throughput, makespan, idle waste. Benchmarks report
  p50/p99 because means hide the tail latency users actually experience.

## Benchmark results (48-request heterogeneous workload, virtual time)

```
                     mean TTFT      p99 TTFT      throughput
naive static batch   2218 ms        4406 ms        690 tok/s
continuous batching   670 ms        1506 ms       1483 tok/s
                     ─────────────  ─────────────  ──────────
                     3.3x lower                     2.1x higher
```

This is a *simulation* — it models the scheduling/memory dynamics, not GPU kernels.
The honesty is the point: the same analysis method (workload → scheduler → measure
TTFT/TPOT/throughput) is how real serving decisions are made.

## Run

```
python projects/inference_engine/demo.py
python -m pytest projects/inference_engine -v
```

## Files

```
kvcache.py   paged KV cache (block tables, fragmentation accounting) + naive baseline
engine.py    cost model, naive vs continuous schedulers, admission control, metrics
demo.py      head-to-head benchmark + memory-waste analysis
tests/       allocation correctness, OOM edges, scheduler dominance, no-deadlock proofs
```
