import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest

from inference_engine.kvcache import PagedKVCache, NaiveKVCache
from inference_engine.engine import (Request, make_workload, run_naive_batching,
                                     run_continuous_batching, summarize, CostModel)


# ---------- paged KV cache ----------

def test_paged_allocation_and_growth():
    kv = PagedKVCache(total_blocks=10, block_size=16)
    kv.allocate(1)
    assert kv.store(1, 16)      # exactly one block
    assert kv.used_blocks == 1
    assert kv.store(1, 1)       # spills into second block
    assert kv.used_blocks == 2


def test_paged_free_returns_blocks():
    kv = PagedKVCache(total_blocks=4, block_size=16)
    kv.allocate(1)
    kv.store(1, 40)
    used_before = kv.used_blocks
    assert used_before == 3
    kv.free(1)
    assert kv.used_blocks == 0


def test_paged_out_of_memory():
    kv = PagedKVCache(total_blocks=2, block_size=4)
    kv.allocate(1)
    assert kv.store(1, 8)       # fills both blocks
    assert not kv.store(1, 1)   # OOM — returns False, does not corrupt state


def test_can_fit_is_non_mutating():
    kv = PagedKVCache(total_blocks=4, block_size=16)
    assert kv.can_fit(99, 64)
    assert not kv.can_fit(99, 65)
    assert kv.used_blocks == 0  # nothing allocated by the check


def test_fragmentation_accounting():
    kv = PagedKVCache(total_blocks=10, block_size=16)
    kv.allocate(1)
    kv.store(1, 17)  # uses 2 blocks = 32 capacity, 15 wasted
    assert kv.fragmentation_waste == 15


def test_naive_cache_waste_demonstrates_paging_value():
    naive = NaiveKVCache(total_memory_tokens=8192, max_seq_len=2048)
    # a sequence actually using 300 tokens wastes 1748 reserved tokens
    assert naive.waste_for(300) == 2048 - 300


# ---------- schedulers ----------

def small_workload():
    return [
        Request(req_id=0, prompt_len=30, max_output_tokens=20, arrival=0),
        Request(req_id=1, prompt_len=30, max_output_tokens=90, arrival=5),   # straggler
        Request(req_id=2, prompt_len=30, max_output_tokens=20, arrival=10),
        Request(req_id=3, prompt_len=30, max_output_tokens=20, arrival=15),
    ]


def test_continuous_beats_naive_on_heterogeneous_workload():
    wl = small_workload()
    naive_reqs, naive_stats = run_naive_batching(copy.deepcopy(wl), batch_size=4)
    cont_reqs, cont_stats = run_continuous_batching(
        copy.deepcopy(wl), kv=PagedKVCache(total_blocks=4096))
    naive_m = summarize(naive_reqs, naive_stats)
    cont_m = summarize(cont_reqs, cont_stats)
    # the core result continuous batching exists to produce:
    assert cont_m["mean_ttft_ms"] < naive_m["mean_ttft_ms"]
    assert cont_m["throughput_tokens_per_s"] > naive_m["throughput_tokens_per_s"]


def test_naive_straggler_waste_is_real():
    wl = small_workload()
    _, stats = run_naive_batching(copy.deepcopy(wl), batch_size=4)
    # short sequences idle in-batch while the 90-token straggler finishes
    assert stats.idle_decode_waste > 0


def test_continuous_frees_memory_immediately():
    kv = PagedKVCache(total_blocks=4096)
    run_continuous_batching(copy.deepcopy(small_workload()), kv=kv)
    assert kv.used_blocks == 0  # everything freed after completion
    assert len(kv.sequences) == 0


def test_all_requests_complete():
    wl = make_workload(n=30, seed=3)
    reqs, _ = run_continuous_batching(copy.deepcopy(wl), kv=PagedKVCache(total_blocks=8192))
    finished = [r for r in reqs if r.output_len >= r.max_output_tokens]
    assert len(finished) == 30


def test_memory_pressure_limits_concurrency_but_completes():
    # tiny memory: sequences must serialize — but nothing deadlocks
    wl = make_workload(n=6, seed=11, prompt_range=(16, 32), output_range=(16, 32))
    tiny = PagedKVCache(total_blocks=24, block_size=16)  # fits ~2 sequences at a time
    reqs, stats = run_continuous_batching(copy.deepcopy(wl), kv=tiny)
    done = [r for r in reqs if r.output_len >= r.max_output_tokens]
    assert len(done) == len([r for r in reqs if r.output_len > 0])
    assert stats.makespan > 0


def test_oversized_request_rejected_not_deadlocked():
    huge = [Request(req_id=0, prompt_len=100, max_output_tokens=100, arrival=0)]
    tiny = PagedKVCache(total_blocks=2, block_size=16)
    reqs, stats = run_continuous_batching(huge, kv=tiny)  # must terminate
    assert reqs[0].output_len == 0  # rejected


def test_cost_model_sanity():
    cost = CostModel()
    # decode base cost dominates — the bandwidth-bound reality batching exploits
    assert cost.decode_cost(1) > cost.decode_per_seq * 10
    # batching 16 sequences costs far less than 16x single decode
    assert cost.decode_cost(16) < cost.decode_cost(1) * 16
