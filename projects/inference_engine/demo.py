"""Demo/benchmark: naive static batching vs continuous batching.

    python projects/inference_engine/demo.py
"""
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from inference_engine.engine import (make_workload, run_naive_batching,
                                     run_continuous_batching, summarize)
from inference_engine.kvcache import PagedKVCache


def render_row(label, m):
    return (f"{label:<22} TTFT mean {m['mean_ttft_ms']:>8.1f}ms  p99 {m['p99_ttft_ms']:>8.1f}ms   "
            f"TPOT {m['mean_tpot_ms']:>6.2f}ms   throughput {m['throughput_tokens_per_s']:>8.0f} tok/s")


def main():
    workload = make_workload(n=48, seed=7)
    print(f"workload: {len(workload)} requests, heterogeneous prompt/output lengths, "
          f"arrivals spread over 400ms\n")

    naive_reqs, naive_stats = run_naive_batching(copy.deepcopy(workload), batch_size=8)
    naive_m = summarize(naive_reqs, naive_stats)

    kv = PagedKVCache(total_blocks=4096, block_size=16)
    cont_reqs, cont_stats = run_continuous_batching(copy.deepcopy(workload), kv=kv)
    cont_m = summarize(cont_reqs, cont_stats)

    print("=" * 100)
    print("SERVING SCHEDULER COMPARISON (virtual time, same workload, same cost model)")
    print("=" * 100)
    print(render_row("naive static batching", naive_m))
    print(render_row("continuous batching", cont_m))

    print()
    speedup = naive_m["mean_ttft_ms"] / max(cont_m["mean_ttft_ms"], 0.01)
    tput_gain = cont_m["throughput_tokens_per_s"] / max(naive_m["throughput_tokens_per_s"], 0.01)
    print(f"continuous batching:  {speedup:.1f}x lower mean TTFT,  "
          f"{tput_gain:.1f}x higher throughput")
    print(f"naive scheduler idle waste (straggler padding): {naive_stats.idle_decode_waste:,.0f}ms")
    print(f"paged KV cache peak utilization: {cont_m['peak_kv_utilization']:.1%} "
          f"(rest stays free for admission)")

    # memory experiment: naive reservation vs paged
    print("\n" + "=" * 100)
    print("MEMORY: naive pre-allocation vs paged KV cache")
    print("=" * 100)
    max_len = 384
    avg_actual = sum(r.prompt_len + r.max_output_tokens for r in workload) / len(workload)
    waste_per_seq = max_len - avg_actual
    print(f"max_seq_len reservation: {max_len} tokens/seq;  actual mean usage: {avg_actual:.0f} tokens")
    print(f"naive waste per sequence: {waste_per_seq:.0f} tokens ({waste_per_seq/max_len:.0%} of reservation)")
    print(f"naive system fits {int(4096*16/max_len)} sequences in the same memory where paging fits "
          f"~{int(4096*16/avg_actual)} — the entire premise of PagedAttention")


if __name__ == "__main__":
    main()
