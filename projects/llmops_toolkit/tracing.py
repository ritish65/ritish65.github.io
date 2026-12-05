"""LLM observability: spans, traces, cost & latency aggregation, JSONL export.

Every LLM call in a production system should answer: which feature, which prompt
version, how many tokens, what cost, how long, did it succeed. This module is a
small OpenTelemetry-flavored tracer specialized for LLM workloads, plus an
aggregating dashboard renderer.
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict

from common.llm import cost_usd


@dataclass
class Span:
    name: str
    feature: str
    model: str = ""
    prompt_version: str = ""
    start: float = field(default_factory=time.time)
    end: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    status: str = "ok"
    error: str = ""
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    @property
    def latency_ms(self) -> float:
        end = self.end or time.time()
        return (end - self.start) * 1000

    @property
    def cost_usd(self) -> float:
        return cost_usd(self.model, self.prompt_tokens, self.completion_tokens)


class Tracer:
    def __init__(self):
        self.spans: list[Span] = []

    @contextmanager
    def span(self, name: str, feature: str, model: str = "", prompt_version: str = ""):
        s = Span(name=name, feature=feature, model=model, prompt_version=prompt_version)
        try:
            yield s
        except Exception as e:
            s.status = "error"
            s.error = str(e)[:200]
            raise
        finally:
            s.end = time.time()
            self.spans.append(s)

    def record_llm_response(self, span: Span, response) -> None:
        span.model = response.model
        span.prompt_tokens = response.prompt_tokens
        span.completion_tokens = response.completion_tokens

    # ---------------- aggregation ----------------

    def aggregate(self) -> dict:
        by_feature: dict[str, dict] = {}
        for s in self.spans:
            agg = by_feature.setdefault(s.feature, {
                "calls": 0, "errors": 0, "tokens": 0, "cost_usd": 0.0,
                "latency_total_ms": 0.0, "latencies": [],
            })
            agg["calls"] += 1
            agg["errors"] += 1 if s.status == "error" else 0
            agg["tokens"] += s.prompt_tokens + s.completion_tokens
            agg["cost_usd"] += s.cost_usd
            agg["latency_total_ms"] += s.latency_ms
            agg["latencies"].append(s.latency_ms)

        out = {}
        for feature, agg in by_feature.items():
            lats = sorted(agg["latencies"])
            p95 = lats[int(len(lats) * 0.95) - 1] if lats else 0.0
            out[feature] = {
                "calls": agg["calls"],
                "error_rate": agg["errors"] / agg["calls"],
                "total_tokens": agg["tokens"],
                "cost_usd": round(agg["cost_usd"], 6),
                "mean_latency_ms": round(agg["latency_total_ms"] / agg["calls"], 1),
                "p95_latency_ms": round(p95, 1),
            }
        return out

    # ---------------- export ----------------

    def export_jsonl(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for s in self.spans:
                row = asdict(s)
                row["latency_ms"] = round(s.latency_ms, 2)
                row["cost_usd"] = round(s.cost_usd, 8)
                f.write(json.dumps(row) + "\n")

    def render_dashboard(self) -> str:
        agg = self.aggregate()
        lines = [
            "=" * 72,
            "LLM OBSERVABILITY DASHBOARD",
            "=" * 72,
            f"{'feature':<28}{'calls':>6}{'err%':>7}{'tokens':>9}{'cost':>10}{'p95 ms':>9}",
            "-" * 72,
        ]
        totals = {"calls": 0, "cost": 0.0, "errors": 0}
        for feature, m in sorted(agg.items()):
            lines.append(
                f"{feature:<28}{m['calls']:>6}{m['error_rate']:>6.0%}"
                f"{m['total_tokens']:>9}{m['cost_usd']:>10.5f}{m['p95_latency_ms']:>9.0f}"
            )
            totals["calls"] += m["calls"]
            totals["cost"] += m["cost_usd"]
        lines.append("-" * 72)
        lines.append(f"TOTAL calls={totals['calls']}  cost=${totals['cost']:.5f}")
        return "\n".join(lines)
