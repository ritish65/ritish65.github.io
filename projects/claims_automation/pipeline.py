"""Batch claims pipeline: extract -> validate -> dedupe -> route -> report.

Metrics reported mirror what RCM operations teams actually track:
auto-adjudication rate, rejection reasons distribution, review queue depth
and prioritization, and per-claim processing latency (throughput).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from .extract import extract_claim
from .models import Claim, ClaimResult, Disposition
from .rules import validate_claim, find_duplicates
from .routing import route


@dataclass
class BatchReport:
    results: list[ClaimResult] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def _count(self, d: Disposition) -> int:
        return sum(1 for r in self.results if r.disposition == d)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def auto_adjudication_rate(self) -> float:
        return self._count(Disposition.AUTO_APPROVE) / self.total if self.total else 0.0

    @property
    def throughput_per_sec(self) -> float:
        return self.total / (self.elapsed_ms / 1000) if self.elapsed_ms else 0.0

    def error_distribution(self) -> dict[str, int]:
        dist: dict[str, int] = {}
        for r in self.results:
            for i in r.errors:
                dist[i.rule] = dist.get(i.rule, 0) + 1
        return dict(sorted(dist.items(), key=lambda x: -x[1]))

    def review_queue(self) -> list[ClaimResult]:
        return sorted(
            [r for r in self.results if r.disposition == Disposition.REVIEW],
            key=lambda r: -r.priority,
        )

    def render(self) -> str:
        lines = [
            "=" * 68,
            "CLAIMS BATCH REPORT",
            "=" * 68,
            f"total claims: {self.total}   elapsed: {self.elapsed_ms:.1f}ms   "
            f"throughput: {self.throughput_per_sec:,.0f} claims/sec",
            "",
            f"  AUTO-APPROVE : {self._count(Disposition.AUTO_APPROVE):>3}  ({self.auto_adjudication_rate:.0%} auto-adjudication rate)",
            f"  REVIEW       : {self._count(Disposition.REVIEW):>3}",
            f"  REJECT       : {self._count(Disposition.REJECT):>3}",
        ]
        if self.error_distribution():
            lines.append("\nrejection reasons:")
            for rule, n in self.error_distribution().items():
                lines.append(f"  {rule:<28}{n}")
        queue = self.review_queue()
        if queue:
            lines.append(f"\nreview queue ({len(queue)} claims, priority order):")
            for r in queue:
                lines.append(f"  [{r.priority:>3}] {r.claim.claim_id} — {r.reasons[0]}")
        lines.append("\nper-claim detail:")
        for r in self.results:
            lines.append(f"  {r.claim.claim_id:<10} {r.disposition.value:<13} "
                         + (r.reasons[0] if r.reasons else ""))
        return "\n".join(lines)


def process_claims(claims: list[Claim]) -> BatchReport:
    t0 = time.perf_counter()
    results: list[ClaimResult] = []
    for claim in claims:
        result = ClaimResult(claim=claim)
        result.issues = validate_claim(claim)
        results.append(result)

    # cross-claim checks need the whole batch
    by_id = {r.claim.claim_id: r for r in results}
    for claim_id, issue in find_duplicates([r.claim for r in results]):
        if claim_id in by_id:
            by_id[claim_id].issues.append(issue)

    for result in results:
        route(result)

    report = BatchReport(results=results, elapsed_ms=(time.perf_counter() - t0) * 1000)
    return report


def process_directory(path: str) -> BatchReport:
    claims = []
    for fname in sorted(os.listdir(path)):
        if fname.endswith(".txt"):
            with open(os.path.join(path, fname), encoding="utf-8") as f:
                claims.append(extract_claim(f.read()))
    return process_claims(claims)
