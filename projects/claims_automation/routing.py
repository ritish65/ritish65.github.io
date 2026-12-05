"""Exception routing: decide what happens to each claim and why.

Disposition logic mirrors real auto-adjudication:
  - hard errors          -> REJECT (cannot be adjudicated)
  - warnings/low conf    -> REVIEW (human examiner, prioritized)
  - clean + low dollar   -> AUTO_APPROVE
  - clean + high dollar  -> REVIEW (financial risk beats cleanliness)

Every decision carries human-readable reasons — explainability is a hard
requirement in claims, not a nice-to-have.
"""
from __future__ import annotations

from .models import ClaimResult, Disposition, Severity
from .extract import mean_confidence

AUTO_APPROVE_THRESHOLD = 500.0
HIGH_DOLLAR_THRESHOLD = 2_000.0
CONFIDENCE_FLOOR = 0.75


def route(result: ClaimResult) -> ClaimResult:
    claim = result.claim
    reasons: list[str] = []

    if result.errors:
        result.disposition = Disposition.REJECT
        result.reasons = [f"error[{i.rule}]: {i.message}" for i in result.errors]
        result.priority = 0
        return result

    conf = mean_confidence(claim)
    warnings = result.warnings
    review_score = 0

    if warnings:
        review_score += 30 * len(warnings)
        reasons.extend(f"warning[{i.rule}]: {i.message}" for i in warnings)
    if conf < CONFIDENCE_FLOOR:
        review_score += 40
        reasons.append(f"low extraction confidence ({conf:.2f} < {CONFIDENCE_FLOOR})")
    if claim.total > HIGH_DOLLAR_THRESHOLD:
        review_score += 35
        reasons.append(f"high-dollar claim (${claim.total:,.2f} > ${HIGH_DOLLAR_THRESHOLD:,.0f})")
    if claim.total > AUTO_APPROVE_THRESHOLD and not review_score:
        review_score += 15
        reasons.append(f"above auto-approve threshold (${claim.total:,.2f})")

    if review_score:
        result.disposition = Disposition.REVIEW
        result.priority = review_score
        result.reasons = reasons
    else:
        result.disposition = Disposition.AUTO_APPROVE
        result.reasons = [f"clean claim, ${claim.total:,.2f}, confidence {conf:.2f}"]
        result.priority = 0
    return result
