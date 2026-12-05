"""Hallucination / grounding detection.

The core idea: factual content in the answer must be traceable to the provided
source context. We implement the deterministic, auditable parts:

  1. numeric fidelity — every number in the answer must appear in the sources
     (numbers are the most dangerous hallucination vector in medicine/finance)
  2. proper-noun fidelity — capitalized entities in the answer must appear in sources
  3. citation coverage — fraction of factual sentences carrying a citation
  4. citation validity — cited [n] refs must exist in the source list

Returns a score + a human-readable violation list. This is the guardrail layer
that runs *after* generation and *before* the answer reaches a user.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

NUMBER_RE = re.compile(r"(?<![\w/])\d+(?:\.\d+)?(?:\s*/\s*\d+)?%?")
PROPER_NOUN_RE = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b")
CITATION_RE = re.compile(r"\[(\d+)\]")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

# common English words that are capitalized at sentence starts — not entities
STOPCAPS = {
    "The", "A", "An", "In", "For", "On", "It", "This", "That", "These",
    "Patients", "Patient", "Treatment", "Therapy", "However", "When", "If",
    "Use", "Using", "With", "Blood", "Note", "Yes", "No", "Is",
}


@dataclass
class GroundingReport:
    grounded: bool
    score: float                      # 0..1, higher is better
    numeric_violations: list[str] = field(default_factory=list)
    entity_violations: list[str] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    uncited_factual_sentences: int = 0
    total_factual_sentences: int = 0

    def summary(self) -> str:
        lines = [f"grounded={self.grounded} score={self.score:.2f}"]
        if self.numeric_violations:
            lines.append(f"  unsupported numbers: {self.numeric_violations}")
        if self.entity_violations:
            lines.append(f"  unsupported entities: {self.entity_violations}")
        if self.invalid_citations:
            lines.append(f"  invalid citation refs: {self.invalid_citations}")
        if self.uncited_factual_sentences:
            lines.append(f"  uncited factual sentences: "
                         f"{self.uncited_factual_sentences}/{self.total_factual_sentences}")
        return "\n".join(lines)


def _normalize_numbers(text: str) -> set[str]:
    raw = NUMBER_RE.findall(text)
    out = set()
    for r in raw:
        r = r.replace(" ", "")
        out.add(r)
        if "/" in r:
            out.update(r.split("/"))
        out.add(r.rstrip("%"))
        if "." in r:
            out.add(str(int(float(r.rstrip('%')))))
    return {x for x in out if x}


def check_grounding(answer: str, sources: list[str], strict_numeric: bool = True) -> GroundingReport:
    context = "\n".join(sources)
    context_numbers = _normalize_numbers(context)
    # lowercase context for entity comparison robustness
    context_lower = context.lower()

    report = GroundingReport(grounded=True, score=1.0)

    # --- numeric fidelity ---
    # strip [n] citation markers first — they're references, not factual numbers
    answer_uncited = re.sub(r"\[\d+\]", "", answer)
    context_uncited = re.sub(r"\[\d+\]", "", context)
    context_numbers = _normalize_numbers(context_uncited)
    for num in sorted(_normalize_numbers(answer_uncited)):
        if num not in context_numbers:
            report.numeric_violations.append(num)

    # --- citation validity ---
    n_sources = len(sources)
    for ref in {int(r) for r in CITATION_RE.findall(answer)}:
        if ref < 1 or ref > n_sources:
            report.invalid_citations.append(ref)

    # --- entity fidelity ---
    # A capitalized span is supported if it appears anywhere in the sources
    # (case-insensitive). Common sentence-initial English words (STOPCAPS) are
    # exempt. Everything else unknown to the sources is flagged — in a guardrail,
    # a false positive costs a review; a false negative ships a hallucination.
    violations = set()
    for m in PROPER_NOUN_RE.finditer(answer):
        entity = m.group(0)
        if entity.split()[0] in STOPCAPS or entity in STOPCAPS:
            continue
        if len(entity) > 3 and entity.lower() not in context_lower:
            violations.add(entity)
    report.entity_violations = sorted(violations)

    # --- citation coverage over factual sentences ---
    sentences = [s.strip() for s in SENTENCE_SPLIT.split(answer) if len(s.strip()) > 30]
    factual = [s for s in sentences if NUMBER_RE.search(s) or len(s.split()) > 8]
    report.total_factual_sentences = len(factual)
    report.uncited_factual_sentences = sum(1 for s in factual if not CITATION_RE.search(s))

    # --- scoring ---
    penalties = (
        0.25 * len(report.numeric_violations)
        + 0.10 * len(report.entity_violations)
        + 0.20 * len(report.invalid_citations)
        + 0.10 * report.uncited_factual_sentences
    )
    report.score = max(0.0, 1.0 - penalties)
    report.grounded = (
        not report.numeric_violations
        and not report.invalid_citations
        and report.score >= 0.8
    ) if strict_numeric else report.score >= 0.8
    return report
