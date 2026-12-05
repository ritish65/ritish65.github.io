"""PII detection and redaction.

In healthcare/enterprise GenAI, PII must never reach an external model API or a
log file unredacted. Two modes:
  - redact: irreversible replacement with typed placeholders  (default, safest)
  - tokenize: reversible substitution backed by an in-memory vault
    (for cases where the output must be re-identified downstream)

Detection is regex + checksum/heuristic validation to suppress false positives.
A production system would add an NER model; the interface wouldn't change.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _ssn_plausible(ssn: str) -> bool:
    area, group, serial = ssn[:3], ssn[4:6], ssn[7:]
    return area != "000" and group != "00" and serial != "0000" and area != "666"


@dataclass
class PiiMatch:
    kind: str
    value: str
    start: int
    end: int


PATTERNS: list[tuple[str, re.Pattern, object]] = [
    ("SSN", re.compile(r"\b(\d{3}-\d{2}-\d{4})\b"), lambda m: _ssn_plausible(m.group(1))),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), lambda m: True),
    ("PHONE", re.compile(r"(?<!\d)(?:\+1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"), lambda m: True),
    ("MRN", re.compile(r"\bMRN[:#\s]*(\d{6,10})\b", re.IGNORECASE), lambda m: True),
    ("DATE_OF_BIRTH", re.compile(r"\b(?:DOB|date of birth)[:=\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})", re.IGNORECASE), lambda m: True),
    ("CREDIT_CARD", re.compile(r"\b(\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4})\b"),
     lambda m: _luhn_ok(m.group(1).replace(" ", "").replace("-", ""))),
]


def scan(text: str) -> list[PiiMatch]:
    matches: list[PiiMatch] = []
    for kind, pattern, validate in PATTERNS:
        for m in pattern.finditer(text):
            if validate(m):
                matches.append(PiiMatch(kind=kind, value=m.group(0), start=m.start(), end=m.end()))
    # longer matches win when overlapping
    matches.sort(key=lambda x: (x.start, -(x.end - x.start)))
    deduped: list[PiiMatch] = []
    last_end = -1
    for m in matches:
        if m.start >= last_end:
            deduped.append(m)
            last_end = m.end
    return deduped


@dataclass
class RedactionResult:
    text: str
    matches: list[PiiMatch] = field(default_factory=list)

    @property
    def counts_by_kind(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for m in self.matches:
            counts[m.kind] = counts.get(m.kind, 0) + 1
        return counts


def redact(text: str) -> RedactionResult:
    """Irreversible redaction: replace each PII span with a typed placeholder."""
    matches = scan(text)
    out, last = [], 0
    counters: dict[str, int] = {}
    for m in matches:
        counters[m.kind] = counters.get(m.kind, 0) + 1
        out.append(text[last:m.start])
        out.append(f"[{m.kind}_{counters[m.kind]}]")
        last = m.end
    out.append(text[last:])
    return RedactionResult(text="".join(out), matches=matches)


class Vault:
    """Reversible tokenization vault (in-memory demo; production: KMS-backed)."""

    def __init__(self):
        self._forward: dict[str, str] = {}
        self._reverse: dict[str, str] = {}

    def tokenize(self, text: str) -> tuple[str, int]:
        matches = scan(text)
        out, last = [], 0
        for m in matches:
            token = self._forward.get(m.value)
            if not token:
                token = f"<{m.kind}:{len(self._forward):04d}>"
                self._forward[m.value] = token
                self._reverse[token] = m.value
            out.append(text[last:m.start])
            out.append(token)
            last = m.end
        out.append(text[last:])
        return "".join(out), len(matches)

    def detokenize(self, text: str) -> str:
        for token, original in self._reverse.items():
            text = text.replace(token, original)
        return text
