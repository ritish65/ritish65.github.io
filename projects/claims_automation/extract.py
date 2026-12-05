"""Field extraction from claim documents.

Rule/regex-based extraction with per-field confidence scores — the honest
architecture for structured forms. In a production system, low-confidence fields
fall back to an LLM/layout model; the confidence contract is what matters:
downstream validation keys off it, and low-confidence claims route to review.
"""
from __future__ import annotations

import re

from .models import Claim, ServiceLine

FIELD_PATTERNS = {
    "claim_id": re.compile(r"CLAIM\s*ID\s*[:#]\s*(\S+)", re.I),
    "member_id": re.compile(r"MEMBER\s*ID\s*[:#]\s*(\S+)", re.I),
    "patient_name": re.compile(r"PATIENT\s*[:#]\s*(.+)", re.I),
    "dob": re.compile(r"DOB\s*[:#]\s*(\d{2}/\d{2}/\d{4})", re.I),
    "npi": re.compile(r"(?:PROVIDER\s*)?NPI\s*[:#]\s*(\d+)", re.I),
    "provider_name": re.compile(r"RENDERING\s*PROVIDER\s*[:#]\s*(.+)", re.I),
    "dos": re.compile(r"DOS\s*[:#]\s*(\d{4}-\d{2}-\d{2})", re.I),
    "diagnosis": re.compile(r"DIAGNOSIS\s*[:#]\s*(.+)", re.I),
    "total": re.compile(r"TOTAL\s*[:#]\s*\$?([\d,]+\.?\d*)", re.I),
}

LINE_RE = re.compile(r"LINE\s*\d+\s*[:#]\s*CPT\s*(\d{4,5}[A-Z]?)\s*x(\d+)\s*@\s*\$?([\d,]+\.?\d*)", re.I)
ICD10_RE = re.compile(r"^[A-TV-Z]\d{2}(\.\d{1,4})?$", re.I)


def extract_claim(text: str) -> Claim:
    claim = Claim(raw_text=text)
    confidence: dict[str, float] = {}

    for field, pattern in FIELD_PATTERNS.items():
        m = pattern.search(text)
        if not m:
            confidence[field] = 0.0
            continue
        value = m.group(1).strip()
        conf = 0.9  # base confidence for pattern hit

        if field == "diagnosis":
            codes = [c.strip().upper() for c in re.split(r"[,\s]+", value) if c.strip()]
            valid = [c for c in codes if ICD10_RE.match(c)]
            claim.diagnosis_codes = valid
            conf = 0.95 if len(valid) == len(codes) and codes else 0.5
        elif field == "total":
            claim.total = float(value.replace(",", ""))
            conf = 0.95
        elif field == "npi":
            claim.npi = value
            conf = 0.95 if len(value) == 10 else 0.4
        elif field in ("patient_name", "provider_name"):
            value = value.split("\n")[0].strip()
            setattr(claim, field, value)
            conf = 0.85
        else:
            setattr(claim, field, value)
        confidence[field] = conf

    if claim.diagnosis_codes:
        pass  # set above in diagnosis branch
    elif "diagnosis" in confidence and confidence["diagnosis"] == 0.0:
        claim.diagnosis_codes = []

    lines = []
    for m in LINE_RE.finditer(text):
        lines.append(ServiceLine(
            cpt=m.group(1).upper(),
            units=int(m.group(2)),
            charge=float(m.group(3).replace(",", "")),
        ))
    claim.lines = lines
    confidence["lines"] = 0.95 if lines else 0.0
    claim.extraction_confidence = confidence
    return claim


def mean_confidence(claim: Claim) -> float:
    if not claim.extraction_confidence:
        return 0.0
    key_fields = ["claim_id", "member_id", "npi", "dos", "diagnosis", "total", "lines"]
    vals = [claim.extraction_confidence.get(f, 0.0) for f in key_fields]
    return sum(vals) / len(vals)
