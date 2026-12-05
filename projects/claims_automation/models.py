"""Domain models for claims processing."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Severity(str, Enum):
    ERROR = "error"        # hard fail — claim cannot be adjudicated
    WARNING = "warning"    # suspicious but processable


class Disposition(str, Enum):
    AUTO_APPROVE = "auto_approve"
    REVIEW = "review"
    REJECT = "reject"


@dataclass
class ServiceLine:
    cpt: str
    units: int
    charge: float

    @property
    def line_total(self) -> float:
        return self.units * self.charge


@dataclass
class Claim:
    claim_id: str = ""
    member_id: str = ""
    patient_name: str = ""
    dob: str = ""
    npi: str = ""
    provider_name: str = ""
    dos: str = ""                    # date of service, YYYY-MM-DD
    diagnosis_codes: list[str] = field(default_factory=list)
    lines: list[ServiceLine] = field(default_factory=list)
    total: float = 0.0
    raw_text: str = ""
    extraction_confidence: dict[str, float] = field(default_factory=dict)

    @property
    def computed_total(self) -> float:
        return round(sum(l.line_total for l in self.lines), 2)


@dataclass
class ValidationIssue:
    rule: str
    severity: Severity
    message: str


@dataclass
class ClaimResult:
    claim: Claim
    issues: list[ValidationIssue] = field(default_factory=list)
    disposition: Disposition = Disposition.REVIEW
    priority: int = 0                # review priority, higher = more urgent
    reasons: list[str] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == Severity.ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == Severity.WARNING]
