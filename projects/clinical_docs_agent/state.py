"""Shared state for the clinical documentation agent pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class PipelineStatus(str, Enum):
    IN_PROGRESS = "in_progress"
    AWAITING_REVIEW = "awaiting_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    FAILED = "failed"


@dataclass
class ClinicalEntities:
    symptoms: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    medications: list[str] = field(default_factory=list)
    vitals: dict[str, str] = field(default_factory=dict)
    allergies: list[str] = field(default_factory=list)
    icd10_codes: dict[str, str] = field(default_factory=dict)  # condition -> code
    drug_alerts: list[str] = field(default_factory=list)


@dataclass
class EncounterState:
    transcript: str
    patient_id: str = "UNKNOWN"
    entities: ClinicalEntities = field(default_factory=ClinicalEntities)
    plan: list[str] = field(default_factory=list)          # documentation sections to write
    draft: str = ""
    critique: list[str] = field(default_factory=list)      # open issues from critic
    revision: int = 0
    max_revisions: int = 2
    status: PipelineStatus = PipelineStatus.IN_PROGRESS
    final_note: str = ""
    audit_log: list[str] = field(default_factory=list)

    def log(self, msg: str) -> None:
        self.audit_log.append(msg)
