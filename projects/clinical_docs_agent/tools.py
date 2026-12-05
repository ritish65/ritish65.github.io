"""Deterministic clinical tools used by the agent pipeline.

These simulate the tool-use surface of a real system (terminology service,
ICD-10 lookup, drug interaction checker) with small local reference data.
Agents call tools — they don't hallucinate codes.
"""
from __future__ import annotations

import re

# Small reference subsets — enough for the demo; a real system queries a service.
ICD10_TABLE = {
    "hypertension": ("I10", "Essential (primary) hypertension"),
    "type 2 diabetes": ("E11.9", "Type 2 diabetes mellitus without complications"),
    "diabetes": ("E11.9", "Type 2 diabetes mellitus without complications"),
    "hyperlipidemia": ("E78.5", "Hyperlipidemia, unspecified"),
    "asthma": ("J45.909", "Unspecified asthma, uncomplicated"),
    "copd": ("J44.9", "Chronic obstructive pulmonary disease, unspecified"),
    "pneumonia": ("J18.9", "Pneumonia, unspecified organism"),
    "covid": ("U07.1", "COVID-19"),
    "migraine": ("G43.909", "Migraine, unspecified, not intractable"),
    "anxiety": ("F41.9", "Anxiety disorder, unspecified"),
    "depression": ("F32.9", "Major depressive disorder, single episode, unspecified"),
    "chest pain": ("R07.9", "Chest pain, unspecified"),
    "back pain": ("M54.50", "Low back pain, unspecified"),
    "urinary tract infection": ("N39.0", "Urinary tract infection, site not specified"),
    "uti": ("N39.0", "Urinary tract infection, site not specified"),
}

SYMPTOM_LEXICON = [
    "fever", "cough", "headache", "fatigue", "nausea", "dizziness",
    "shortness of breath", "chest pain", "sore throat", "chills",
    "body ache", "wheezing", "palpitations", "swelling", "rash",
]

MEDICATION_LEXICON = [
    "metformin", "lisinopril", "amlodipine", "atorvastatin", "metoprolol",
    "albuterol", "ibuprofen", "amoxicillin", "prednisone", "omeprazole",
    "warfarin", "aspirin", "insulin", "losartan", "gabapentin",
]

ALLERGY_LEXICON = ["penicillin", "sulfa", "peanuts", "shellfish", "latex", "aspirin", "ibuprofen"]

# (drug_a, drug_b) -> alert. Simplified demo interactions.
INTERACTION_TABLE = {
    frozenset({"warfarin", "ibuprofen"}): "HIGH RISK: warfarin + ibuprofen increases bleeding risk",
    frozenset({"warfarin", "aspirin"}): "HIGH RISK: warfarin + aspirin increases bleeding risk",
    frozenset({"lisinopril", "ibuprofen"}): "MODERATE: NSAIDs may reduce antihypertensive effect of lisinopril",
    frozenset({"metformin", "prednisone"}): "MODERATE: corticosteroids may elevate blood glucose; monitor",
}

VITAL_PATTERNS = {
    "blood_pressure": re.compile(r"(?:bp|blood pressure)[:\s]*(\d{2,3}\s*/\s*\d{2,3})", re.I),
    "heart_rate": re.compile(r"(?:hr|heart rate|pulse)[:\s]*(\d{2,3})\s*(?:bpm)?", re.I),
    "temperature": re.compile(r"(?:temp|temperature)[:\s]*(\d{2,3}(?:\.\d)?)\s*(?:f|deg)?", re.I),
    "spo2": re.compile(r"(?:spo2|o2 sat|oxygen saturation)[:\s]*(\d{2,3})\s*%?", re.I),
    "respiratory_rate": re.compile(r"(?:rr|respiratory rate)[:\s]*(\d{1,2})", re.I),
}


def lookup_icd10(condition: str) -> tuple[str, str] | None:
    """Return (code, description) for a condition, or None."""
    return ICD10_TABLE.get(condition.lower().strip())


NEGATION_CUE = re.compile(r"\b(?:no|denies|deny|without|negative for|free of)\b", re.I)
WINDOW_TERMINATORS = re.compile(r"[.;]|\bbut\b|\byet\b|\bhowever\b", re.I)
ALLERGY_LINE = re.compile(r"allerg(?:y|ies)\s*[:][^.\n]*", re.I)


def _negated_windows(lower: str) -> list[str]:
    """Text spans following a negation cue, bounded by punctuation or contrastive
    conjunctions — clinical notes enumerate negated findings in these spans."""
    windows = []
    for m in NEGATION_CUE.finditer(lower):
        rest = lower[m.end():m.end() + 80]
        end = WINDOW_TERMINATORS.search(rest)
        windows.append(rest[:end.start()] if end else rest)
    return windows


def find_symptoms(text: str) -> list[str]:
    # allergy lines mention reactions (e.g. "penicillin (rash)") that are not
    # presenting symptoms — strip them before scanning
    scrubbed = ALLERGY_LINE.sub(" ", text.lower())
    found = {s for s in SYMPTOM_LEXICON if s in scrubbed}
    for window in _negated_windows(scrubbed):
        for s in list(found):
            if s in window:
                found.discard(s)
    return sorted(found)


def find_conditions(text: str) -> list[str]:
    lower = text.lower()
    found = set()
    for term in ICD10_TABLE:
        if term in lower:
            canonical = "type 2 diabetes" if term == "diabetes" else term
            canonical = "urinary tract infection" if canonical == "uti" else canonical
            found.add(canonical)
    # negation filter: drop conditions explicitly denied ("no chest pain", "denies fever")
    for window in _negated_windows(lower):
        for cond in list(found):
            if cond in window:
                found.discard(cond)
    return sorted(found)


def find_medications(text: str) -> list[str]:
    lower = text.lower()
    return sorted({m for m in MEDICATION_LEXICON if re.search(rf"\b{m}\b", lower)})


def find_allergies(text: str) -> list[str]:
    lower = text.lower()
    m = re.search(r"allerg(?:y|ies)[:\s]*([^.\n]+)", lower)
    if not m:
        return []
    segment = m.group(1)
    if re.search(r"\b(none|nkda|no known)\b", segment):
        return []
    return sorted({a for a in ALLERGY_LEXICON if a in segment})


def extract_vitals(text: str) -> dict[str, str]:
    vitals = {}
    for name, pattern in VITAL_PATTERNS.items():
        m = pattern.search(text)
        if m:
            vitals[name] = m.group(1).replace(" ", "")
    return vitals


def check_drug_interactions(medications: list[str]) -> list[str]:
    alerts = []
    meds = set(medications)
    for pair, alert in INTERACTION_TABLE.items():
        if pair.issubset(meds):
            alerts.append(alert)
    return alerts
