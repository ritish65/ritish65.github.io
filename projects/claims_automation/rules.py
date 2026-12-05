"""Config-driven validation rules engine.

Rules are data, not scattered if-statements: each is a named, severitized,
individually testable unit. Adding a rule never means modifying engine code —
this is how payer-specific rule packs would plug in.
"""
from __future__ import annotations

import re
from datetime import date, datetime

from .models import Claim, ValidationIssue, Severity

CPT_RE = re.compile(r"^\d{5}$|^\d{4}[A-Z]$|^[A-Z]\d{4}[A-Z]$")
ICD10_RE = re.compile(r"^[A-TV-Z]\d{2}(\.\d{1,4})?$")


def npi_checkdigit_valid(npi: str) -> bool:
    """NPI uses Luhn with the 80840 prefix per CMS spec."""
    if len(npi) != 10 or not npi.isdigit():
        return False
    digits = [int(d) for d in "80840" + npi]
    total = 0
    # walk right-to-left over all but final check digit, doubling alternates
    payload = digits[:-1]
    for i, d in enumerate(reversed(payload)):
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    check = (10 - (total % 10)) % 10
    return check == digits[-1]


# --- individual rules: fn(claim) -> message string or None ---

def r_required_claim_id(c: Claim) -> str | None:
    return None if c.claim_id else "missing claim id"


def r_required_member_id(c: Claim) -> str | None:
    if not c.member_id:
        return "missing member id"
    if not re.match(r"^[A-Z]?\d{6,12}$", c.member_id):
        return f"member id {c.member_id!r} malformed"
    return None


def r_valid_npi(c: Claim) -> str | None:
    if not c.npi:
        return "missing provider NPI"
    if len(c.npi) != 10:
        return f"NPI {c.npi!r} is not 10 digits"
    if not npi_checkdigit_valid(c.npi):
        return f"NPI {c.npi!r} fails CMS check-digit validation"
    return None


def r_diagnosis_present(c: Claim) -> str | None:
    return None if c.diagnosis_codes else "no valid ICD-10 diagnosis codes"


def r_diagnosis_format(c: Claim) -> str | None:
    bad = [d for d in c.diagnosis_codes if not ICD10_RE.match(d)]
    return f"malformed ICD-10 codes: {bad}" if bad else None


def r_lines_present(c: Claim) -> str | None:
    return None if c.lines else "no service lines extracted"


def r_cpt_format(c: Claim) -> str | None:
    bad = [l.cpt for l in c.lines if not CPT_RE.match(l.cpt)]
    return f"malformed CPT codes: {bad}" if bad else None


def r_total_matches_lines(c: Claim) -> str | None:
    if not c.lines:
        return None  # covered by lines_present
    diff = abs(c.total - c.computed_total)
    if diff > 0.01:
        return f"total ${c.total:.2f} does not match sum of lines ${c.computed_total:.2f}"
    return None


def r_units_sane(c: Claim) -> str | None:
    crazy = [l.cpt for l in c.lines if l.units < 1 or l.units > 50]
    return f"implausible unit counts on: {crazy}" if crazy else None


def r_dos_parseable(c: Claim) -> str | None:
    if not c.dos:
        return "missing date of service"
    try:
        datetime.strptime(c.dos, "%Y-%m-%d")
    except ValueError:
        return f"date of service {c.dos!r} is not a valid date"
    return None


def r_dos_not_future(c: Claim) -> str | None:
    try:
        dos = datetime.strptime(c.dos, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None  # handled by parseable rule
    return "date of service is in the future" if dos > date.today() else None


def r_timely_filing(c: Claim) -> str | None:
    """Most payers require filing within 90–365 days; warn past 180."""
    try:
        dos = datetime.strptime(c.dos, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None
    age = (date.today() - dos).days
    return f"claim is {age} days past service date — timely filing risk" if age > 180 else None


def r_charge_outlier(c: Claim) -> str | None:
    big = [l.cpt for l in c.lines if l.charge > 10_000]
    return f"unusually high line charges on: {big}" if big else None


# rule registry: (name, severity, fn)
RULES: list[tuple[str, Severity, object]] = [
    ("required_claim_id", Severity.ERROR, r_required_claim_id),
    ("required_member_id", Severity.ERROR, r_required_member_id),
    ("valid_npi", Severity.ERROR, r_valid_npi),
    ("diagnosis_present", Severity.ERROR, r_diagnosis_present),
    ("diagnosis_format", Severity.ERROR, r_diagnosis_format),
    ("lines_present", Severity.ERROR, r_lines_present),
    ("cpt_format", Severity.ERROR, r_cpt_format),
    ("total_matches_lines", Severity.ERROR, r_total_matches_lines),
    ("units_sane", Severity.WARNING, r_units_sane),
    ("dos_parseable", Severity.ERROR, r_dos_parseable),
    ("dos_not_future", Severity.ERROR, r_dos_not_future),
    ("timely_filing", Severity.WARNING, r_timely_filing),
    ("charge_outlier", Severity.WARNING, r_charge_outlier),
]


def validate_claim(claim: Claim) -> list[ValidationIssue]:
    issues = []
    for name, severity, fn in RULES:
        msg = fn(claim)
        if msg:
            issues.append(ValidationIssue(rule=name, severity=severity, message=msg))
    return issues


def find_duplicates(claims: list[Claim]) -> list[ValidationIssue]:
    """Cross-claim duplicate detection: same member + dos + cpt set."""
    seen: dict[tuple, str] = {}
    dupes: dict[str, list[str]] = {}
    for c in claims:
        key = (c.member_id, c.dos, tuple(sorted(l.cpt for l in c.lines)))
        if key in seen:
            dupes.setdefault(seen[key], []).append(c.claim_id)
            dupes.setdefault(c.claim_id, []).append(seen[key])
        else:
            seen[key] = c.claim_id
    issues = []
    for claim in claims:
        if claim.claim_id in dupes:
            issues.append((claim.claim_id, ValidationIssue(
                rule="duplicate_claim", severity=Severity.WARNING,
                message=f"potential duplicate of {sorted(set(dupes[claim.claim_id]))}",
            )))
    return issues
