import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest

from claims_automation.extract import extract_claim, mean_confidence
from claims_automation.models import Disposition, Severity
from claims_automation.pipeline import process_directory, process_claims
from claims_automation.rules import validate_claim, npi_checkdigit_valid

CLAIMS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "claims")

VALID_CLAIM = """CLAIM ID: CLM-T1
PATIENT: Test Patient
MEMBER ID: M12345678
DOB: 01/01/1980
PROVIDER NPI: 1234567893
RENDERING PROVIDER: Dr. Test
DOS: 2026-11-01
DIAGNOSIS: E11.9
LINE 1: CPT 99213 x1 @ 150.00
TOTAL: 150.00
"""


# ---------- extraction ----------

def test_extraction_fields():
    claim = extract_claim(VALID_CLAIM)
    assert claim.claim_id == "CLM-T1"
    assert claim.member_id == "M12345678"
    assert claim.npi == "1234567893"
    assert claim.dos == "2026-11-01"
    assert claim.diagnosis_codes == ["E11.9"]
    assert len(claim.lines) == 1
    assert claim.lines[0].cpt == "99213"
    assert claim.total == 150.00
    assert mean_confidence(claim) > 0.8


def test_extraction_confidence_drops_on_missing_fields():
    claim = extract_claim("CLAIM ID: CLM-T2\nTOTAL: 10.00\n")
    assert mean_confidence(claim) < 0.5


# ---------- rules ----------

def test_npi_checkdigit_cms_canonical():
    assert npi_checkdigit_valid("1234567893")  # CMS documentation example
    assert not npi_checkdigit_valid("1234567899")
    assert not npi_checkdigit_valid("12345")


def test_valid_claim_has_no_errors():
    claim = extract_claim(VALID_CLAIM)
    errors = [i for i in validate_claim(claim) if i.severity == Severity.ERROR]
    assert errors == []


def test_total_mismatch_detected():
    text = VALID_CLAIM.replace("TOTAL: 150.00", "TOTAL: 175.00")
    claim = extract_claim(text)
    rules = {i.rule for i in validate_claim(claim)}
    assert "total_matches_lines" in rules


def test_missing_diagnosis_detected():
    text = VALID_CLAIM.replace("DIAGNOSIS: E11.9\n", "")
    claim = extract_claim(text)
    rules = {i.rule for i in validate_claim(claim)}
    assert "diagnosis_present" in rules


def test_bad_npi_detected():
    text = VALID_CLAIM.replace("1234567893", "1234567899")
    claim = extract_claim(text)
    rules = {i.rule for i in validate_claim(claim)}
    assert "valid_npi" in rules


def test_units_outlier_warning():
    text = VALID_CLAIM.replace("x1 @ 150.00", "x99 @ 150.00").replace("TOTAL: 150.00", "TOTAL: 14850.00")
    claim = extract_claim(text)
    warnings = {i.rule for i in validate_claim(claim) if i.severity == Severity.WARNING}
    assert "units_sane" in warnings


# ---------- routing & batch pipeline ----------

@pytest.fixture(scope="module")
def batch_report():
    return process_directory(CLAIMS_DIR)


def test_batch_processes_all_claims(batch_report):
    assert batch_report.total == 8


def test_clean_low_dollar_auto_approves(batch_report):
    by_id = {r.claim.claim_id: r for r in batch_report.results}
    assert by_id["CLM-1001"].disposition == Disposition.AUTO_APPROVE


def test_duplicates_route_to_review(batch_report):
    by_id = {r.claim.claim_id: r for r in batch_report.results}
    # CLM-1002 and CLM-1003 are duplicates of each other
    assert by_id["CLM-1002"].disposition == Disposition.REVIEW
    assert by_id["CLM-1003"].disposition == Disposition.REVIEW
    assert any(i.rule == "duplicate_claim" for i in by_id["CLM-1002"].issues)


def test_error_claims_reject(batch_report):
    by_id = {r.claim.claim_id: r for r in batch_report.results}
    assert by_id["CLM-1004"].disposition == Disposition.REJECT  # bad npi + total mismatch
    assert by_id["CLM-1005"].disposition == Disposition.REJECT  # no diagnosis


def test_high_dollar_routes_to_review(batch_report):
    by_id = {r.claim.claim_id: r for r in batch_report.results}
    assert by_id["CLM-1006"].disposition == Disposition.REVIEW
    assert any("high-dollar" in reason for reason in by_id["CLM-1006"].reasons)


def test_timely_filing_warning(batch_report):
    by_id = {r.claim.claim_id: r for r in batch_report.results}
    assert any(i.rule == "timely_filing" for i in by_id["CLM-1007"].issues)


def test_review_queue_is_priority_sorted(batch_report):
    queue = batch_report.review_queue()
    priorities = [r.priority for r in queue]
    assert priorities == sorted(priorities, reverse=True)


def test_every_decision_has_reasons(batch_report):
    for r in batch_report.results:
        assert r.reasons, f"{r.claim.claim_id} has no explainability reasons"


def test_metrics_present(batch_report):
    assert 0.0 <= batch_report.auto_adjudication_rate <= 1.0
    assert batch_report.throughput_per_sec > 0
    assert isinstance(batch_report.error_distribution(), dict)
