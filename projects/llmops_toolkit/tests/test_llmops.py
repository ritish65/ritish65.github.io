import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest

from llmops_toolkit.pii import redact, scan, Vault
from llmops_toolkit.grounding import check_grounding
from llmops_toolkit.validation import validate, parse_and_validate
from llmops_toolkit.prompt_registry import PromptRegistry
from llmops_toolkit.eval_harness import run_suite, score_output
from llmops_toolkit.tracing import Tracer
from common.llm import ScriptedLLM

PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "prompts")


# ---------- PII ----------

def test_pii_detects_all_types():
    text = ("SSN 078-05-1120, email a.b@test.com, phone (555) 123-4567, "
            "MRN 1234567, DOB 03/14/1965, card 4111 1111 1111 1111")
    kinds = {m.kind for m in scan(text)}
    assert {"SSN", "EMAIL", "PHONE", "MRN", "DATE_OF_BIRTH", "CREDIT_CARD"} <= kinds


def test_pii_redaction_is_irreversible():
    text = "Patient SSN 078-05-1120 called."
    result = redact(text)
    assert "078-05-1120" not in result.text
    assert "[SSN_1]" in result.text


def test_pii_invalid_cc_rejected_by_luhn():
    assert scan("card 4111 1111 1111 1112") == []  # fails checksum — not a real card number
    assert scan("card 4111 1111 1111 1111") != []  # passes checksum


def test_vault_roundtrip():
    vault = Vault()
    original = "SSN 078-05-1120 and email x@y.com"
    tokenized, n = vault.tokenize(original)
    assert n == 2
    assert "078-05-1120" not in tokenized
    assert vault.detokenize(tokenized) == original


def test_no_false_positives_on_clean_text():
    assert scan("Patient presents with fever and cough.") == []


# ---------- grounding ----------

SOURCES = [
    "Warfarin targets INR 2.0 to 3.0 for atrial fibrillation.",
    "Ibuprofen increases bleeding risk when combined with warfarin.",
]


def test_grounding_accepts_faithful_answer():
    ans = "Warfarin targets INR 2.0 to 3.0 [1]. Ibuprofen increases bleeding risk [2]."
    report = check_grounding(ans, SOURCES)
    assert report.grounded
    assert not report.numeric_violations


def test_grounding_catches_hallucinated_numbers():
    ans = "Warfarin targets INR 4.0 to 5.0 [1]."
    report = check_grounding(ans, SOURCES)
    assert not report.grounded
    assert any(v.startswith("4") or v.startswith("5") for v in report.numeric_violations)


def test_grounding_catches_invalid_citations():
    ans = "Warfarin targets INR 2.0 to 3.0 [7]."
    report = check_grounding(ans, SOURCES)
    assert 7 in report.invalid_citations


def test_grounding_catches_fabricated_entities():
    ans = "Warfarin targets INR 2.0 to 3.0 [1]. Eliquis dosing is identical to warfarin in practice."
    report = check_grounding(ans, SOURCES)
    assert "Eliquis" in report.entity_violations


# ---------- validation ----------

SCHEMA = {
    "type": "object",
    "required": ["name", "dose_mg", "frequency"],
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "dose_mg": {"type": "number", "minimum": 0, "maximum": 5000},
        "frequency": {"type": "string", "enum": ["daily", "bid", "tid", "prn"]},
        "interactions": {"type": "array", "items": {"type": "string"}},
    },
}


def test_validation_accepts_valid():
    data = {"name": "metformin", "dose_mg": 1000, "frequency": "bid", "interactions": []}
    assert validate(data, SCHEMA).valid


def test_validation_catches_enum_violation():
    data = {"name": "metformin", "dose_mg": 1000, "frequency": "hourly"}
    result = validate(data, SCHEMA)
    assert not result.valid
    assert any("enum" in e for e in result.errors)


def test_validation_catches_missing_required():
    result = validate({"name": "x"}, SCHEMA)
    assert not result.valid
    assert any("required" in e for e in result.errors)


def test_parse_and_validate_handles_markdown_fences():
    text = 'Here is the output:\n```json\n{"name": "metformin", "dose_mg": 500, "frequency": "bid"}\n```'
    data, result = parse_and_validate(text, SCHEMA)
    assert result.valid
    assert data["name"] == "metformin"


def test_parse_and_validate_rejects_broken_json():
    _, result = parse_and_validate("not json at all", SCHEMA)
    assert not result.valid


# ---------- prompt registry ----------

def test_registry_loads_and_versions():
    reg = PromptRegistry(PROMPTS_DIR)
    assert reg.latest_version("summarize") == "v2"
    v1 = reg.load("summarize", "v1")
    v2 = reg.load("summarize", "v2")
    assert v1.sha256 != v2.sha256  # immutable, content-hashed
    assert "grounding" in v2.metadata.get("description", "")


def test_registry_strict_rendering():
    reg = PromptRegistry(PROMPTS_DIR)
    pv = reg.load("summarize", "v1")
    assert "hello" in pv.render(text="hello")
    with pytest.raises(KeyError):
        pv.render()  # missing variable
    with pytest.raises(KeyError):
        pv.render(text="x", bogus="y")  # unexpected variable


# ---------- eval harness ----------

def test_score_output_numeric_fidelity():
    failures = score_output("dose is 500mg", {"numeric_fidelity": True},
                            prompt_text="the dose is 500mg daily")
    assert failures == []
    failures = score_output("dose is 900mg", {"numeric_fidelity": True},
                            prompt_text="the dose is 500mg daily")
    assert failures  # 900 not in input


def test_suite_gate_pass_and_fail():
    class FakePrompt:
        name = "test"
        version = "v1"

        def render(self, **kw):
            return kw.get("text", "")

    llm = ScriptedLLM(["metformin 1000mg dose", "totally wrong answer"])
    cases = [
        {"name": "c1", "input": {"text": "x"}, "expect": {"contains": ["metformin"]}},
        {"name": "c2", "input": {"text": "y"}, "expect": {"contains": ["metformin"]}},
    ]
    report, gate_ok = run_suite("s", FakePrompt(), cases, llm, gate_pass_rate=1.0)
    assert report.pass_rate == 0.5
    assert not gate_ok
    report2, gate_ok2 = run_suite("s", FakePrompt(), cases, ScriptedLLM(["metformin", "metformin"]),
                                  gate_pass_rate=0.5)
    assert report2.pass_rate == 1.0
    assert gate_ok2


# ---------- tracing ----------

def test_tracer_aggregates_cost_and_latency():
    tracer = Tracer()
    llm = ScriptedLLM(["resp one", "resp two"])
    for _ in range(2):
        with tracer.span("call", feature="feat-a") as span:
            resp = llm.complete("prompt text here")
            tracer.record_llm_response(span, resp)
    agg = tracer.aggregate()
    assert agg["feat-a"]["calls"] == 2
    assert agg["feat-a"]["error_rate"] == 0.0
    assert agg["feat-a"]["total_tokens"] > 0


def test_tracer_captures_errors():
    tracer = Tracer()
    with pytest.raises(ValueError):
        with tracer.span("boom", feature="feat-x"):
            raise ValueError("kablam")
    assert tracer.aggregate()["feat-x"]["error_rate"] == 1.0


def test_tracer_export(tmp_path):
    tracer = Tracer()
    with tracer.span("s", feature="f"):
        pass
    out = tmp_path / "t.jsonl"
    tracer.export_jsonl(str(out))
    import json
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["feature"] == "f"
