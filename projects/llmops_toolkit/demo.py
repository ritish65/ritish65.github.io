"""End-to-end LLMOps demo: the full safe-shipping workflow.

  1. PII redaction BEFORE any text reaches the model
  2. versioned prompt loading from the registry
  3. regression eval suite comparing prompt versions (with a ship gate)
  4. grounding check on generated output
  5. cost/latency observability dashboard across everything

    python projects/llmops_toolkit/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common.llm import RuleBasedLLM
from llmops_toolkit.pii import redact, Vault
from llmops_toolkit.prompt_registry import PromptRegistry
from llmops_toolkit.eval_harness import run_suite, load_cases
from llmops_toolkit.grounding import check_grounding
from llmops_toolkit.tracing import Tracer


def make_demo_llm() -> RuleBasedLLM:
    """A mock model that summarizes faithfully, copying exact facts and numbers."""
    import re

    def summarize_handler(match, prompt):
        text = prompt.split("TEXT:")[1].strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        bullets = [f"- {s.rstrip('.')}." for s in sentences[:3]]
        while len(bullets) < 3:
            bullets.append("- No additional findings documented.")
        return "\n".join(bullets)

    llm = RuleBasedLLM()
    llm.register(r"Summarize the following clinical text", summarize_handler)
    return llm


def main():
    tracer = Tracer()
    llm = make_demo_llm()
    registry = PromptRegistry(os.path.join(os.path.dirname(__file__), "prompts"))

    print("STEP 1 — PII redaction before the model ever sees text")
    print("-" * 60)
    sensitive = ("Patient John Smith, SSN 078-05-1120, MRN 4829102, email js@example.com, "
                 "phone (555) 123-4567, DOB 03/14/1965, presents with hypertension.")
    result = redact(sensitive)
    print(f"original:  {sensitive}")
    print(f"redacted:  {result.text}")
    print(f"detected:  {result.counts_by_kind}")

    vault = Vault()
    tokenized, n = vault.tokenize(sensitive)
    print(f"\ntokenized: {tokenized}")
    print(f"roundtrip ok: {vault.detokenize(tokenized) == sensitive}")

    print("\nSTEP 2 — versioned prompts from the registry")
    print("-" * 60)
    for v in registry.list_versions("summarize"):
        pv = registry.load("summarize", v)
        print(f"  summarize/{v}  sha={pv.sha256}  desc={pv.metadata.get('description', '')}")

    print("\nSTEP 3 — regression eval across prompt versions (ship gate)")
    print("-" * 60)
    cases = load_cases(os.path.join(os.path.dirname(__file__), "evals", "summarize_cases.jsonl"))
    clinical_text = redact(  # PII never reaches the model
        "Patient on metformin 1000mg twice daily for type 2 diabetes, "
        "lisinopril 20mg daily for hypertension. BP 148/92. HbA1c 7.2 percent. "
        "Denies chest pain. SSN 078-05-1120 on file."
    ).text
    gate_failed = False
    for version in registry.list_versions("summarize"):
        prompt = registry.load("summarize", version)
        with tracer.span("eval_suite", feature="evals", prompt_version=f"summarize/{version}") as span:
            report, gate_ok = run_suite("summarize-regression", prompt, cases, llm, gate_pass_rate=1.0)
        print(report.summary())
        print(f"  ship gate: {'PASS' if gate_ok else 'FAIL'}\n")
        if not gate_ok:
            gate_failed = True

    print("STEP 4 — grounding check on a generated answer")
    print("-" * 60)
    sources = [
        "Warfarin is monitored by INR targeting 2.0 to 3.0.",
        "NSAIDs such as ibuprofen increase bleeding risk with warfarin.",
    ]
    good_answer = "Warfarin requires INR monitoring targeting 2.0 to 3.0 [1]. Ibuprofen increases bleeding risk [2]."
    bad_answer = "Warfarin requires INR monitoring targeting 4.0 to 5.0 [1]. Take with aspirin daily [9]. Eliquis is identical."
    for label, ans in [("faithful answer", good_answer), ("hallucinated answer", bad_answer)]:
        rep = check_grounding(ans, sources)
        print(f"{label}:")
        print(rep.summary())
        print()

    print("STEP 5 — observability: cost & latency across features")
    print("-" * 60)
    # simulate a few traced production calls
    for i in range(3):
        with tracer.span("summarize_call", feature="clinical-summary",
                         prompt_version="summarize/v2") as span:
            resp = llm.complete(f"Summarize the following clinical text\n\nTEXT:\n{clinical_text}")
            tracer.record_llm_response(span, resp)
    with tracer.span("rag_answer", feature="patient-portal-qa") as span:
        resp = llm.complete("Answer the medical question...")
        tracer.record_llm_response(span, resp)
    print(tracer.render_dashboard())
    tracer.export_jsonl(os.path.join(os.path.dirname(__file__), "traces.jsonl"))
    print("\nspans exported to traces.jsonl")


if __name__ == "__main__":
    main()
