"""Regression eval harness for prompts and models.

The workflow this enables: change a prompt (or model, or temperature) -> run the
suite -> compare metric deltas against the previous baseline -> ship only if the
gate passes. This is the difference between LLM engineering and LLM gambling.

Scorers (composable):
  - contains / not_contains      substring presence
  - regex                        pattern match
  - numeric_fidelity             every number in output appears in input (anti-hallucination)
  - json_schema                  structured output validation
  - max_latency_ms               performance regression check

Eval case format (JSONL):
  {"input": {...template vars...}, "expect": {"contains": [...], ...}, "name": "..."}
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from common.llm import LLM, cost_usd
from .validation import parse_and_validate
from .grounding import _normalize_numbers


@dataclass
class CaseResult:
    name: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    output: str = ""


@dataclass
class SuiteReport:
    suite: str
    prompt_version: str
    total: int
    passed: int
    results: list[CaseResult] = field(default_factory=list)
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    def summary(self) -> str:
        lines = [
            f"suite={self.suite} prompt={self.prompt_version}",
            f"pass rate: {self.passed}/{self.total} ({self.pass_rate:.0%})",
            f"total cost: ${self.total_cost_usd:.6f}  total latency: {self.total_latency_ms:.0f}ms",
        ]
        for r in self.results:
            mark = "PASS" if r.passed else "FAIL"
            line = f"  [{mark}] {r.name} ({r.latency_ms:.0f}ms)"
            if r.failures:
                line += " — " + "; ".join(r.failures[:3])
            lines.append(line)
        return "\n".join(lines)


def score_output(output: str, expect: dict, prompt_text: str = "") -> list[str]:
    """Returns list of failure strings (empty = pass)."""
    failures = []
    lower = output.lower()

    for needle in expect.get("contains", []):
        if needle.lower() not in lower:
            failures.append(f"missing required content: {needle!r}")
    for needle in expect.get("not_contains", []):
        if needle.lower() in lower:
            failures.append(f"forbidden content present: {needle!r}")
    if "regex" in expect and not re.search(expect["regex"], output, re.DOTALL):
        failures.append(f"regex not matched: {expect['regex']}")

    if expect.get("numeric_fidelity") and prompt_text:
        input_numbers = _normalize_numbers(prompt_text)
        hallucinated = [n for n in _normalize_numbers(output) if n not in input_numbers]
        if hallucinated:
            failures.append(f"numbers not present in input: {hallucinated}")

    if "json_schema" in expect:
        _, result = parse_and_validate(output, expect["json_schema"])
        if not result.valid:
            failures.extend(result.errors[:3])

    if "min_bullets" in expect:
        bullets = len(re.findall(r"^\s*[-*•]", output, re.MULTILINE))
        if bullets < expect["min_bullets"]:
            failures.append(f"only {bullets} bullets, need {expect['min_bullets']}")

    return failures


def run_suite(suite_name: str, prompt, cases: list[dict], llm: LLM,
              system: str = "", gate_pass_rate: float = 1.0) -> tuple[SuiteReport, bool]:
    report = SuiteReport(suite=suite_name, prompt_version=f"{prompt.name}/{prompt.version}",
                         total=len(cases), passed=0)
    for case in cases:
        rendered = prompt.render(**case["input"])
        t0 = time.perf_counter()
        resp = llm.complete(rendered, system=system)
        latency = (time.perf_counter() - t0) * 1000
        report.total_cost_usd += cost_usd(resp.model, resp.prompt_tokens, resp.completion_tokens)
        report.total_latency_ms += latency

        failures = score_output(resp.text, case.get("expect", {}), prompt_text=rendered)
        if "max_latency_ms" in case.get("expect", {}) and latency > case["expect"]["max_latency_ms"]:
            failures.append(f"latency {latency:.0f}ms exceeds budget")

        result = CaseResult(name=case.get("name", "unnamed"), passed=not failures,
                            failures=failures, latency_ms=latency, output=resp.text)
        report.results.append(result)
        if result.passed:
            report.passed += 1

    gate_ok = report.pass_rate >= gate_pass_rate
    return report, gate_ok


def load_cases(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
