"""Base vs fine-tuned comparison harness.

The only honest way to claim a fine-tune worked: same eval suite, same scorers,
both models, statistical comparison — plus per-case regression detection,
because aggregate improvement can hide cases that got worse (and in production,
the regressions are what users scream about).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.llm import LLM
from llmops_toolkit.eval_harness import score_output


@dataclass
class ComparisonReport:
    n_cases: int
    base_pass: int
    tuned_pass: int
    improved_cases: list[str] = field(default_factory=list)
    regressed_cases: list[str] = field(default_factory=list)
    per_case: list[dict] = field(default_factory=list)

    @property
    def base_pass_rate(self) -> float:
        return self.base_pass / self.n_cases if self.n_cases else 0.0

    @property
    def tuned_pass_rate(self) -> float:
        return self.tuned_pass / self.n_cases if self.n_cases else 0.0

    @property
    def net_improvement(self) -> float:
        return self.tuned_pass_rate - self.base_pass_rate

    def summary(self) -> str:
        lines = [
            f"cases: {self.n_cases}",
            f"base model pass rate:      {self.base_pass_rate:.0%} ({self.base_pass}/{self.n_cases})",
            f"fine-tuned pass rate:      {self.tuned_pass_rate:.0%} ({self.tuned_pass}/{self.n_cases})",
            f"net improvement:           {self.net_improvement:+.0%}",
            f"cases improved:            {len(self.improved_cases)}",
            f"cases REGRESSED:           {len(self.regressed_cases)}",
        ]
        if self.regressed_cases:
            lines.append(f"  regressions: {self.regressed_cases}")
        verdict = "SHIP" if self.net_improvement > 0 and not self.regressed_cases else \
                  "SHIP WITH CAUTION" if self.net_improvement > 0 else "DO NOT SHIP"
        lines.append(f"verdict: {verdict}")
        return "\n".join(lines)


def compare_models(base_llm: LLM, tuned_llm: LLM, cases: list[dict],
                   prompt_template: str = "{input}") -> ComparisonReport:
    report = ComparisonReport(n_cases=len(cases), base_pass=0, tuned_pass=0)
    for case in cases:
        prompt_text = case.get("prompt") or prompt_template.format(**case.get("input", {}))
        expect = case.get("expect", {})

        base_out = base_llm.complete(prompt_text).text
        tuned_out = tuned_llm.complete(prompt_text).text

        base_failures = score_output(base_out, expect, prompt_text=prompt_text)
        tuned_failures = score_output(tuned_out, expect, prompt_text=prompt_text)
        base_ok, tuned_ok = not base_failures, not tuned_failures

        report.base_pass += base_ok
        report.tuned_pass += tuned_ok
        name = case.get("name", "unnamed")
        if tuned_ok and not base_ok:
            report.improved_cases.append(name)
        elif base_ok and not tuned_ok:
            report.regressed_cases.append(name)
        report.per_case.append({
            "name": name,
            "base_pass": base_ok,
            "tuned_pass": tuned_ok,
            "base_failures": base_failures[:2],
            "tuned_failures": tuned_failures[:2],
        })
    return report
