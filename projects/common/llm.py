"""LLM provider abstraction.

Every project in this repo talks to an LLM only through the `LLM` protocol.
This gives us:
  - deterministic, offline, zero-cost testing via RuleBasedLLM / ScriptedLLM
  - a single place to swap in a real provider (OpenAILLM, pure stdlib HTTP)
  - honest latency/cost instrumentation at the call boundary
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol


@dataclass
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def estimate_tokens(text: str) -> int:
    """Cheap heuristic token estimate (~4 chars/token). Good enough for cost telemetry."""
    return max(1, len(text) // 4)


class LLM(Protocol):
    def complete(self, prompt: str, system: str = "", temperature: float = 0.0) -> LLMResponse:
        ...


# ---------------------------------------------------------------------------
# Rule-based mock LLM: deterministic offline behavior.
# Handlers are (regex, fn) pairs evaluated in registration order; the first
# pattern matching the prompt wins. `fn` receives (match, prompt) -> str.
# ---------------------------------------------------------------------------

Handler = tuple[re.Pattern, Callable[[re.Match, str], str]]


class RuleBasedLLM:
    def __init__(self, model: str = "mock-llm-1"):
        self.model = model
        self.handlers: list[Handler] = []
        self.calls: list[dict] = []  # call log for tests/observability

    def register(self, pattern: str, fn: Callable[[re.Match, str], str]) -> "RuleBasedLLM":
        self.handlers.append((re.compile(pattern, re.IGNORECASE | re.DOTALL), fn))
        return self

    def complete(self, prompt: str, system: str = "", temperature: float = 0.0) -> LLMResponse:
        start = time.perf_counter()
        text = None
        for pattern, fn in self.handlers:
            m = pattern.search(prompt)
            if m:
                text = fn(m, prompt)
                break
        if text is None:
            text = self._fallback(prompt)
        latency = (time.perf_counter() - start) * 1000
        self.calls.append({"prompt": prompt[:500], "system": system[:200], "response": text[:500]})
        return LLMResponse(
            text=text,
            model=self.model,
            prompt_tokens=estimate_tokens(system + prompt),
            completion_tokens=estimate_tokens(text),
            latency_ms=latency,
        )

    def _fallback(self, prompt: str) -> str:
        return "INSUFFICIENT_CONTEXT: no scripted behavior matched this prompt."


class ScriptedLLM:
    """Returns queued responses in order. Useful for precise unit tests."""

    def __init__(self, responses: list[str], model: str = "scripted-llm"):
        self.responses = list(responses)
        self.model = model
        self.calls: list[str] = []

    def complete(self, prompt: str, system: str = "", temperature: float = 0.0) -> LLMResponse:
        self.calls.append(prompt)
        if not self.responses:
            raise AssertionError("ScriptedLLM ran out of queued responses")
        text = self.responses.pop(0)
        return LLMResponse(
            text=text,
            model=self.model,
            prompt_tokens=estimate_tokens(system + prompt),
            completion_tokens=estimate_tokens(text),
            latency_ms=0.0,
        )


# ---------------------------------------------------------------------------
# Optional real provider — pure stdlib, no openai package required.
# Activated by setting OPENAI_API_KEY; otherwise projects fall back to mock.
# ---------------------------------------------------------------------------

# Cost per 1K tokens (USD) — illustrative, update as pricing changes.
MODEL_COSTS = {
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-4o": {"input": 0.0025, "output": 0.01},
    "mock-llm-1": {"input": 0.0, "output": 0.0},
    "scripted-llm": {"input": 0.0, "output": 0.0},
}


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    rates = MODEL_COSTS.get(model, {"input": 0.0, "output": 0.0})
    return (prompt_tokens * rates["input"] + completion_tokens * rates["output"]) / 1000.0


class OpenAILLM:
    def __init__(self, model: str = "gpt-4o-mini", api_key: Optional[str] = None,
                 base_url: str = "https://api.openai.com/v1"):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not set")

    def complete(self, prompt: str, system: str = "", temperature: float = 0.0) -> LLMResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"OpenAI API error {e.code}: {e.read().decode()[:500]}") from e
        latency = (time.perf_counter() - start) * 1000
        choice = payload["choices"][0]["message"]["content"]
        usage = payload.get("usage", {})
        return LLMResponse(
            text=choice,
            model=self.model,
            prompt_tokens=usage.get("prompt_tokens", estimate_tokens(system + prompt)),
            completion_tokens=usage.get("completion_tokens", estimate_tokens(choice)),
            latency_ms=latency,
        )


def get_llm(prefer_real: bool = True) -> LLM:
    """Factory: real provider when a key is present, otherwise a rule-based mock.

    Projects register their own handlers on the mock after receiving it.
    """
    if prefer_real and os.environ.get("OPENAI_API_KEY"):
        return OpenAILLM()
    return RuleBasedLLM()
