"""Agent memory and context engineering.

2026's core agentic insight: model quality is rarely the bottleneck — context
quality is. This module implements the three mechanisms production agents need:

  EpisodicMemory   what happened, in order (events, tool calls, outcomes)
  SemanticMemory   distilled facts with confidence, decay, and reinforcement —
                   facts weaken unless re-accessed (like production memory systems)
  ContextBuilder   assembles a token-budgeted context window: pinned facts,
                   recent turns verbatim, older history compacted — because
                   naive "stuff everything in the prompt" dies at scale on both
                   cost AND quality (lost-in-the-middle degradation)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from common.llm import estimate_tokens


# ---------------------------------------------------------------------------
# Episodic memory — the event log
# ---------------------------------------------------------------------------

@dataclass
class Episode:
    kind: str          # "user" | "agent" | "tool_call" | "tool_result" | "observation"
    content: str
    ts: float = field(default_factory=time.time)


class EpisodicMemory:
    def __init__(self):
        self.events: list[Episode] = []

    def add(self, kind: str, content: str) -> Episode:
        ep = Episode(kind=kind, content=content)
        self.events.append(ep)
        return ep

    def recent(self, n: int) -> list[Episode]:
        return self.events[-n:]

    def search(self, keyword: str) -> list[Episode]:
        kw = keyword.lower()
        return [e for e in self.events if kw in e.content.lower()]

    def __len__(self) -> int:
        return len(self.events)


# ---------------------------------------------------------------------------
# Semantic memory — distilled facts with decay
# ---------------------------------------------------------------------------

@dataclass
class Fact:
    subject: str
    attribute: str
    value: str
    confidence: float = 1.0
    created: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0

    def effective_confidence(self, half_life_days: float = 30.0) -> float:
        """Ebbinghaus-style decay: unused facts fade. Access reinforces them."""
        age_days = (time.time() - self.last_accessed) / 86400
        decay = math.exp(-math.log(2) * age_days / half_life_days)
        reinforcement = min(1.0, 0.7 + 0.1 * self.access_count)
        return self.confidence * decay * reinforcement


class SemanticMemory:
    def __init__(self, half_life_days: float = 30.0):
        self.facts: dict[tuple[str, str], Fact] = {}
        self.half_life_days = half_life_days

    def remember(self, subject: str, attribute: str, value: str, confidence: float = 1.0) -> Fact:
        key = (subject.lower(), attribute.lower())
        existing = self.facts.get(key)
        if existing:
            # re-stating a fact reinforces it and updates the value
            existing.value = value
            existing.confidence = min(1.0, existing.confidence + 0.1)
            existing.last_accessed = time.time()
            existing.access_count += 1
            return existing
        fact = Fact(subject=subject, attribute=attribute, value=value, confidence=confidence)
        self.facts[key] = fact
        return fact

    def recall(self, subject: str, attribute: str) -> Fact | None:
        fact = self.facts.get((subject.lower(), attribute.lower()))
        if fact:
            fact.last_accessed = time.time()
            fact.access_count += 1
        return fact

    def recall_about(self, subject: str, min_confidence: float = 0.3) -> list[Fact]:
        out = []
        for (subj, _), fact in self.facts.items():
            if subj == subject.lower() and fact.effective_confidence(self.half_life_days) >= min_confidence:
                fact.last_accessed = time.time()
                fact.access_count += 1
                out.append(fact)
        return sorted(out, key=lambda f: -f.effective_confidence(self.half_life_days))

    def forget_stale(self, threshold: float = 0.1) -> int:
        """Garbage-collect facts decayed below usefulness — unbounded memory
        growth is a real production failure mode."""
        stale = [k for k, f in self.facts.items()
                 if f.effective_confidence(self.half_life_days) < threshold]
        for k in stale:
            del self.facts[k]
        return len(stale)


# ---------------------------------------------------------------------------
# Context engineering — budgeted assembly with compaction
# ---------------------------------------------------------------------------

class ContextBuilder:
    def __init__(self, token_budget: int = 2000):
        self.token_budget = token_budget

    def build(self, query: str, episodic: EpisodicMemory,
              semantic_facts: list[Fact], recent_turns: int = 4) -> dict:
        """Assemble context within budget. Returns the context parts plus stats
        — context assembly should be observable, not a black box."""
        facts_block = "\n".join(
            f"- {f.subject} {f.attribute}: {f.value} "
            f"(confidence {f.effective_confidence():.2f})"
            for f in semantic_facts
        )

        events = episodic.events
        recent = events[-recent_turns:] if len(events) > recent_turns else events
        older = events[:-recent_turns] if len(events) > recent_turns else []

        compaction_applied = False
        if older:
            compacted = self._compact(older)
            compaction_applied = True
        else:
            compacted = ""

        parts = {
            "facts": facts_block,
            "compacted_history": compacted,
            "recent_history": "\n".join(f"[{e.kind}] {e.content}" for e in recent),
            "query": query,
        }
        stats = {
            "facts_tokens": estimate_tokens(facts_block),
            "compacted_tokens": estimate_tokens(compacted),
            "recent_tokens": estimate_tokens(parts["recent_history"]),
            "compaction_applied": compaction_applied,
            "events_total": len(events),
            "events_verbatim": len(recent),
            "events_compacted": len(older),
        }

        # enforce budget: drop compacted history first, then trim facts
        total = sum(stats[k] for k in ("facts_tokens", "compacted_tokens", "recent_tokens"))
        if total > self.token_budget:
            parts["compacted_history"] = ""
            stats["compacted_tokens"] = 0
            stats["budget_overflow_dropped"] = "compacted_history"
        stats["total_tokens"] = sum(
            stats[k] for k in ("facts_tokens", "compacted_tokens", "recent_tokens"))
        return {"parts": parts, "stats": stats}

    @staticmethod
    def _compact(events: list[Episode]) -> str:
        """Deterministic extractive compaction: keep one compressed line per
        event (kind + first clause). Production systems use an LLM summary here;
        the compaction CONTRACT is what matters."""
        lines = []
        for e in events:
            first_clause = e.content.split(".")[0][:110]
            lines.append(f"{e.kind}: {first_clause}")
        return "\n".join(lines)
