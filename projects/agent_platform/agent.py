"""The agent: memory-augmented, MCP-tool-using, streaming.

Loop per turn:
  1. recall     — semantic facts + episodic history assembled within a token budget
  2. plan       — LLM decides which discovered MCP tools to invoke (structured JSON plan)
  3. act        — tools execute over the MCP connection (a real subprocess protocol round-trip)
  4. synthesize — streaming final answer grounded in tool results
  5. remember   — facts extracted and stored with confidence; episode logged

Tool discovery is dynamic: the agent doesn't hardcode tool knowledge, it reads
the server's schema catalog at runtime — the core MCP value proposition.
"""
from __future__ import annotations

import json
import re
import sys
import os
from dataclasses import dataclass, field
from typing import Iterator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.llm import LLM, get_llm, RuleBasedLLM
from .mcp import McpClient
from .memory import EpisodicMemory, SemanticMemory, ContextBuilder


@dataclass
class ToolCall:
    tool: str
    arguments: dict


@dataclass
class TurnResult:
    answer: str
    tool_calls: list[str] = field(default_factory=list)
    context_stats: dict = field(default_factory=dict)
    streamed: bool = False


class PlatformAgent:
    def __init__(self, mcp_client: McpClient, llm: LLM | None = None,
                 context_budget: int = 2000):
        self.mcp = mcp_client
        self.llm = llm or get_llm()
        if isinstance(self.llm, RuleBasedLLM) and not self.llm.handlers:
            self._register_mock_handlers(self.llm)
        self.episodic = EpisodicMemory()
        self.semantic = SemanticMemory()
        self.context = ContextBuilder(token_budget=context_budget)
        # dynamic discovery — no hardcoded tool list
        self.tool_catalog = {t["name"]: t for t in self.mcp.list_tools()}

    # ---------------- planning ----------------

    def plan(self, query: str, context_parts: dict) -> list[ToolCall]:
        catalog_desc = "\n".join(
            f"- {t['name']}: {t['description']} input: {json.dumps(t['inputSchema'].get('properties', {}))}"
            for t in self.tool_catalog.values()
        )
        prompt = (
            "You orchestrate tools. Available tools:\n" + catalog_desc +
            "\n\nDecide which tools to call to answer the user query. "
            "Respond with ONLY a JSON array of {\"tool\": name, \"arguments\": {...}} objects, "
            "or [] if no tool is needed.\n\nUSER QUERY: " + query
        )
        resp = self.llm.complete(prompt, system="You are a precise tool-use planner. JSON only.")
        return self._parse_plan(resp.text)

    @staticmethod
    def _parse_plan(text: str) -> list[ToolCall]:
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if not m:
            return []
        try:
            items = json.loads(m.group(0))
        except json.JSONDecodeError:
            return []
        calls = []
        for item in items:
            if isinstance(item, dict) and "tool" in item:
                calls.append(ToolCall(tool=item["tool"], arguments=item.get("arguments", {})))
        return calls

    # ---------------- acting ----------------

    def act(self, call: ToolCall) -> str:
        if call.tool not in self.tool_catalog:
            return f"error: tool {call.tool!r} not in catalog"
        text, is_error = self.mcp.call_tool(call.tool, call.arguments)
        self.episodic.add("tool_call", f"{call.tool}({json.dumps(call.arguments)})")
        self.episodic.add("tool_result", text[:400])
        return ("ERROR: " if is_error else "") + text

    # ---------------- memory write-back ----------------

    def extract_facts(self, query: str) -> None:
        """Deterministic demo fact extraction: learn user-stated preferences/facts.
        Production systems use an LLM extractor; the memory contract is identical."""
        for pattern, subj, attr in [
            (r"(?:i have|i'm diagnosed with|my)\s+(hypertension|diabetes|asthma|copd)", "user", "condition"),
            (r"i take\s+([a-z]+)", "user", "medication"),
            (r"i prefer\s+([a-z ]+)", "user", "preference"),
        ]:
            for m in re.finditer(pattern, query.lower()):
                self.semantic.remember(subj, attr, m.group(1).strip(), confidence=0.9)

    # ---------------- streaming synthesis ----------------

    def stream_answer(self, query: str, tool_outputs: list[str]) -> Iterator[str]:
        """Chunked streaming — production UX is streaming UX. The abstraction
        mirrors SSE/token streaming even though the offline mock yields fast."""
        context = "\n".join(tool_outputs)
        resp = self.llm.complete(
            f"Answer the user using the tool results below. Be concise and accurate.\n"
            f"QUERY: {query}\n\nTOOL RESULTS:\n{context}",
            system="You are a careful clinical assistant.",
        )
        # stream in small chunks like a real token stream
        text = resp.text
        chunk_size = max(8, len(text) // 12)
        for i in range(0, len(text), chunk_size):
            yield text[i:i + chunk_size]

    # ---------------- the turn ----------------

    def handle_query(self, query: str, stream: bool = False) -> TurnResult:
        self.extract_facts(query)
        facts = self.semantic.recall_about("user")
        assembled = self.context.build(query, self.episodic, facts)

        self.episodic.add("user", query)
        calls = self.plan(query, assembled["parts"])
        outputs = [self.act(c) for c in calls]

        result = TurnResult(
            answer="",
            tool_calls=[c.tool for c in calls],
            context_stats=assembled["stats"],
        )

        if stream:
            chunks = list(self.stream_answer(query, outputs or ["(no tool results)"]))
            result.answer = "".join(chunks)
            result.streamed = True
        else:
            resp = self.llm.complete(
                f"Answer the user using the tool results below.\nQUERY: {query}\n\n"
                f"TOOL RESULTS:\n" + "\n".join(outputs or ["(no tool results)"]),
                system="You are a careful clinical assistant.",
            )
            result.answer = resp.text

        self.episodic.add("agent", result.answer[:400])
        return result

    # ---------------- offline mock behaviors ----------------

    @staticmethod
    def _register_mock_handlers(llm: RuleBasedLLM) -> None:
        def planner_handler(match, prompt):
            query = prompt.split("USER QUERY:")[1].strip().lower()
            calls = []
            if any(w in query for w in ("interaction", "medications", "drug")) and \
                    any(m in query for m in ("warfarin", "ibuprofen", "aspirin", "lisinopril", "metformin")):
                meds = re.findall(r"warfarin|ibuprofen|aspirin|lisinopril|metformin|prednisone", query)
                calls.append({"tool": "drug_interaction_check", "arguments": {"medications": meds}})
            icd_terms = [t for t in ("hypertension", "diabetes", "asthma", "pneumonia", "copd", "migraine")
                         if t in query]
            if "icd" in query or "code" in query or "billing" in query:
                for t in icd_terms[:2]:
                    calls.append({"tool": "icd10_lookup", "arguments": {"condition": t}})
            if not calls and any(w in query for w in ("what", "how", "when", "treat", "manage", "target", "dose")):
                calls.append({"tool": "medical_knowledge_query",
                              "arguments": {"question": query[:200]}})
            if "claim" in query and "validate" in query:
                calls.append({"tool": "validate_claim_text", "arguments": {"claim_text": query}})
            return json.dumps(calls)

        def synth_handler(match, prompt):
            results = prompt.split("TOOL RESULTS:")[1].strip()
            query = prompt.split("QUERY:")[1].split("TOOL RESULTS:")[0].strip().lower()
            if "(no tool results)" in results:
                if any(w in query for w in ("remember", "i have", "i take", "i prefer")):
                    return "Noted — I've remembered that and will use it in our conversation."
                return "I don't have enough information to answer that — no applicable tools returned data."
            # compress whitespace and lead with the substance of the first result
            clean = re.sub(r"\s+", " ", results)
            clean = re.sub(r"^#+ ?", "", clean)
            body = clean[:320].rsplit(" ", 1)[0]
            return f"Based on the retrieved information: {body}"

        llm.register(r"Decide which tools to call", planner_handler)
        llm.register(r"Answer the user using the tool results", synth_handler)
