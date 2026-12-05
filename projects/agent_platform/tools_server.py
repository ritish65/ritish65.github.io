"""MCP tools server — exposes capabilities from across this repo as MCP tools.

This is the platform story: the RAG platform, clinical tools, and claims engine
were built as independent projects; MCP turns them into composable agent
capabilities with zero rewrites. Any MCP host (this agent, Claude Desktop, an
IDE) can now discover and use them.

Run standalone:  python projects/agent_platform/tools_server.py
(usually spawned by an MCP client, not run by hand)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from agent_platform.mcp import McpServer

server = McpServer(name="healthcare-ai-tools", version="1.0.0")


@server.tool(
    "icd10_lookup",
    "Look up the ICD-10 billing code and description for a medical condition.",
    {"type": "object",
     "properties": {"condition": {"type": "string", "description": "condition name, e.g. 'hypertension'"}},
     "required": ["condition"]},
)
def icd10_lookup(condition: str) -> str:
    from clinical_docs_agent.tools import lookup_icd10
    hit = lookup_icd10(condition)
    if not hit:
        return f"no ICD-10 code found for {condition!r}"
    return f"{condition}: {hit[0]} — {hit[1]}"


@server.tool(
    "drug_interaction_check",
    "Check a list of medications for dangerous drug-drug interactions.",
    {"type": "object",
     "properties": {"medications": {"type": "array", "items": {"type": "string"}}},
     "required": ["medications"]},
)
def drug_interaction_check(medications: list) -> str:
    from clinical_docs_agent.tools import check_drug_interactions
    meds = [str(m).lower() for m in medications]
    alerts = check_drug_interactions(meds)
    return "\n".join(alerts) if alerts else "no known interactions among: " + ", ".join(meds)


@server.tool(
    "medical_knowledge_query",
    "Answer a medical knowledge question using the hybrid RAG knowledge base, with citations.",
    {"type": "object",
     "properties": {"question": {"type": "string"}},
     "required": ["question"]},
)
def medical_knowledge_query(question: str) -> str:
    from medical_rag.pipeline import RAGPipeline
    global _rag
    try:
        _rag
    except NameError:
        _rag = RAGPipeline()
        _rag.index_directory(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          "..", "medical_rag", "data", "knowledge"))
    ans = _rag.query(question)
    sources = "; ".join(f"[{c['ref']}] {c['doc_id']}" for c in ans.citations[:3])
    return f"{ans.text}\n(sources: {sources})"


@server.tool(
    "validate_claim_text",
    "Validate a medical claim document: extraction, rules engine, routing decision.",
    {"type": "object",
     "properties": {"claim_text": {"type": "string"}},
     "required": ["claim_text"]},
)
def validate_claim_text(claim_text: str) -> str:
    from claims_automation.extract import extract_claim
    from claims_automation.rules import validate_claim
    from claims_automation.routing import route
    from claims_automation.models import ClaimResult
    claim = extract_claim(claim_text)
    result = ClaimResult(claim=claim)
    result.issues = validate_claim(claim)
    route(result)
    lines = [f"disposition: {result.disposition.value}"]
    lines.extend(f"  - {r}" for r in result.reasons)
    return "\n".join(lines)


if __name__ == "__main__":
    server.serve_stdio()
