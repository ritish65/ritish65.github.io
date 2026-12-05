import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest

from agent_platform.mcp import McpServer, McpClient, PROTOCOL_VERSION
from agent_platform.memory import EpisodicMemory, SemanticMemory, ContextBuilder
from agent_platform.agent import PlatformAgent

SERVER_CMD = [sys.executable,
              os.path.join(os.path.dirname(__file__), "..", "tools_server.py")]


# ---------- MCP protocol (in-process server handling) ----------

def make_test_server():
    server = McpServer(name="test-server")

    @server.tool("echo", "echo back", {"type": "object",
                                       "properties": {"text": {"type": "string"}},
                                       "required": ["text"]})
    def echo(text: str) -> str:
        return f"echo: {text}"

    return server


def test_initialize_handshake():
    server = make_test_server()
    resp = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    import json
    result = json.loads(resp)["result"]
    assert result["protocolVersion"] == PROTOCOL_VERSION
    assert result["serverInfo"]["name"] == "test-server"


def test_tools_list_includes_schemas():
    server = make_test_server()
    resp = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    import json
    tools = json.loads(resp)["result"]["tools"]
    assert tools[0]["name"] == "echo"
    assert "inputSchema" in tools[0]


def test_tool_call_validates_required_params():
    server = make_test_server()
    resp = server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                          "params": {"name": "echo", "arguments": {}}})
    import json
    err = json.loads(resp)["error"]
    assert "missing required" in err["message"]


def test_tool_call_unknown_tool():
    server = make_test_server()
    resp = server.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                          "params": {"name": "nope", "arguments": {}}})
    import json
    assert "unknown tool" in json.loads(resp)["error"]["message"]


def test_tool_error_is_data_not_crash():
    server = McpServer(name="err-server")

    @server.tool("boom", "fails", {"type": "object", "properties": {}, "required": []})
    def boom():
        raise ValueError("kaput")

    resp = server.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                          "params": {"name": "boom", "arguments": {}}})
    import json
    result = json.loads(resp)["result"]
    assert result["isError"] is True
    assert "kaput" in result["content"][0]["text"]


# ---------- MCP over real stdio subprocess ----------

@pytest.fixture(scope="module")
def client():
    c = McpClient(SERVER_CMD)
    yield c
    c.close()


def test_stdio_handshake_and_discovery(client):
    assert client.server_info.get("name") == "healthcare-ai-tools"
    tools = client.list_tools()
    names = {t["name"] for t in tools}
    assert {"icd10_lookup", "drug_interaction_check",
            "medical_knowledge_query", "validate_claim_text"} <= names


def test_stdio_icd10_tool(client):
    text, is_err = client.call_tool("icd10_lookup", {"condition": "hypertension"})
    assert not is_err
    assert "I10" in text


def test_stdio_interaction_tool(client):
    text, _ = client.call_tool("drug_interaction_check",
                               {"medications": ["warfarin", "ibuprofen"]})
    assert "bleeding" in text.lower()


def test_stdio_rag_tool(client):
    text, _ = client.call_tool("medical_knowledge_query",
                               {"question": "What HbA1c diagnoses diabetes?"})
    assert "6.5" in text


# ---------- memory ----------

def test_semantic_memory_reinforcement():
    mem = SemanticMemory()
    mem.remember("user", "condition", "hypertension", confidence=0.8)
    mem.remember("user", "condition", "hypertension", confidence=0.8)  # re-state
    fact = mem.recall("user", "condition")
    assert fact.confidence == pytest.approx(0.9, abs=0.01)
    assert fact.access_count >= 1


def test_semantic_memory_decay():
    mem = SemanticMemory(half_life_days=30)
    fact = mem.remember("user", "preference", "email", confidence=1.0)
    fact.last_accessed = time.time() - 30 * 86400  # one half-life ago
    assert fact.effective_confidence(30) < 0.55
    assert fact.effective_confidence(30) > 0.3


def test_forget_stale():
    mem = SemanticMemory()
    old = mem.remember("user", "ancient", "x", confidence=0.5)
    old.last_accessed = time.time() - 500 * 86400
    mem.remember("user", "fresh", "y", confidence=1.0)
    removed = mem.forget_stale(threshold=0.1)
    assert removed == 1
    assert mem.recall("user", "fresh") is not None


def test_context_compaction_within_budget():
    ep = EpisodicMemory()
    for i in range(30):
        ep.add("user", f"message number {i} with some content to compact")
    builder = ContextBuilder(token_budget=2000)
    assembled = builder.build("q", ep, [], recent_turns=4)
    stats = assembled["stats"]
    assert stats["compaction_applied"]
    assert stats["events_verbatim"] == 4
    assert stats["events_compacted"] == 26
    assert stats["total_tokens"] <= 2000


# ---------- full agent over MCP ----------

@pytest.fixture(scope="module")
def agent(client):
    return PlatformAgent(client)


def test_agent_discovers_tools_dynamically(agent):
    assert "icd10_lookup" in agent.tool_catalog  # learned at runtime, not hardcoded


def test_agent_end_to_end_interaction_query(agent):
    result = agent.handle_query("what are interaction risks of warfarin and ibuprofen?")
    assert "drug_interaction_check" in result.tool_calls
    assert "bleeding" in result.answer.lower()


def test_agent_memory_persists_facts(agent):
    agent.handle_query("I have asthma — please remember that.")
    fact = agent.semantic.recall("user", "condition")
    assert fact is not None


def test_agent_streaming(agent):
    result = agent.handle_query("what is the icd-10 code for diabetes?", stream=True)
    assert result.streamed
    assert "E11.9" in result.answer


def test_agent_logs_episodes(agent):
    before = len(agent.episodic)
    agent.handle_query("what treats hypertension?")
    assert len(agent.episodic) > before
