# Project 5 — Agent Platform: MCP, Memory & Context Engineering

The 2026 agentic stack in one project: a real **Model Context Protocol** server
and client, **agent memory** (episodic + semantic with decay), **context
engineering** with token budgets and compaction, and **streaming** responses —
with tools composed from the other projects in this repo.

## Why it's built this way (interview talking points)

- **MCP implemented at the protocol level** — newline-delimited JSON-RPC 2.0 over
  stdio, the actual transport MCP hosts use. `initialize` handshake with protocol
  version negotiation, `tools/list` dynamic discovery, `tools/call` with schema
  validation, tool errors as data (`isError`) rather than crashes. The client
  spawns a real subprocess and speaks the wire protocol — no mocks.
- **Dynamic tool discovery is the whole point** — the agent never hardcodes tool
  knowledge; it reads the server's schema catalog at runtime. New capabilities
  appear without client changes — the integration problem MCP exists to solve.
- **Memory is two systems, not one** — episodic memory (what happened, in order)
  and semantic memory (distilled facts with confidence, Ebbinghaus-style decay,
  and reinforcement on access). Stale facts are garbage-collected; unbounded
  memory growth is a production failure mode.
- **Context engineering, not prompt stuffing** — `ContextBuilder` assembles a
  token-budgeted window: pinned facts, recent turns verbatim, older history
  compacted. Assembly is observable (per-part token stats), because context
  quality — not model quality — is the 2026 bottleneck.
- **Platform composition** — the MCP server exposes tools built in three *other*
  projects (RAG platform, clinical tools, claims engine) with zero rewrites.

## Run

```
python projects/agent_platform/demo.py          # full agent + memory + streaming demo
python -m pytest projects/agent_platform -v     # includes real subprocess MCP tests
```

## Files

```
mcp.py           protocol, server, client — real JSON-RPC over stdio subprocess
memory.py        episodic log, semantic facts w/ decay+reinforcement, context compaction
tools_server.py  executable MCP server composing tools from other repo projects
agent.py         plan -> act -> synthesize loop, streaming, memory write-back
tests/           protocol semantics, stdio subprocess round-trips, memory, agent e2e
```
