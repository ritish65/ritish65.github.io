"""Model Context Protocol (MCP) — server and client implementation.

MCP is the open standard (Anthropic, late 2024; industry-wide adoption through
2025-2026) for connecting agents to tools/data sources. Transport here is the
real one: newline-delimited JSON-RPC 2.0 over stdio, the same framing Claude
Desktop and other MCP hosts use for local servers.

Implementing the protocol rather than pip-installing it demonstrates the part
interviewers care about: lifecycle handshake, dynamic tool discovery, schema-driven
tool invocation, and error semantics — the reasons MCP beat bespoke integrations.

Spec surface implemented (the core of the 2025-06 spec):
  initialize / initialized   capability handshake + protocol version negotiation
  tools/list                 dynamic tool discovery with JSON-Schema inputs
  tools/call                 schema-validated invocation, structured errors
  ping                       liveness
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from dataclasses import dataclass, field

PROTOCOL_VERSION = "2025-06-18"


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 framing
# ---------------------------------------------------------------------------

def make_request(method: str, params: dict | None, req_id: int) -> str:
    return json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method,
                       "params": params or {}}) + "\n"


def make_response(req_id, result=None, error=None) -> str:
    msg = {"jsonrpc": "2.0", "id": req_id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    return json.dumps(msg) + "\n"


def make_notification(method: str, params: dict | None = None) -> str:
    return json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}}) + "\n"


class McpError:
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602
    INTERNAL_ERROR = -32603
    TOOL_NOT_FOUND = -32001
    TOOL_EXECUTION_ERROR = -32002


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: object  # callable(**kwargs) -> str

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description,
                "inputSchema": self.input_schema}


class McpServer:
    """Stdio MCP server. Tools register once; any MCP host can then discover
    and invoke them without custom integration code — that's the entire point."""

    def __init__(self, name: str, version: str = "1.0.0"):
        self.name = name
        self.version = version
        self.tools: dict[str, Tool] = {}
        self._initialized = False

    def tool(self, name: str, description: str, input_schema: dict):
        """Decorator registering a tool."""
        def wrap(fn):
            self.tools[name] = Tool(name, description, input_schema, fn)
            return fn
        return wrap

    # ---- message handling ----

    def handle(self, msg: dict) -> str | None:
        method = msg.get("method", "")
        req_id = msg.get("id")
        params = msg.get("params", {})

        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": self.name, "version": self.version},
            }
            return make_response(req_id, result=result)

        if method == "notifications/initialized":
            self._initialized = True
            return None  # notifications never get responses

        if method == "ping":
            return make_response(req_id, result={})

        if method == "tools/list":
            return make_response(req_id, result={
                "tools": [t.spec() for t in self.tools.values()]})

        if method == "tools/call":
            return self._handle_tool_call(req_id, params)

        if req_id is not None:
            return make_response(req_id, error={
                "code": McpError.METHOD_NOT_FOUND,
                "message": f"method not supported: {method}"})
        return None

    def _handle_tool_call(self, req_id, params: dict) -> str:
        name = params.get("name", "")
        arguments = params.get("arguments", {})
        tool = self.tools.get(name)
        if not tool:
            return make_response(req_id, error={
                "code": McpError.TOOL_NOT_FOUND,
                "message": f"unknown tool: {name}"})
        # schema validation at the trust boundary — never parse-and-pray
        required = tool.input_schema.get("required", [])
        missing = [r for r in required if r not in arguments]
        if missing:
            return make_response(req_id, error={
                "code": McpError.INVALID_PARAMS,
                "message": f"missing required arguments: {missing}"})
        try:
            output = tool.handler(**arguments)
            return make_response(req_id, result={
                "content": [{"type": "text", "text": str(output)}],
                "isError": False})
        except Exception as e:  # tool errors are data, not crashes
            return make_response(req_id, result={
                "content": [{"type": "text", "text": f"tool error: {e}"}],
                "isError": True})

    # ---- stdio transport ----

    def serve_stdio(self, stdin=None, stdout=None) -> None:
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            response = self.handle(msg)
            if response:
                stdout.write(response)
                stdout.flush()


# ---------------------------------------------------------------------------
# Client — spawns a server subprocess and speaks the protocol
# ---------------------------------------------------------------------------

class McpClient:
    def __init__(self, server_command: list[str]):
        self.proc = subprocess.Popen(
            server_command,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1,
        )
        self._next_id = 1
        self._lock = threading.Lock()
        self.server_info: dict = {}
        self._initialize()

    def _send(self, payload: str) -> None:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()

    def _read_response(self, expect_id: int) -> dict:
        assert self.proc.stdout
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise ConnectionError("MCP server closed the connection")
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") == expect_id:
                return msg
            # ignore interleaved notifications in this minimal client

    def _rpc(self, method: str, params: dict | None = None) -> dict:
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            self._send(make_request(method, params, req_id))
            resp = self._read_response(req_id)
        if "error" in resp:
            raise RuntimeError(f"MCP error {resp['error']['code']}: {resp['error']['message']}")
        return resp.get("result", {})

    def _initialize(self) -> None:
        result = self._rpc("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "agent-platform-client", "version": "1.0.0"},
        })
        self.server_info = result.get("serverInfo", {})
        if result.get("protocolVersion") != PROTOCOL_VERSION:
            raise RuntimeError(f"protocol version mismatch: {result.get('protocolVersion')}")
        self._send(make_notification("notifications/initialized"))

    def list_tools(self) -> list[dict]:
        """Dynamic discovery — the client learns what the server can do at runtime."""
        return self._rpc("tools/list")["tools"]

    def call_tool(self, name: str, arguments: dict) -> tuple[str, bool]:
        """Returns (text, is_error)."""
        result = self._rpc("tools/call", {"name": name, "arguments": arguments})
        content = result.get("content", [{}])
        return content[0].get("text", ""), result.get("isError", False)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
