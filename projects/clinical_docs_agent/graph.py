"""A minimal state-graph runtime for agent orchestration.

Conceptually mirrors LangGraph (nodes, edges, conditional routing, shared state)
but implemented in ~100 lines with zero dependencies — because understanding the
orchestration primitive matters more than importing it.

Key properties:
  - nodes are pure-ish functions over a shared typed state object
  - conditional edges route dynamically based on state (agent loops!)
  - step budget prevents runaway loops in production
  - full execution trace for observability/debugging
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Generic, TypeVar, Optional

StateT = TypeVar("StateT")
END = "__end__"

NodeFn = Callable[[StateT], None]
RouterFn = Callable[[StateT], str]


class GraphHalted(Exception):
    """Raised by a node to stop execution (e.g. human-in-the-loop rejection)."""


@dataclass
class TraceEntry:
    node: str
    detail: str = ""


class StateGraph(Generic[StateT]):
    def __init__(self, max_steps: int = 50):
        self._nodes: dict[str, NodeFn] = {}
        self._edges: dict[str, str] = {}
        self._routers: dict[str, RouterFn] = {}
        self._entry: Optional[str] = None
        self.max_steps = max_steps

    def add_node(self, name: str, fn: NodeFn) -> "StateGraph":
        self._nodes[name] = fn
        return self

    def add_edge(self, src: str, dst: str) -> "StateGraph":
        self._edges[src] = dst
        return self

    def add_conditional_edges(self, src: str, router: RouterFn) -> "StateGraph":
        self._routers[src] = router
        return self

    def set_entry(self, name: str) -> "StateGraph":
        self._entry = name
        return self

    def run(self, state: StateT, trace: Optional[list[TraceEntry]] = None) -> StateT:
        if not self._entry:
            raise ValueError("entry node not set")
        current = self._entry
        steps = 0
        while current != END:
            if steps >= self.max_steps:
                raise RuntimeError(
                    f"graph exceeded step budget ({self.max_steps}) — "
                    "probable agent loop; check routing logic"
                )
            if current not in self._nodes:
                raise KeyError(f"unknown node: {current!r}")
            steps += 1
            if trace is not None:
                trace.append(TraceEntry(node=current))
            try:
                self._nodes[current](state)
            except GraphHalted:
                if trace is not None:
                    trace.append(TraceEntry(node=current, detail="HALTED"))
                break
            if current in self._routers:
                nxt = self._routers[current](state)
            elif current in self._edges:
                nxt = self._edges[current]
            else:
                nxt = END
            if trace is not None and trace:
                trace[-1].detail = f"-> {nxt}"
            current = nxt
        return state
