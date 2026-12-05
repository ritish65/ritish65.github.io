"""Pipeline assembly: wires agents into the state graph with routing.

Graph topology:

    planner -> extractor -> drafter -> critic --(issues & budget)--> drafter   [loop]
                                      critic --(clean / exhausted)--> safety_check
                                      safety_check -> human_review -> finalize
"""
from __future__ import annotations

from typing import Callable, Optional

from common.llm import LLM, get_llm, RuleBasedLLM
from .graph import StateGraph, TraceEntry
from .state import EncounterState
from . import agents


def register_mock_handlers(llm: RuleBasedLLM) -> None:
    """Script the offline mock so the whole pipeline runs deterministically."""
    import json as _json

    def draft_handler(match, prompt):
        facts = _json.loads(prompt.split("STRUCTURED FACTS (JSON):")[1].split("TRANSCRIPT:")[0])
        sections = prompt.split("Sections required:")[1].split("STRUCTURED FACTS")[0].strip()
        lines = ["CLINICAL ENCOUNTER NOTE", "=" * 40, ""]
        if facts["symptoms"]:
            lines.append("CHIEF COMPLAINT / HPI:")
            lines.append("Patient presents with " + ", ".join(facts["symptoms"]) + ".")
            lines.append("")
        if facts["vitals"]:
            lines.append("VITALS:")
            for k, v in facts["vitals"].items():
                lines.append(f"  - {k}: {v}")
            lines.append("")
        if facts["medications"]:
            lines.append("MEDICATIONS: " + ", ".join(facts["medications"]))
            lines.append("")
        lines.append("ALLERGIES: " + (", ".join(facts["allergies"]) if facts["allergies"] else "NKDA"))
        lines.append("")
        if facts["icd10_codes"]:
            lines.append("ASSESSMENT:")
            for cond, code in facts["icd10_codes"].items():
                lines.append(f"  - {cond} [{code}]")
            lines.append("")
        for alert in facts["drug_alerts"]:
            lines.append("DRUG INTERACTION ALERT: " + alert)
        if facts["drug_alerts"]:
            lines.append("")
        lines.append("PLAN: Continue current management; follow up as needed.")
        return "\n".join(lines)

    llm.register(r"Draft a clinical encounter note", draft_handler)
    llm.register(r"Review this clinical note", lambda m, p: "OK")


def build_graph(llm: LLM, approve_fn: Callable) -> StateGraph[EncounterState]:
    if isinstance(llm, RuleBasedLLM) and not llm.handlers:
        register_mock_handlers(llm)

    g: StateGraph[EncounterState] = StateGraph(max_steps=30)
    g.add_node("planner", agents.make_planner(llm))
    g.add_node("extractor", agents.extractor)
    g.add_node("drafter", agents.make_drafter(llm))
    g.add_node("critic", agents.make_critic(llm))
    g.add_node("safety_check", agents.safety_check)
    g.add_node("human_review", agents.make_human_review(approve_fn))
    g.add_node("finalize", agents.finalize)

    g.set_entry("planner")
    g.add_edge("planner", "extractor")
    g.add_edge("extractor", "drafter")
    g.add_edge("drafter", "critic")
    g.add_conditional_edges("critic", agents.route_after_critique)
    g.add_edge("safety_check", "human_review")
    g.add_edge("human_review", "finalize")
    return g


def run_pipeline(transcript: str, approve_fn: Optional[Callable] = None,
                 llm: Optional[LLM] = None, patient_id: str = "UNKNOWN"):
    """Run the full pipeline. Returns (state, trace)."""
    llm = llm or get_llm()
    approve_fn = approve_fn or (lambda state: (True, "auto-approved"))
    graph = build_graph(llm, approve_fn)
    state = EncounterState(transcript=transcript, patient_id=patient_id)
    trace: list[TraceEntry] = []
    graph.run(state, trace=trace)
    return state, trace
