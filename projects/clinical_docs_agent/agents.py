"""Agent node implementations.

Design notes:
  - Deterministic work (entity extraction, coding, interaction checks) is done by
    TOOLS, not the LLM — hallucination surface stays near zero for structured data.
  - The LLM is used only where language generation/judgment is genuinely needed:
    narrative drafting and critique.
  - The critic loop demonstrates agent self-correction with a hard revision budget.
"""
from __future__ import annotations

import json

from common.llm import LLM
from .state import EncounterState, PipelineStatus
from . import tools


def make_planner(llm: LLM):
    def planner(state: EncounterState) -> None:
        sections = ["chief_complaint", "history_of_present_illness", "vitals",
                    "assessment", "plan"]
        if state.entities.medications or "medication" in state.transcript.lower():
            sections.insert(3, "medications")
        state.plan = sections
        state.log(f"planner: planned {len(sections)} sections")
    return planner


def extractor(state: EncounterState) -> None:
    """Pure tool-use node — no LLM. Demonstrates agents calling deterministic tools."""
    text = state.transcript
    e = state.entities
    e.symptoms = tools.find_symptoms(text)
    e.conditions = tools.find_conditions(text)
    e.medications = tools.find_medications(text)
    e.allergies = tools.find_allergies(text)
    e.vitals = tools.extract_vitals(text)
    for cond in e.conditions:
        hit = tools.lookup_icd10(cond)
        if hit:
            e.icd10_codes[cond] = hit[0]
    e.drug_alerts = tools.check_drug_interactions(e.medications)
    state.log(
        f"extractor: {len(e.symptoms)} symptoms, {len(e.conditions)} conditions, "
        f"{len(e.medications)} meds, {len(e.icd10_codes)} icd10 codes, "
        f"{len(e.drug_alerts)} drug alerts"
    )


def make_drafter(llm: LLM):
    def drafter(state: EncounterState) -> None:
        e = state.entities
        prompt = (
            "Draft a clinical encounter note. Use ONLY the structured facts below — "
            "do not invent findings. Sections required: "
            + ", ".join(state.plan)
            + "\n\nSTRUCTURED FACTS (JSON):\n"
            + json.dumps({
                "symptoms": e.symptoms,
                "conditions": e.conditions,
                "icd10_codes": e.icd10_codes,
                "medications": e.medications,
                "allergies": e.allergies,
                "vitals": e.vitals,
                "drug_alerts": e.drug_alerts,
            }, indent=2)
            + "\n\nTRANSCRIPT:\n" + state.transcript
        )
        if state.critique:
            prompt += "\n\nPREVIOUS CRITIQUE — fix every issue:\n" + "\n".join(
                f"- {c}" for c in state.critique)
        resp = llm.complete(prompt, system="You are a clinical documentation assistant. "
                                          "Never fabricate findings. Cite ICD-10 codes exactly as given.")
        state.draft = resp.text
        state.revision += 1
        state.log(f"drafter: produced draft revision {state.revision}")
    return drafter


def make_critic(llm: LLM):
    def critic(state: EncounterState) -> None:
        # Deterministic checks first — cheap, reliable, no tokens spent.
        issues = []
        e = state.entities
        draft_lower = state.draft.lower()
        for cond, code in e.icd10_codes.items():
            if code not in state.draft:
                issues.append(f"missing ICD-10 code {code} for {cond}")
        for alert in e.drug_alerts:
            if "bleeding risk" in alert and "bleeding" not in draft_lower:
                issues.append("drug interaction alert not surfaced in note")
        if e.allergies and "allerg" not in draft_lower:
            issues.append("allergies section missing")
        if not e.icd10_codes and not e.conditions:
            issues.append("no assessment content — documentation incomplete")

        # LLM critique as a second pass for language-level issues.
        if not issues:
            resp = llm.complete(
                "Review this clinical note for internal contradictions or missing "
                "standard sections. Reply with one issue per line, or exactly 'OK' "
                "if acceptable.\n\nNOTE:\n" + state.draft,
                system="You are a clinical documentation quality reviewer.",
            )
            if resp.text.strip() != "OK":
                issues.extend(l.strip("- ") for l in resp.text.strip().splitlines() if l.strip())

        state.critique = issues
        state.log(f"critic: {len(issues)} open issue(s) on revision {state.revision}")
    return critic


def route_after_critique(state: EncounterState) -> str:
    """The agentic loop: re-draft if the critic has issues and budget remains."""
    if state.critique and state.revision < state.max_revisions:
        return "drafter"
    return "safety_check"


def safety_check(state: EncounterState) -> None:
    """Hard guardrail node — blocks the note regardless of what the LLM wrote."""
    if state.entities.drug_alerts:
        uncovered = [a for a in state.entities.drug_alerts
                     if a.split(":")[1].strip().split()[0] not in state.draft.lower()
                     and "interaction" not in state.draft.lower()
                     and "alert" not in state.draft.lower()]
        if uncovered and "high risk" in " ".join(uncovered).lower():
            state.critique = ["SAFETY: high-risk drug interaction not documented"]
            state.status = PipelineStatus.FAILED
            state.log("safety_check: FAILED — high-risk interaction undocumented")
            return
    state.log("safety_check: passed")


def make_human_review(approve_fn):
    """Human-in-the-loop checkpoint. `approve_fn(state)` -> (approved: bool, note: str)."""
    def human_review(state: EncounterState) -> None:
        state.status = PipelineStatus.AWAITING_REVIEW
        approved, note = approve_fn(state)
        if approved:
            state.status = PipelineStatus.APPROVED
            state.final_note = state.draft
            state.log("human_review: approved")
        else:
            state.status = PipelineStatus.REJECTED
            state.log(f"human_review: rejected — {note}")
            from .graph import GraphHalted
            raise GraphHalted()
    return human_review


def finalize(state: EncounterState) -> None:
    if state.status == PipelineStatus.APPROVED:
        state.final_note = state.draft
    state.log("finalize: pipeline complete")
