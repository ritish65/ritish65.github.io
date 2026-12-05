import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from clinical_docs_agent.graph import StateGraph, END, GraphHalted
from clinical_docs_agent.pipeline import run_pipeline, build_graph
from clinical_docs_agent.state import EncounterState, PipelineStatus
from clinical_docs_agent import tools
from common.llm import RuleBasedLLM

TRANSCRIPT = (
    "Patient presents with fever, cough, and fatigue. Denies chest pain. "
    "History of type 2 diabetes and hypertension. Medications: metformin, lisinopril. "
    "Allergies: penicillin. Vitals: BP 130/85, HR 72 bpm, temp 100.4 F, SpO2 97%."
)


# ---------- state graph runtime ----------

def test_graph_executes_in_order():
    order = []
    g = StateGraph()
    for name in ["a", "b", "c"]:
        g.add_node(name, lambda s, n=name: order.append(n))
    g.set_entry("a")
    g.add_edge("a", "b").add_edge("b", "c")
    g.run(object())
    assert order == ["a", "b", "c"]


def test_graph_conditional_loop():
    state = {"count": 0}
    g = StateGraph()

    def inc(s):
        s["count"] += 1

    g.add_node("inc", inc)
    g.set_entry("inc")
    g.add_conditional_edges("inc", lambda s: "inc" if s["count"] < 3 else END)
    g.run(state)
    assert state["count"] == 3


def test_graph_step_budget_prevents_runaway():
    g = StateGraph(max_steps=5)
    g.add_node("spin", lambda s: None)
    g.set_entry("spin")
    g.add_conditional_edges("spin", lambda s: "spin")
    try:
        g.run(object())
        assert False, "should have raised"
    except RuntimeError as e:
        assert "step budget" in str(e)


def test_graph_halt_stops_execution():
    order = []

    def halter(s):
        order.append("halt")
        raise GraphHalted()

    g = StateGraph()
    g.add_node("halter", halter)
    g.add_node("never", lambda s: order.append("never"))
    g.set_entry("halter")
    g.add_edge("halter", "never")
    g.run(object())
    assert order == ["halt"]


# ---------- deterministic tools ----------

def test_tool_extraction():
    e_conditions = tools.find_conditions(TRANSCRIPT)
    assert "type 2 diabetes" in e_conditions
    assert "hypertension" in e_conditions
    # negation: chest pain is denied, must not appear as a condition
    assert "chest pain" not in e_conditions


def test_symptom_negation_and_allergy_exclusion():
    text = ("Patient presents with fever and fatigue. Denies chest pain and reports "
            "no shortness of breath. Allergies: penicillin (rash).")
    symptoms = tools.find_symptoms(text)
    assert "fever" in symptoms
    assert "fatigue" in symptoms
    assert "chest pain" not in symptoms           # explicitly denied
    assert "shortness of breath" not in symptoms  # explicitly denied
    assert "rash" not in symptoms                 # allergy reaction, not a presenting symptom


def test_negation_window_stops_at_contrast():
    # "but" terminates the negation window — cough IS a real symptom here
    symptoms = tools.find_symptoms("No fever but reports cough and chills.")
    assert "fever" not in symptoms
    assert "cough" in symptoms


def test_icd10_lookup():
    code, _ = tools.lookup_icd10("hypertension")
    assert code == "I10"


def test_vital_extraction():
    vitals = tools.extract_vitals(TRANSCRIPT)
    assert vitals["blood_pressure"] == "130/85"
    assert vitals["heart_rate"] == "72"


def test_drug_interaction_detection():
    alerts = tools.check_drug_interactions(["warfarin", "ibuprofen"])
    assert len(alerts) == 1
    assert "bleeding" in alerts[0].lower()
    assert tools.check_drug_interactions(["metformin", "lisinopril"]) == []


# ---------- full pipeline ----------

def test_pipeline_end_to_end_approval():
    state, trace = run_pipeline(TRANSCRIPT)
    assert state.status == PipelineStatus.APPROVED
    assert state.final_note
    node_order = [t.node for t in trace if t.node != "finalize"]
    assert node_order[:4] == ["planner", "extractor", "drafter", "critic"]


def test_pipeline_extracts_and_codes():
    state, _ = run_pipeline(TRANSCRIPT)
    assert "I10" in state.entities.icd10_codes.values()   # hypertension
    assert "E11.9" in state.entities.icd10_codes.values()  # type 2 diabetes
    assert "penicillin" in state.entities.allergies


def test_pipeline_human_rejection_halts():
    state, trace = run_pipeline(TRANSCRIPT, approve_fn=lambda s: (False, "missing ROS"))
    assert state.status == PipelineStatus.REJECTED
    assert not state.final_note


def test_pipeline_critic_loop_redrafts():
    """Critic finding issues should trigger re-drafting within budget."""
    llm = RuleBasedLLM()

    # drafter produces a note missing everything on first pass
    calls = {"n": 0}

    def bad_then_good(m, p):
        calls["n"] += 1
        if calls["n"] == 1:
            return "Empty draft with no content."
        import json
        facts = json.loads(p.split("STRUCTURED FACTS (JSON):")[1].split("TRANSCRIPT:")[0])
        return "NOTE\n" + "\n".join(
            f"{c} [{code}]" for c, code in facts["icd10_codes"].items()
        ) + "\nALLERGIES: penicillin"

    llm.register(r"Draft a clinical encounter note", bad_then_good)
    state, trace = run_pipeline(TRANSCRIPT, llm=llm)
    assert state.revision >= 2  # critic forced at least one redraft
    drafter_runs = [t for t in trace if t.node == "drafter"]
    assert len(drafter_runs) >= 2
