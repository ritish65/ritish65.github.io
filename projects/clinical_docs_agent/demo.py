"""Demo: run the agentic documentation pipeline on a sample encounter.

    python projects/clinical_docs_agent/demo.py            # auto-approve
    python projects/clinical_docs_agent/demo.py --review   # interactive human review
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from clinical_docs_agent.pipeline import run_pipeline
from clinical_docs_agent.state import PipelineStatus


def main():
    interactive = "--review" in sys.argv
    path = os.path.join(os.path.dirname(__file__), "data", "sample_encounter.txt")
    with open(path) as f:
        transcript = f.read()

    def reviewer(state):
        if not interactive:
            return True, "auto-approved"
        print("\n" + "=" * 60 + "\nDRAFT FOR REVIEW\n" + "=" * 60)
        print(state.draft)
        answer = input("\nApprove this note? [y/N] ").strip().lower()
        return answer == "y", "interactive review"

    state, trace = run_pipeline(transcript, approve_fn=reviewer, patient_id="P-10492")

    print("EXECUTION TRACE")
    print("-" * 50)
    for entry in trace:
        suffix = f"  {entry.detail}" if entry.detail else ""
        print(f"  [{entry.node}]{suffix}")

    print("\nEXTRACTED ENTITIES (deterministic tools, zero hallucination)")
    print("-" * 50)
    e = state.entities
    print(f"  symptoms:    {e.symptoms}")
    print(f"  conditions:  {e.conditions}")
    print(f"  icd10:       {e.icd10_codes}")
    print(f"  medications: {e.medications}")
    print(f"  allergies:   {e.allergies}")
    print(f"  vitals:      {e.vitals}")
    print(f"  drug alerts: {e.drug_alerts}")

    print("\nAUDIT LOG")
    print("-" * 50)
    for line in state.audit_log:
        print(f"  {line}")

    print(f"\nSTATUS: {state.status.value}  (revisions: {state.revision})")
    if state.status == PipelineStatus.APPROVED:
        print("\nFINAL NOTE")
        print("=" * 60)
        print(state.final_note)


if __name__ == "__main__":
    main()
