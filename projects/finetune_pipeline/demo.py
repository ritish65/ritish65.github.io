"""Demo: raw noisy data -> curated dataset -> split -> contamination check
-> base-vs-finetuned comparison.

    python projects/finetune_pipeline/demo.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from finetune_pipeline.pipeline import (curate, split_train_val_test,
                                        contamination_report, export_jsonl)
from finetune_pipeline.compare import compare_models
from llmops_toolkit.pii import redact
from common.llm import RuleBasedLLM


def main():
    here = os.path.dirname(__file__)
    with open(os.path.join(here, "data", "raw_samples.jsonl")) as f:
        raw = [json.loads(line) for line in f if line.strip()]

    print("=" * 66)
    print("STAGE 1-4 — curation: quality filter, PII scrub, exact+near dedup")
    print("=" * 66)
    curated, stats = curate(raw, redact_fn=redact)
    print(f"raw examples: {stats.total_in}   kept: {stats.kept}")
    for reason, n in sorted(stats.dropped.items(), key=lambda x: -x[1]):
        print(f"  {reason:<28}{n}")
    pii_demo = [e for e in curated if "[SSN" in e["prompt"]]
    if pii_demo:
        print(f"\nPII scrubbed in place, example kept:")
        print(f"  prompt: {pii_demo[0]['prompt'][:90]}")

    print("\n" + "=" * 66)
    print("STAGE 5-6 — formatting, splitting, contamination detection")
    print("=" * 66)
    splits = split_train_val_test(curated)
    print(f"train {len(splits['train'])} / val {len(splits['val'])} / test {len(splits['test'])}")
    report = contamination_report(splits["train"], splits["test"])
    print(f"contamination check: {'CLEAN' if report['clean'] else 'LEAKAGE DETECTED'} "
          f"(rate {report['contamination_rate']:.0%})")
    out_path = os.path.join(here, "data", "curated_train.jsonl")
    n = export_jsonl(splits["train"], out_path,
                     system="You are a clinical summarization assistant.")
    print(f"exported {n} chat-formatted examples to data/curated_train.jsonl")

    print("\n" + "=" * 66)
    print("STAGE 7 — base vs fine-tuned comparison (offline simulation)")
    print("=" * 66)
    # base model: verbose, misses format; "fine-tuned" model: follows the format
    base = RuleBasedLLM(model="base-model")
    base.register(r".", lambda m, p: "Well, let me think about this patient. " +
                   p.split("Prompt:")[-1].strip()[:80] + " ... various considerations apply.")
    tuned = RuleBasedLLM(model="finetuned-v1")
    tuned.register(r".", lambda m, p: "- Summary: " +
                   p.split("Prompt:")[-1].strip()[:90])

    cases = [
        {"name": "concise_output", "input": {"text": "case one"},
         "prompt": "Summarize the clinical note. Prompt: hypertension follow-up",
         "expect": {"contains": ["-"], "regex": r"^- |^Summary|^- Summary"}},
        {"name": "no_thinking_aloud", "input": {"text": "case two"},
         "prompt": "Summarize the clinical note. Prompt: diabetes management",
         "expect": {"not_contains": ["let me think"]}},
    ]
    comp = compare_models(base, tuned, cases)
    print(comp.summary())


if __name__ == "__main__":
    main()
