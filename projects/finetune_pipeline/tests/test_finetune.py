import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest

from finetune_pipeline.pipeline import (
    curate, quality_check, dedup_exact, dedup_near, shingles, jaccard,
    split_train_val_test, contamination_report, to_chat_format,
    validate_chat_format, FilterStats, repetition_ratio,
)
from finetune_pipeline.compare import compare_models
from llmops_toolkit.pii import redact
from common.llm import ScriptedLLM

GOOD = {"prompt": "Summarize this encounter note briefly.",
        "response": "Patient with hypertension, well controlled on current therapy. Continue monitoring."}
DATA = os.path.join(os.path.dirname(__file__), "..", "data", "raw_samples.jsonl")


def load_raw():
    with open(DATA) as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------- quality ----------

def test_quality_rejects_short():
    assert quality_check({"prompt": "x", "response": "short"}) == "response_too_short"


def test_quality_rejects_repetitive():
    assert repetition_ratio("a a a a a a a a") > 0.8
    assert quality_check({"prompt": "ok question here", "response": "same same same same same same same same same same same"}) == "excessive_repetition"


def test_quality_accepts_good():
    assert quality_check(GOOD) is None


# ---------- dedup ----------

def test_exact_dedup():
    stats = FilterStats()
    out = dedup_exact([dict(GOOD), dict(GOOD), dict(GOOD, prompt="different")], stats)
    assert len(out) == 2
    assert stats.dropped["exact_duplicate"] == 1


def test_near_dedup_catches_paraphrase():
    stats = FilterStats()
    a = dict(GOOD)
    b = dict(GOOD, response="Patient with hypertension, well controlled on current therapy. Continue monitoring closely.")
    out = dedup_near([a, b], stats, threshold=0.5)
    assert len(out) == 1


def test_near_dedup_keeps_distinct():
    stats = FilterStats()
    other = {"prompt": "What is the capital of France?",
             "response": "Paris is the capital and most populous city of France."}
    out = dedup_near([dict(GOOD), other], stats)
    assert len(out) == 2


# ---------- full curation with PII ----------

def test_curate_pipeline_end_to_end():
    raw = load_raw()
    curated, stats = curate(raw, redact_fn=redact)
    # junk removed
    assert stats.dropped.get("response_too_short", 0) >= 1   # "test"/"test"
    assert stats.dropped.get("excessive_repetition", 0) >= 1  # "aaaa..."
    # duplicates removed
    assert stats.dropped.get("exact_duplicate", 0) >= 1
    # PII scrubbed not dropped
    assert stats.dropped.get("pii_fields_scrubbed", 0) >= 1
    ssn_kept = [e for e in curated if "[SSN" in e["prompt"] or "[SSN" in e["response"]]
    assert ssn_kept, "scrubbed example should survive curation"
    assert all("078-05-1120" not in e["prompt"] + e["response"] for e in curated)


# ---------- format ----------

def test_chat_format_roundtrip():
    obj = to_chat_format(GOOD, system="sys")
    assert obj["messages"][0]["role"] == "system"
    assert obj["messages"][1]["role"] == "user"
    assert obj["messages"][2]["role"] == "assistant"
    assert validate_chat_format(obj) == []


def test_validate_chat_catches_empty():
    bad = {"messages": [{"role": "user", "content": ""}]}
    assert validate_chat_format(bad)


# ---------- split + contamination ----------

def test_split_partitions_all():
    examples = [dict(GOOD, prompt=f"unique prompt {i}") for i in range(20)]
    splits = split_train_val_test(examples)
    total = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
    assert total == 20
    assert not set(id(e) for e in splits["train"]) & set(id(e) for e in splits["test"])


def test_contamination_detects_leakage():
    train = [dict(GOOD)]
    evalset = [dict(GOOD)]  # literally the same example — worst-case leakage
    report = contamination_report(train, evalset)
    assert not report["clean"]
    assert report["contaminated_count"] == 1


def test_contamination_clean_when_disjoint():
    train = [dict(GOOD)]
    evalset = [{"prompt": "unrelated query about physics",
                "response": "Entropy always increases in a closed system over time."}]
    report = contamination_report(train, evalset)
    assert report["clean"]


# ---------- model comparison ----------

def test_compare_detects_improvement_and_regression():
    base = ScriptedLLM(["bad output", "good metformin answer", "good answer three"])
    tuned = ScriptedLLM(["good metformin answer", "bad output", "good answer three"])
    cases = [
        {"name": "improved_case", "prompt": "p1", "input": {"x": "1"}, "expect": {"contains": ["metformin"]}},
        {"name": "regressed_case", "prompt": "p2", "input": {"x": "2"}, "expect": {"contains": ["metformin"]}},
        {"name": "stable_case", "prompt": "p3", "input": {"x": "3"}, "expect": {"contains": ["good"]}},
    ]
    report = compare_models(base, tuned, cases)
    assert "improved_case" in report.improved_cases
    assert "regressed_case" in report.regressed_cases
    assert report.base_pass == report.tuned_pass  # wash overall — per-case view is what matters


def test_shingles_and_jaccard():
    a = shingles("the quick brown fox jumps over")
    b = shingles("the quick brown fox jumps over")
    assert jaccard(a, b) == 1.0
    c = shingles("completely different content entirely")
    assert jaccard(a, c) == 0.0
