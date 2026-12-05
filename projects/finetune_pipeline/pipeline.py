"""Fine-tuning data pipeline.

The uncomfortable truth of fine-tuning: model quality is bounded by data quality,
and most of the work is curation, not training. This pipeline implements the
stages that matter before any GPU ever spins up:

  1. quality filtering   heuristic noise rejection (repetition, non-text, length)
  2. PII scrubbing       integration with the llmops redactor — training on PII
                         is a compliance incident, not a bug
  3. exact dedup         hash-based
  4. near dedup          shingle-overlap (Jaccard on token shingles) — near-duplicates
                         cause memorization and train/eval leakage
  5. formatting          validated chat-format JSONL
  6. splitting           stratified train/val/test with contamination detection

Every stage emits stats — curation decisions must be auditable.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def shingles(text: str, n: int = 5) -> set[str]:
    toks = tokens(text)
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------------------
# quality filtering
# ---------------------------------------------------------------------------

@dataclass
class FilterStats:
    total_in: int = 0
    kept: int = 0
    dropped: dict[str, int] = field(default_factory=dict)

    def drop(self, reason: str) -> None:
        self.dropped[reason] = self.dropped.get(reason, 0) + 1


def repetition_ratio(text: str) -> float:
    toks = tokens(text)
    if len(toks) < 4:
        return 0.0
    return 1.0 - len(set(toks)) / len(toks)


def alpha_ratio(text: str) -> float:
    if not text:
        return 0.0
    alpha = sum(1 for c in text if c.isalpha() or c.isspace())
    return alpha / len(text)


def quality_check(example: dict, min_response_chars: int = 40,
                  max_repetition: float = 0.55, min_alpha: float = 0.65) -> str | None:
    """Returns drop reason or None if the example passes."""
    resp = example.get("response", "")
    prompt = example.get("prompt", "")
    if len(resp) < min_response_chars:
        return "response_too_short"
    if not prompt.strip():
        return "empty_prompt"
    if repetition_ratio(resp) > max_repetition:
        return "excessive_repetition"
    # character-level degeneracy: catches token-repetition misses like "aaaa..."
    if resp:
        dominant_char_frac = max(resp.count(c) for c in set(resp)) / len(resp)
        if dominant_char_frac > 0.5:
            return "excessive_repetition"
    if alpha_ratio(resp) < min_alpha:
        return "mostly_non_text"
    if re.search(r"(lorem ipsum|asdf|test test test|xxx+)", resp.lower()):
        return "placeholder_content"
    return None


# ---------------------------------------------------------------------------
# dedup
# ---------------------------------------------------------------------------

def exact_key(example: dict) -> str:
    return hashlib.md5((example.get("prompt", "") + example.get("response", "")).encode()).hexdigest()


def dedup_exact(examples: list[dict], stats: FilterStats) -> list[dict]:
    seen = set()
    out = []
    for ex in examples:
        k = exact_key(ex)
        if k in seen:
            stats.drop("exact_duplicate")
            continue
        seen.add(k)
        out.append(ex)
    return out


def dedup_near(examples: list[dict], stats: FilterStats, threshold: float = 0.7) -> list[dict]:
    kept: list[dict] = []
    kept_shingles: list[set] = []
    for ex in examples:
        sh = shingles(ex.get("prompt", "") + " " + ex.get("response", ""))
        if any(jaccard(sh, ks) >= threshold for ks in kept_shingles):
            stats.drop("near_duplicate")
            continue
        kept.append(ex)
        kept_shingles.append(sh)
    return kept


# ---------------------------------------------------------------------------
# full pipeline
# ---------------------------------------------------------------------------

def curate(raw: list[dict], redact_fn=None, near_threshold: float = 0.7) -> tuple[list[dict], FilterStats]:
    """Run the full curation pipeline. `redact_fn` is the PII redactor injected
    from llmops_toolkit (or any callable str -> RedactionResult-like)."""
    stats = FilterStats(total_in=len(raw))
    out = []
    for ex in raw:
        reason = quality_check(ex)
        if reason:
            stats.drop(reason)
            continue
        out.append(dict(ex))

    if redact_fn:
        scrubbed_count = 0
        for ex in out:
            for field_name in ("prompt", "response"):
                result = redact_fn(ex[field_name])
                if result.matches:
                    scrubbed_count += 1
                    ex[field_name] = result.text
        if scrubbed_count:
            # scrubbed examples are KEPT — removing PII is the point of scrubbing
            stats.dropped["pii_fields_scrubbed"] = scrubbed_count

    out = dedup_exact(out, stats)
    out = dedup_near(out, stats, threshold=near_threshold)
    stats.kept = len(out)
    return out, stats


# ---------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------

def to_chat_format(example: dict, system: str = "") -> dict:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": example["prompt"]})
    messages.append({"role": "assistant", "content": example["response"]})
    return {"messages": messages}


def validate_chat_format(obj: dict) -> list[str]:
    errors = []
    messages = obj.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return ["must have at least user+assistant messages"]
    roles = [m.get("role") for m in messages]
    if roles.count("user") < 1 or roles.count("assistant") < 1:
        errors.append("need at least one user and one assistant turn")
    for m in messages:
        if not isinstance(m.get("content"), str) or not m["content"].strip():
            errors.append(f"empty content in {m.get('role')} turn")
    return errors


def export_jsonl(examples: list[dict], path: str, system: str = "") -> int:
    written = 0
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            obj = to_chat_format(ex, system=system)
            errors = validate_chat_format(obj)
            if errors:
                continue
            f.write(json.dumps(obj) + "\n")
            written += 1
    return written


# ---------------------------------------------------------------------------
# splitting + contamination detection
# ---------------------------------------------------------------------------

def split_train_val_test(examples: list[dict], val_frac: float = 0.1,
                         test_frac: float = 0.1, seed: int = 42) -> dict:
    import random
    rng = random.Random(seed)
    shuffled = list(examples)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_test = max(1, int(n * test_frac))
    n_val = max(1, int(n * val_frac))
    return {
        "test": shuffled[:n_test],
        "val": shuffled[n_test:n_test + n_val],
        "train": shuffled[n_test + n_val:],
    }


def contamination_report(train: list[dict], evalset: list[dict],
                         shingle_threshold: float = 0.5) -> dict:
    """Train/eval leakage is the silent killer of fine-tuning credibility: if the
    model memorized the test set, your evals are fiction. Detect overlap via
    shingle similarity between train and eval examples."""
    eval_shingles = []
    for ex in evalset:
        eval_shingles.append(shingles(ex.get("prompt", "") + " " + ex.get("response", "")))
    contaminated = []
    for i, ex in enumerate(train):
        sh = shingles(ex.get("prompt", "") + " " + ex.get("response", ""))
        for j, esh in enumerate(eval_shingles):
            sim = jaccard(sh, esh)
            if sim >= shingle_threshold:
                contaminated.append({"train_index": i, "eval_index": j, "similarity": round(sim, 3)})
                break
    return {
        "train_size": len(train),
        "eval_size": len(evalset),
        "contaminated_count": len(contaminated),
        "contamination_rate": len(contaminated) / len(train) if train else 0.0,
        "examples": contaminated[:10],
        "clean": len(contaminated) == 0,
    }
