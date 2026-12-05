"""Structured-output validation for LLM responses.

LLMs are unreliable at conforming to schemas under temperature, prompt drift,
or model upgrades. Validate every structured response at the trust boundary —
never parse-and-pray. Minimal dependency-free JSON-schema-ish validator covering
the types that matter in practice: required fields, types, enums, ranges, arrays.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)


def validate(data, schema: dict, path: str = "$") -> ValidationResult:
    errors: list[str] = []

    def check(value, spec, loc):
        expected = spec.get("type")
        if expected:
            py_type = TYPE_MAP.get(expected)
            if py_type and not isinstance(value, py_type):
                errors.append(f"{loc}: expected {expected}, got {type(value).__name__}")
                return  # further checks meaningless on wrong type
            if expected == "integer" and isinstance(value, bool):
                errors.append(f"{loc}: expected integer, got boolean")
                return

        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"{loc}: {value!r} not in enum {spec['enum']}")
        if "minimum" in spec and isinstance(value, (int, float)) and value < spec["minimum"]:
            errors.append(f"{loc}: {value} < minimum {spec['minimum']}")
        if "maximum" in spec and isinstance(value, (int, float)) and value > spec["maximum"]:
            errors.append(f"{loc}: {value} > maximum {spec['maximum']}")
        if "pattern" in spec and isinstance(value, str) and not re.match(spec["pattern"], value):
            errors.append(f"{loc}: {value!r} does not match pattern {spec['pattern']}")
        if "minLength" in spec and isinstance(value, str) and len(value) < spec["minLength"]:
            errors.append(f"{loc}: shorter than minLength {spec['minLength']}")
        if "minItems" in spec and isinstance(value, list) and len(value) < spec["minItems"]:
            errors.append(f"{loc}: fewer than minItems {spec['minItems']}")

        if isinstance(value, dict):
            for req in spec.get("required", []):
                if req not in value:
                    errors.append(f"{loc}.{req}: required field missing")
            for key, subspec in spec.get("properties", {}).items():
                if key in value:
                    check(value[key], subspec, f"{loc}.{key}")
        if isinstance(value, list) and "items" in spec:
            for i, item in enumerate(value):
                check(item, spec["items"], f"{loc}[{i}]")

    check(data, schema, path)
    return ValidationResult(valid=not errors, errors=errors)


def parse_and_validate(text: str, schema: dict) -> tuple[object, ValidationResult]:
    """Extract JSON (tolerant of markdown fences/prose) and validate it."""
    candidate = text.strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", candidate, re.DOTALL)
    if fence:
        candidate = fence.group(1).strip()
    else:
        # grab the outermost JSON object/array if the model wrapped it in prose
        m = re.search(r"[\[{].*[\]}]", candidate, re.DOTALL)
        if m:
            candidate = m.group(0)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as e:
        return None, ValidationResult(valid=False, errors=[f"invalid JSON: {e}"])
    return data, validate(data, schema)
