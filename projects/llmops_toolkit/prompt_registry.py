"""Versioned prompt registry.

Prompts are code. They need versioning, immutability, and reproducible rendering
just like any production artifact. Format — one file per version:

    prompts/<name>/<version>.txt        e.g. prompts/summarize/v1.txt

File format: optional `---` frontmatter (key: value lines), then the template.
Templates use {variable} substitution with strict checking: rendering fails if a
variable is missing or extra — silent template bugs are how regressions ship.
"""
from __future__ import annotations

import hashlib
import os
import re
import string
from dataclasses import dataclass


@dataclass(frozen=True)
class PromptVersion:
    name: str
    version: str
    template: str
    metadata: dict
    sha256: str

    def render(self, **variables) -> str:
        fields = {f for _, f, _, _ in string.Formatter().parse(self.template) if f}
        missing = fields - set(variables)
        extra = set(variables) - fields
        if missing:
            raise KeyError(f"missing template variables: {sorted(missing)}")
        if extra:
            raise KeyError(f"unexpected template variables: {sorted(extra)}")
        return self.template.format(**variables)


class PromptRegistry:
    def __init__(self, prompts_dir: str):
        self.dir = prompts_dir
        self._cache: dict[tuple[str, str], PromptVersion] = {}

    def load(self, name: str, version: str = "latest") -> PromptVersion:
        if version == "latest":
            version = self.latest_version(name)
        key = (name, version)
        if key in self._cache:
            return self._cache[key]
        path = os.path.join(self.dir, name, f"{version}.txt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"prompt not found: {path}")
        with open(path, encoding="utf-8") as f:
            raw = f.read()
        metadata, template = self._parse(raw)
        pv = PromptVersion(
            name=name,
            version=version,
            template=template,
            metadata=metadata,
            sha256=hashlib.sha256(template.encode()).hexdigest()[:12],
        )
        self._cache[key] = pv
        return pv

    def latest_version(self, name: str) -> str:
        subdir = os.path.join(self.dir, name)
        if not os.path.isdir(subdir):
            raise FileNotFoundError(f"prompt family not found: {subdir}")
        versions = [f[:-4] for f in os.listdir(subdir) if f.endswith(".txt")]
        if not versions:
            raise FileNotFoundError(f"no versions in {subdir}")

        def sort_key(v: str):
            m = re.match(r"v(\d+)(?:\.(\d+))?", v)
            return (int(m.group(1)), int(m.group(2) or 0)) if m else (0, 0)

        return sorted(versions, key=sort_key)[-1]

    def list_versions(self, name: str) -> list[str]:
        subdir = os.path.join(self.dir, name)
        return sorted(f[:-4] for f in os.listdir(subdir) if f.endswith(".txt"))

    @staticmethod
    def _parse(raw: str) -> tuple[dict, str]:
        metadata: dict[str, str] = {}
        body = raw
        if raw.startswith("---"):
            end = raw.index("---", 3)
            for line in raw[3:end].strip().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    metadata[k.strip()] = v.strip()
            body = raw[end + 3:].lstrip("\n")
        return metadata, body
