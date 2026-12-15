"""Versioned prompt files, loaded by name and version.

Why files and versions: a prompt change changes behaviour, so it must be reviewable
in a diff and traceable in every response (AgentResponse.prompt_version). A new
version is a new file (intent.v2.md); old versions stay for comparison.
"""

from __future__ import annotations

from agent.config import REPO_ROOT

PROMPTS_DIR = REPO_ROOT / "prompts"


def load_prompt(name: str, version: str) -> str:
    path = PROMPTS_DIR / f"{name}.{version}.md"
    return path.read_text(encoding="utf-8")
