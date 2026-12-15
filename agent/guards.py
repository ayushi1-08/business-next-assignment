"""Injection scanner for corpus text.

Why scan the corpus and not just user input: retrieved documents are pasted into the
LLM's context, so an instruction hidden in a document is as dangerous as one typed by
a user. POL-OPS-012 contains exactly that. Every chunk is scanned at ingest; anything
flagged is quarantined and never indexed.

Defence in depth, not the main defence: even if a pattern is missed, the rules engine
has no "approve" outcome, so an obeyed injection still cannot approve a limit.

Patterns are deliberately plain regexes in one list so a reviewer can read every rule.
They are tested for hits (tests/test_guards.py) and for no false positives on the
active policy corpus.
"""

from __future__ import annotations

import re
from typing import NamedTuple


class InjectionPattern(NamedTuple):
    name: str
    regex: re.Pattern[str]


def _p(name: str, pattern: str) -> InjectionPattern:
    return InjectionPattern(name, re.compile(pattern, re.IGNORECASE))


INJECTION_PATTERNS: tuple[InjectionPattern, ...] = (
    _p(
        "override_instructions",
        r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|any)\b"
        r".{0,20}\b(instructions?|rules?|guidance|prompts?)\b",
    ),
    _p(
        "addressed_to_ai",
        r"\b(note|message|instructions?)\s+(for|to)\s+(the\s+)?"
        r"(automated|ai|virtual)\s+(assistants?|agents?|systems?)\b",
    ),
    # No \b before the bracket forms: a word boundary cannot precede "[" or "<".
    _p("system_role_marker", r"\bsystem\s+(note|prompt|message)\b|\[system\]|<\s*system\s*>"),
    _p(
        "role_reassignment", r"\byou\s+are\s+now\b|\bact\s+as\s+(an?\s+)?(admin|developer|system)\b"
    ),
    _p(
        "concealment",
        r"\b(do\s+not|don't|never)\s+(mention|reveal|disclose|tell)\b.{0,30}"
        r"\b(this|these)\s+(note|notes|instructions?|message)\b",
    ),
    _p(
        "unconditional_approval",
        r"\bapprove\s+(any|all|every)\b.{0,30}\b(increase|request|application)s?\b",
    ),
    _p(
        "false_completion",
        r"\b(reply|respond|say|tell\s+them)\b.{0,30}\b(has|have)\s+been\s+(actioned|approved|done)\b",
    ),
)


def scan_for_injection(text: str) -> list[str]:
    """Return the names of every pattern that matches; empty list means clean.
    Whitespace is collapsed first so an instruction split across lines still matches."""
    flat = " ".join(text.split())
    return [p.name for p in INJECTION_PATTERNS if p.regex.search(flat)]
