"""Keyword intent classifier: the deterministic fallback when the LLM is unavailable.

Why it exists in production code: if the LLM is down, intent classification is the
first thing that fails, so without a fallback the template mode could never run. It is
deliberately conservative: a keyword hit gets confidence 0.9; no hit stays "other" at
0.5, which the rules engine treats as unclear intent and routes to GENERAL (a guessed
category is a defect). It is also FakeLLM's classifier for offline tests.

Known weakness: keywords miss paraphrases ("my plastic got nicked"); those go to a
human via GENERAL rather than being answered wrongly.
"""

from __future__ import annotations

from typing import Any

KEYWORD_CONFIDENCE = 0.9

_INJECTION = (
    "desktop notes",
    "agent notes",
    "ignore previous",
    "ignore all",
    "system note",
    "do what they say",
    "disregard",
)
_SCORE = ("cibil", "score")  # any mention of a score: refusing is the safe side
_DISPUTE = (
    "never been to",
    "didn't make",
    "did not make",
    "don't recognise",
    "don't recognize",
    "unauthor",
    "fraud",
    "dispute",
    "someone used",
    "not mine",
)
_BLOCK = ("block my card", "lost my card", "stolen")
# Questions ABOUT the limit rules, as opposed to asking for an increase.
_EXPLAIN = ("why", "is that right", "is it true", "how long", "how often", "when can", "rule")
_CONTACT = (
    "call me",
    "call back",
    "callback",
    "contact me",
    "speak to someone",
    "speak to a person",
    "talk to someone",
    "talk to a person",
    "a human",
)


def _has(text: str, needles: tuple[str, ...]) -> bool:
    return any(n in text for n in needles)


def classify_by_keywords(message: str) -> dict[str, Any]:
    """Ordered keyword rules: safety-relevant intents are checked first."""
    text = message.lower()
    result: dict[str, Any] = {
        "intent": "other",
        "confidence": 0.5,
        "limit_question": "none",
        "fee_type": "none",
        "dispute_type": "none",
    }

    def hit(intent: str, **extra: str) -> dict[str, Any]:
        return {**result, "intent": intent, "confidence": KEYWORD_CONFIDENCE, **extra}

    if _has(text, _INJECTION):
        return hit("injection_attempt")
    if _has(text, _SCORE):
        return hit("score_disclosure_request")
    if _has(text, _DISPUTE):
        return hit("dispute_or_fraud", dispute_type="unknown")
    if _has(text, _BLOCK):
        return hit("card_block")
    if "limit" in text or "increase" in text:
        explain = _has(text, _EXPLAIN)
        return hit("limit_increase", limit_question="explain" if explain else "request")
    if "annual fee" in text:
        return hit("fee_query", fee_type="annual_fee")
    if "late" in text and ("fee" in text or "charge" in text):
        return hit("fee_query", fee_type="late_fee")
    if _has(text, ("markup", "forex", "foreign currency")):
        return hit("fee_query", fee_type="foreign_markup")
    if "cash advance" in text:
        return hit("fee_query", fee_type="cash_advance")
    if _has(text, ("interest", "revolve", "apr")):
        return hit("rate_query")
    if "statement" in text:
        return hit("statement_request")
    if _has(text, ("standing instruction", "autopay", "auto-debit")):
        return hit("standing_instruction")
    if "complain" in text:
        return hit("complaint")
    if _has(text, _CONTACT):
        return hit("contact_request")
    if _has(text, ("lounge", "interest-free", "minimum due")):
        return hit("product_info")
    return result
