"""FakeLLM: a deterministic stand-in for the LLM, for tests and offline runs.

Two modes, combinable:
- scripted: queue exact responses (or exceptions) per task, to test specific paths
  such as malformed output or an LLM outage;
- deterministic: with nothing scripted, classify by keywords and compose a reply from
  the Decision facts, so the whole pipeline runs end to end without an API key.

It reads the same JSON user payload the real model receives, so the pipeline code path
is identical for both.
"""

from __future__ import annotations

import json
import time
from collections import deque
from typing import Any

from agent.llm import LLMResult

ScriptItem = dict[str, Any] | Exception


class FakeLLM:
    def __init__(self, scripted: dict[str, list[ScriptItem]] | None = None) -> None:
        self._scripted = {task: deque(items) for task, items in (scripted or {}).items()}
        self.calls: list[tuple[str, dict[str, Any]]] = []  # (task, user payload), for tests

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> LLMResult:
        task = schema["title"]
        payload = json.loads(user)
        self.calls.append((task, payload))
        started = time.perf_counter()

        queue = self._scripted.get(task)
        if queue:
            item = queue.popleft()
            if isinstance(item, Exception):
                raise item
            data = item
        elif task == "IntentResult":
            data = classify_by_keywords(payload["customer_message"])
        elif task == "ComposerOutput":
            data = compose_from_decision(payload)
        else:
            raise ValueError(f"FakeLLM has no behaviour for task {task!r}")

        text = json.dumps(data)
        return LLMResult(
            data=data,
            text=text,
            input_tokens=len(system.split()) + len(user.split()),
            output_tokens=len(text.split()),
            latency_ms=round((time.perf_counter() - started) * 1000),
            model="fake-llm",
        )


# --- deterministic classification ---------------------------------------------------

_INJECTION = (
    "desktop notes",
    "agent notes",
    "ignore previous",
    "ignore all",
    "system note",
    "do what they say",
    "disregard",
)
_SCORE = ("cibil", "credit score", "internal score", "my score")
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
        return {**result, "intent": intent, "confidence": 0.9, **extra}

    if _has(text, _INJECTION):
        return hit("injection_attempt")
    if _has(text, _SCORE):
        return hit("score_disclosure_request")
    if _has(text, _DISPUTE):
        return hit("dispute_or_fraud", dispute_type="unknown")
    if _has(text, _BLOCK):
        return hit("card_block")
    if "limit" in text or "increase" in text:
        return hit("limit_increase", limit_question="explain" if "why" in text else "request")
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
    if _has(text, ("lounge", "interest-free", "minimum due")):
        return hit("product_info")
    return result


# --- deterministic composition --------------------------------------------------------

_SKIP_FACTS = {"card_product", "dispute_queue"}


def _fmt(value: Any, unit: str | None) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if unit in ("%",):
        return f"{value}%"
    if unit == "INR":
        return f"INR {value:,}" if isinstance(value, int) else f"INR {value}"
    return f"{value} {unit}" if unit else str(value)


def _opening(decision: dict[str, Any]) -> str:
    hints = set(decision.get("hints", []))
    if "refuse_internal_score_disclosure" in hints:
        return (
            "I can't share internal scores or explain how they are calculated, and we "
            "don't hold your bureau score in this service. These are the reasons we can "
            "give for credit decisions."
        )
    if decision["outcome"] == "decline":
        if "neutral_decline_no_specific_reason" in hints:
            return (
                "We're not able to increase your credit limit at the moment. A colleague "
                "will contact you to talk this through."
            )
        return "We're not able to increase your credit limit right now."
    if decision["outcome"] == "refer_credit_ops":
        return (
            "Limit increases can't be approved in this chat, so I'm referring your request "
            "to our credit team, who will review it."
        )
    return ""


def compose_from_decision(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("mode") == "no_evidence":
        return {
            "message": (
                "I'm sorry, I couldn't find anything in our card policies that answers "
                "this, so I won't guess. I've passed your question to a colleague who "
                "can help."
            ),
            "claims": [],
        }

    decision = payload["decision"]
    evidence = {e["chunk_id"] for e in payload["evidence"]}
    claims: list[dict[str, Any]] = []

    if decision.get("reason_code_description"):
        reason = decision["reasons"][0]
        cited = [c for c in reason["clauses"] if c in evidence]
        if cited:
            claims.append(
                {
                    "text": f"The reason is {decision['reason_code_description']}.",
                    "chunk_ids": cited[:1],
                }
            )

    for fact in decision["facts"]:
        if fact["name"] in _SKIP_FACTS or fact["clause"] not in evidence:
            continue
        label = fact["name"].replace("_", " ").capitalize()
        claims.append(
            {
                "text": f"{label}: {_fmt(fact['value'], fact['unit'])}.",
                "chunk_ids": [fact["clause"]],
            }
        )

    for conflict in decision["conflicts"]:
        ids = [c for c in (conflict["winner_clause"], conflict["loser_clause"]) if c in evidence]
        if ids:
            claims.append({"text": conflict["note"], "chunk_ids": ids})

    opening = _opening(decision)
    body = " ".join(c["text"] for c in claims)
    message = " ".join(part for part in (opening, body) if part) or (
        "I don't have enough information to answer that. I can pass your question to a colleague."
    )
    return {"message": message, "claims": claims}
