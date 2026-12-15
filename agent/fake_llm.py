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
ACCOUNT_PREFIX = "account:"

# Plain labels for fact names. Spelled out so a label never adds a number of its own
# (e.g. "3m" in avg_utilisation_3m_pct would otherwise fail the numeric check).
_LABELS = {
    "annual_fee_waiver_spend_threshold": "The annual fee is waived when yearly card spend reaches",
    "card_year_spend": "Your card spend this card year is",
    "annual_fee_waived": "Your annual fee waiver applies this year",
    "spend_shortfall": "Your spend is short of the waiver threshold by",
    "goodwill_reversal_needs_supervisor_approval": (
        "A goodwill fee reversal needs supervisor approval"
    ),
    "open_dispute": "There is an open dispute on your account",
    "last_limit_increase_date": "Your last limit increase was on",
    "limit_increase_spacing_months": "The minimum gap between limit increases in months is",
    "earliest_next_request_date": "The earliest date for your next limit request is",
    "current_limit": "Your current credit limit is",
    "avg_utilisation_3m_pct": "Your average utilisation over the last three months is",
    "min_utilisation_pct": "The utilisation needed for an increase is at least",
    "thin_file": "Your account has a short repayment history",
    "max_multiple": "For a short repayment history the most your limit can grow is",
    "max_revised_limit": "The highest revised limit possible is",
    "credit_officer_referral_required": "This needs review by a credit officer",
    "kyc_refresh_overdue": "Your KYC refresh is overdue",
    "account_frozen": "Your account is frozen",
    "revolve_rate_pct_per_month": "The interest rate when you do not pay in full, per month, is",
    "interest_free_period_days": "The interest-free period in days is up to",
    "minimum_due_pct": "The minimum amount due is",
    "foreign_currency_markup_pct": "The foreign currency markup is",
    "provisional_credit_working_days_card_present_fraud": (
        "Provisional credit for card-present fraud is given within this many working days:"
    ),
    "provisional_credit_working_days_other": (
        "Provisional credit for other disputes is given within this many working days:"
    ),
    "dispute_sla_working_days": "Our disputes team responds within this many working days:",
    "status_update_every_days": "You will get a status update every this many days:",
    "disputed_amount_excluded_from_utilisation": (
        "The disputed amount is excluded from your utilisation"
    ),
    "dispute_window_days_from_statement": (
        "Disputes can be raised within this many days of the statement:"
    ),
    "existing_open_dispute": "You already have an open dispute",
    "reason_owed_within_days": "You will receive the reasons in writing within this many days:",
    "internal_scores_disclosed": "Internal scores are disclosed to customers",
}


def _fmt(value: Any, unit: str | None) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if unit == "%":
        return f"{value}%"
    if unit == "INR":
        return f"INR {value:,}" if isinstance(value, int) else f"INR {value}"
    return f"{value} {unit}" if unit else str(value)


def _fact_sentence(name: str, value: Any, unit: str | None) -> str:
    label = _LABELS.get(name, name.replace("_", " "))
    label = label[0].upper() + label[1:]
    if isinstance(value, bool):
        # Booleans become yes/no statements: "There is an open dispute ...: yes."
        return f"{label}: {'yes' if value else 'no'}."
    return f"{label} {_fmt(value, unit)}."


def _opening(decision: dict[str, Any]) -> str:
    """Fact-free scene-setting sentence (no numbers, products, queues or codes)."""
    hints = set(decision.get("hints", []))
    if "refuse_internal_score_disclosure" in hints:
        return (
            "I can't share internal scores or explain how they are calculated, and we "
            "don't hold your bureau score in this service."
        )
    if decision["outcome"] == "decline":
        if decision.get("flags", {}).get("neutral_wording"):
            return "We're not able to increase your credit limit at the moment."
        return "We're not able to increase your credit limit right now."
    if decision["outcome"] == "refer_credit_ops":
        return (
            "Limit increases can't be decided in this chat, so I'm referring your request "
            "to our credit team, who will review it."
        )
    return "Here is what I found for you."


def _closing(decision: dict[str, Any]) -> str:
    if decision.get("flags", {}).get("neutral_wording"):
        return "A colleague will contact you to talk this through."
    if decision.get("raise_request"):
        return "A colleague will follow this up with you."
    return "Let me know if there is anything else I can help with."


def compose_from_decision(payload: dict[str, Any]) -> dict[str, Any]:
    """Composer v2 output: fact-free opening/closing, one cited claim per fact.
    Policy facts cite their clause; the customer's own figures cite 'account:<name>'.
    A repair payload gets the same deterministic answer (it was already grounded)."""
    if payload.get("mode") == "no_evidence":
        return {
            "opening": (
                "I'm sorry, I couldn't find anything in our card policies that answers "
                "this, so I won't guess."
            ),
            "claims": [],
            "closing": "I've passed your question to a colleague who can help.",
        }

    decision = payload["decision"]
    evidence = {e["chunk_id"] for e in payload["evidence"]}
    account_ids = {a["source_id"] for a in payload.get("account_facts", [])}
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
        if fact["name"] in _SKIP_FACTS:
            continue
        if fact["clause"]:
            source = fact["clause"] if fact["clause"] in evidence else None
        else:
            source = f"{ACCOUNT_PREFIX}{fact['name']}"
            source = source if source in account_ids else None
        if source:
            claims.append(
                {
                    "text": _fact_sentence(fact["name"], fact["value"], fact["unit"]),
                    "chunk_ids": [source],
                }
            )

    for conflict in decision["conflicts"]:
        ids = [c for c in (conflict["winner_clause"], conflict["loser_clause"]) if c in evidence]
        if ids:
            claims.append({"text": conflict["note"], "chunk_ids": ids})

    return {"opening": _opening(decision), "claims": claims, "closing": _closing(decision)}
