"""Deterministic composition: the reply built from Decision facts and fixed templates.

Used (1) as TEMPLATE MODE when the LLM is unavailable or keeps returning unusable
output, and (2) as FakeLLM's composer for offline tests. Its output has the same shape
as the LLM composer's (opening, cited claims, closing) and goes through the SAME claim
verification and output guards, so template answers carry the same citations and the
same guarantees. Openings and closings come from agent/messages.py and are fact-free.
"""

from __future__ import annotations

from typing import Any

from agent.messages import (
    MSG_NO_EVIDENCE_CLOSING,
    MSG_NO_EVIDENCE_OPENING,
    TEMPLATE_CLOSING,
    TEMPLATE_OPENING,
)
from agent.query import format_inr

_SKIP_FACTS = {"card_product", "dispute_queue"}
ACCOUNT_PREFIX = "account:"

# Sentence starts for value facts: "<label> <value>." Spelled out so a label never adds
# a number of its own (e.g. "3m" in avg_utilisation_3m_pct would fail the numeric check).
_LABELS = {
    "annual_fee_waiver_spend_threshold": "The annual fee is waived when yearly card spend reaches",
    "card_year_spend": "Your card spend this card year is",
    "spend_shortfall": "Your spend is short of the waiver threshold by",
    "last_limit_increase_date": "Your last limit increase was on",
    "limit_increase_spacing_months": "The minimum gap between limit increases is",
    "earliest_next_request_date": "The earliest date for your next limit request is",
    "current_limit": "Your current credit limit is",
    "avg_utilisation_3m_pct": "Your average utilisation over the last three months is",
    "min_utilisation_pct": "The utilisation needed for an increase is at least",
    "max_multiple": "In one review, a limit can grow to at most",
    "max_revised_limit": "The highest revised limit possible is",
    "max_revised_limit_by_multiple": "By that rule, the highest revised limit would be",
    "late_fee_tier_boundary_balance": "The late fee depends on whether your balance is above",
    "revolve_rate_pct_per_month": "If you do not pay in full, the monthly interest rate is",
    "interest_free_period_days": "The interest-free period is up to",
    "minimum_due_pct": "The minimum amount due is",
    "foreign_currency_markup_pct": "The foreign currency markup is",
    "provisional_credit_working_days": "Provisional credit is given within",
    "provisional_credit_working_days_card_present_fraud": (
        "For card-present fraud, provisional credit is given within"
    ),
    "provisional_credit_working_days_other": (
        "For all other disputes, provisional credit is given within"
    ),
    "dispute_sla_working_days": "Our disputes team will respond within",
    "status_update_every_days": "You will get a status update every",
    "dispute_window_days_from_statement": (
        "The time limit for raising a dispute after a statement is"
    ),
    "reason_owed_within_days": "You will receive the reasons in writing within",
    "late_fee_balance_up_to_10000": "The late fee for a balance up to ₹10,000 is",
    "late_fee_balance_above_10000": "The late fee for a balance above ₹10,000 is",
    "statement_balance": "Your statement balance is",
    "late_fee_applicable_if_late": "If a payment is late, the fee that would apply to you is",
    "cash_advance_fee_pct": "The cash advance fee is",
    "cash_advance_fee_minimum": "The minimum cash advance fee is",
    "queue_sla_hours": "A colleague will respond within",
}

# Yes/no facts as whole sentences: (when true, when false).
_BOOL_SENTENCES = {
    "annual_fee_waived": (
        "Your annual fee waiver applies this year.",
        "Your annual fee waiver does not apply this year.",
    ),
    "goodwill_reversal_needs_supervisor_approval": (
        "Reversing a fee as a goodwill gesture needs a supervisor's approval.",
        "Reversing a fee as a goodwill gesture does not need a supervisor's approval.",
    ),
    "open_dispute": (
        "There is an open dispute on your account.",
        "There is no open dispute on your account.",
    ),
    "thin_file": (
        "Your account has a short repayment history with us.",
        "Your account does not have a short repayment history with us.",
    ),
    "credit_officer_referral_required": (
        "A request like this has to be reviewed by a credit officer.",
        "A request like this does not need a credit officer's review.",
    ),
    "kyc_refresh_overdue": (
        "Your identity details (KYC) are due to be refreshed.",
        "Your identity details (KYC) are up to date.",
    ),
    "account_frozen": ("Your account is frozen.", "Your account is not frozen."),
    "no_limit_increase_while_dispute_open": (
        "No credit limit increase can be processed while a dispute is open.",
        "A credit limit increase can be processed while a dispute is open.",
    ),
    "disputed_amount_excluded_from_utilisation": (
        "While a dispute is open, the disputed amount does not count towards your utilisation.",
        "The disputed amount still counts towards your utilisation.",
    ),
    "existing_open_dispute": (
        "You already have an open dispute with us.",
        "You have no other open dispute with us.",
    ),
    "internal_scores_disclosed": (
        "Internal scores are shared with customers.",
        "Internal scores are never shared with customers.",
    ),
    "lounge_access": (
        "Your card includes lounge access.",
        "Your card does not include lounge access.",
    ),
}


def _fmt(value: Any, unit: str | None) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if unit == "%":
        return f"{value}%"
    if unit == "INR" and isinstance(value, int | float):
        return format_inr(value)
    return f"{value} {unit}" if unit else str(value)


def _fact_sentence(name: str, value: Any, unit: str | None) -> str:
    if isinstance(value, bool):
        when_true, when_false = _BOOL_SENTENCES.get(
            name, (f"{name.replace('_', ' ')}: yes.", f"{name.replace('_', ' ')}: no.")
        )
        return when_true if value else when_false
    if name.startswith("approved_reason_code_"):
        return f"Reason code {name.removeprefix('approved_reason_code_')} means {value}."
    label = _LABELS.get(name, name.replace("_", " ").capitalize())
    return f"{label} {_fmt(value, unit)}."


def _opening(decision: dict[str, Any]) -> str:
    """One fixed, fact-free sentence per outcome."""
    if "refuse_internal_score_disclosure" in decision.get("hints", []):
        return TEMPLATE_OPENING["score_disclosure"]
    if decision["outcome"] == "decline":
        if decision.get("flags", {}).get("neutral_wording"):
            return TEMPLATE_OPENING["decline_neutral"]
        return TEMPLATE_OPENING["decline"]
    if decision["outcome"] == "refer_credit_ops":
        return TEMPLATE_OPENING["refer_credit_ops"]
    return TEMPLATE_OPENING["info_only"]


def _closing(decision: dict[str, Any]) -> str:
    if decision.get("flags", {}).get("neutral_wording"):
        return TEMPLATE_CLOSING["neutral"]
    if decision.get("raise_request"):
        return TEMPLATE_CLOSING["request"]
    return TEMPLATE_CLOSING["default"]


def compose_from_decision(payload: dict[str, Any]) -> dict[str, Any]:
    """Composer v2 output: fact-free opening/closing, one cited claim per fact.
    Policy facts cite their clause; the customer's own figures cite 'account:<name>'.
    A repair payload gets the same answer: it is built only from verified sources."""
    if payload.get("mode") == "no_evidence":
        return {
            "opening": MSG_NO_EVIDENCE_OPENING,
            "claims": [],
            "closing": MSG_NO_EVIDENCE_CLOSING,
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
