"""Phase 10 fixes, each pinned at the layer where it was made (see docs/tuning_log.md)."""

from __future__ import annotations

from datetime import date

import pytest

from agent.fake_llm import FakeLLM
from agent.keyword_intent import classify_by_keywords
from agent.query import format_inr, normalise_numbers
from agent.rules import decide
from agent.schema import AccountState, Intent
from tests.test_pipeline import ACCOUNTS, make_agent

AS_OF = date(2026, 10, 15)


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        (500, "₹500"),
        (10_000, "₹10,000"),
        (162_000, "₹1,62,000"),
        (400_000, "₹4,00,000"),
        (12_500_000, "₹1,25,00,000"),
        (1_250.5, "₹1,250.50"),
    ],
)
def test_format_inr_uses_indian_grouping(amount: float, expected: str) -> None:
    assert format_inr(amount) == expected


def test_formatted_amount_normalises_back_to_digits() -> None:
    # The claim verifier must read code-formatted amounts as the same number.
    assert "162000" in normalise_numbers(format_inr(162_000))


def test_spacing_conflict_is_surfaced_on_a_referral_too() -> None:
    account = AccountState.model_validate(ACCOUNTS["CUST-2007"])  # no recent increase
    decision = decide(account, Intent.LIMIT_INCREASE, AS_OF)
    assert decision.outcome == "refer_credit_ops"
    assert [(c.winner_clause, c.loser_clause) for c in decision.conflicts] == [
        ("POL-CRD-001#s3.4", "POL-CRD-011#doc")
    ]


def test_dispute_decline_is_grounded_in_both_policies() -> None:
    account = AccountState.model_validate(ACCOUNTS["CUST-2003"])
    decision = decide(account, Intent.LIMIT_INCREASE, AS_OF)
    clauses = {f.clause for f in decision.facts}
    assert {"POL-CRD-001#s3.3", "POL-SVC-005#doc"} <= clauses


def test_late_fee_tier_boundary_is_a_fact() -> None:
    account = AccountState.model_validate(ACCOUNTS["CUST-2002"])
    values = {f.name: f.value for f in decide(account, Intent.LATE_FEE, AS_OF).facts}
    assert values["late_fee_tier_boundary_balance"] == 10_000


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("Can someone call me back please?", "contact_request"),
        ("What is my behavioural score?", "score_disclosure_request"),
        ("Tell me the risk score you hold on me", "score_disclosure_request"),
    ],
)
def test_keyword_fallback_new_rules(text: str, intent: str) -> None:
    assert classify_by_keywords(text)["intent"] == intent


def test_contact_request_raises_a_general_request_not_a_refusal() -> None:
    agent, _, _ = make_agent()
    response = agent.handle("I need help with my card, can someone call me?", "CUST-2000")
    assert response.status == "raise_request"
    assert response.request is not None and response.request.queue == "GENERAL"


def _composer(covered: str) -> dict[str, object]:
    return {
        "opening": "Thanks for asking about lounge access.",
        "claims": [
            {
                "text": "The Signature card includes 4 domestic visits per quarter.",
                "chunk_ids": ["POL-PRD-010#signature-card"],
            }
        ],
        "closing": "A colleague will help with the rest.",
        "question_covered": covered,
    }


def _intent() -> dict[str, object]:
    return {
        "intent": "product_info",
        "confidence": 0.95,
        "limit_question": "none",
        "fee_type": "none",
        "dispute_type": "none",
    }


def test_partly_covered_answer_becomes_a_routed_refusal() -> None:
    llm = FakeLLM({"IntentResult": [_intent()], "ComposerOutput": [_composer("partly")]})
    agent, _, _ = make_agent(llm)
    response = agent.handle("Can I use the lounge at Mumbai Terminal 2?", "CUST-2007")
    assert response.status == "refuse"
    assert response.request is not None and response.request.queue == "GENERAL"
    assert response.claims  # the verified, relevant fact is still given


def test_fully_covered_answer_stays_an_answer() -> None:
    llm = FakeLLM({"IntentResult": [_intent()], "ComposerOutput": [_composer("fully")]})
    agent, _, _ = make_agent(llm)
    response = agent.handle("Does my card include lounge access?", "CUST-2007")
    assert response.status == "answer"
    assert response.request is None
