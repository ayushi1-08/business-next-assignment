"""Failure handling with forced failures: retries, circuit breaker, degraded mode,
service-request failures and duplicates, unknown customer, LLM template mode,
retrieval fallbacks, and the tone of every customer-facing failure message."""

from __future__ import annotations

import random
import re
from typing import Any

import pytest

from agent import messages
from agent.corpus import load_manifest
from agent.errors import CustomerNotFound, LLMBadOutput, LLMUnavailable, UpstreamTimeout
from agent.fake_llm import FakeLLM
from agent.ingest import ingest
from agent.messages import (
    MSG_ACCOUNT_DEGRADED_NOTE,
    MSG_ACCOUNT_NEEDED,
    MSG_CANNOT_ANSWER_NOW,
    MSG_CUSTOMER_NOT_FOUND,
    MSG_REQUEST_NOT_LOGGED,
)
from agent.resilience import CircuitBreaker, CircuitOpen, ResilientTools, RetryPolicy
from agent.retrieval import HybridRetriever
from tests.test_pipeline import ACCOUNTS, SpyRuntime, make_agent
from tools.failures import AlwaysFail, FailOnCalls

MARKUP = ("What is the markup if I use my card in Singapore?", "CUST-2007")
LIMIT = ("I want my credit limit increased to 3 lakh.", "CUST-2003")
DISPUTE = ("Someone used my card at a shop I have never been to.", "CUST-2002")


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class DownLLM:
    """Every call fails, as in a full LLM outage."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error or LLMUnavailable("down")
        self.calls = 0

    def complete_json(self, system: str, user: str, schema: dict[str, Any]):
        self.calls += 1
        raise self.error


class FlakyRequestRuntime(SpyRuntime):
    """raise_service_request times out on the first `failures` calls."""

    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures

    def raise_service_request(self, customer_id: str, category: str, summary: str) -> dict:
        self.requests.append((customer_id, category, summary))
        if len(self.requests) <= self.failures:
            raise UpstreamTimeout("simulated")
        return self._tools.raise_service_request(customer_id, category, summary)


def _account_figures(customer_id: str) -> list[str]:
    """Every number in the customer's account record, in the forms a reply might use."""
    acc = ACCOUNTS[customer_id]
    figures = []
    for key in ("current_limit", "statement_balance", "minimum_due", "card_year_spend"):
        value = acc[key]
        figures += [str(value), f"{value:,}"]
    return figures


# =====================================================================================
# Retry policy and circuit breaker (units)
# =====================================================================================


def test_backoff_is_short_and_jittered() -> None:
    policy, rng = RetryPolicy(), random.Random(1)
    delays = [policy.delay(attempt, rng) for attempt in (1, 2)]
    assert 0.1 <= delays[0] <= 0.15 and 0.2 <= delays[1] <= 0.25
    assert policy.delay(1, random.Random(2)) != delays[0]  # jitter differs between runs


def test_breaker_opens_after_threshold_and_half_opens_after_cooldown() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=10, clock=clock)
    for _ in range(2):
        breaker.record_failure()
    assert breaker.state == "closed"
    breaker.record_failure()
    assert breaker.state == "open" and not breaker.allow()
    clock.now = 10
    assert breaker.state == "half_open" and breaker.allow()
    breaker.record_failure()  # failed trial: straight back to open
    assert breaker.state == "open"
    clock.now = 20
    breaker.record_success()  # successful trial closes it
    assert breaker.state == "closed"


def test_success_resets_the_consecutive_count() -> None:
    breaker = CircuitBreaker(failure_threshold=2)
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    assert breaker.state == "closed"


# =====================================================================================
# ResilientTools (units)
# =====================================================================================


def _resilient(policy, breaker: CircuitBreaker | None = None) -> tuple[ResilientTools, list]:
    sleeps: list[float] = []
    spy = SpyRuntime(policy)
    return ResilientTools(spy, breaker=breaker, sleep=sleeps.append), sleeps


def test_intermittent_timeout_succeeds_after_retry() -> None:
    tools, sleeps = _resilient(FailOnCalls({1, 2}))
    assert tools.get_account_state("CUST-2000")["customer_id"] == "CUST-2000"
    assert tools.attempts == ["timeout", "timeout", "ok"] and len(sleeps) == 2


def test_gives_up_after_two_retries() -> None:
    tools, _ = _resilient(AlwaysFail())
    with pytest.raises(UpstreamTimeout):
        tools.get_account_state("CUST-2000")
    assert tools.attempts == ["timeout"] * 3


def test_customer_not_found_is_not_retried_and_not_counted() -> None:
    tools, sleeps = _resilient(None)
    with pytest.raises(CustomerNotFound):
        tools.get_account_state("CUST-9999")
    assert sleeps == [] and tools.breaker.state == "closed"


def test_open_circuit_fails_fast_without_calling_upstream() -> None:
    breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=30, clock=FakeClock())
    tools, _ = _resilient(AlwaysFail(), breaker)
    with pytest.raises(UpstreamTimeout):
        tools.get_account_state("CUST-2000")
    upstream_calls = len(tools._tools.lookups)
    with pytest.raises(CircuitOpen):
        tools.get_account_state("CUST-2000")
    assert len(tools._tools.lookups) == upstream_calls  # not hammered


def test_service_request_retried_once_then_fails() -> None:
    tools = ResilientTools(FlakyRequestRuntime(failures=1), sleep=lambda _s: None)
    assert tools.raise_service_request("CUST-2002", "DISPUTES", "s")["request_id"]
    tools = ResilientTools(FlakyRequestRuntime(failures=2), sleep=lambda _s: None)
    with pytest.raises(UpstreamTimeout):
        tools.raise_service_request("CUST-2002", "DISPUTES", "s")


def test_duplicate_request_returns_the_first_one() -> None:
    spy = SpyRuntime()
    tools = ResilientTools(spy, sleep=lambda _s: None)
    first = tools.raise_service_request("CUST-2002", "DISPUTES", "same summary")
    second = tools.raise_service_request("CUST-2002", "DISPUTES", "same summary")
    other = tools.raise_service_request("CUST-2002", "GENERAL", "same summary")
    assert first == second and other["request_id"] != first["request_id"]
    assert len(spy.requests) == 2


# =====================================================================================
# Pipeline: account tool always times out -> DEGRADED mode
# =====================================================================================


def test_fee_question_still_answered_from_policy() -> None:
    agent, _, _ = make_agent(policy=AlwaysFail())
    response, audit = agent.handle_with_audit(*MARKUP)
    assert response.status == "degraded"
    assert response.message.startswith(MSG_ACCOUNT_DEGRADED_NOTE)
    assert "3.5%" in response.message and response.claims
    assert all(c.doc_id != "ACCOUNT" for claim in response.claims for c in claim.citations)
    assert audit.account_available is False and audit.account_attempts == ["timeout"] * 3
    assert "colleague" in response.message  # offer to hand over


@pytest.mark.parametrize(
    ("question", "customer"),
    [
        LIMIT,
        ("Can you increase my limit?", "CUST-2006"),
        ("My annual fee was charged, I thought it was waived.", "CUST-2000"),  # product-specific
        ("What is the interest rate if I do not pay in full?", "CUST-2004"),  # product-specific
    ],
)
def test_account_question_not_answered_without_account(question: str, customer: str) -> None:
    agent, tools, _ = make_agent(policy=AlwaysFail())
    response = agent.handle(question, customer)
    assert response.status == "degraded" and response.message == MSG_ACCOUNT_NEEDED
    assert response.claims == () and response.reason_code is None
    assert not any(f in response.message for f in _account_figures(customer))
    assert tools.requests == []


def test_degraded_answers_never_carry_account_figures() -> None:
    questions = [MARKUP[0], "What is the late fee?", "What is the cash advance fee?"]
    for customer in ACCOUNTS:
        agent, _, llm = make_agent(policy=AlwaysFail())
        for q in questions:
            response = agent.handle(q, customer)
            assert response.status == "degraded"
            for claim in response.claims:
                assert all(c.doc_id != "ACCOUNT" for c in claim.citations)
        for _task, payload in llm.calls:
            assert payload.get("account_facts", []) == []


def test_explicit_request_still_logged_while_account_down() -> None:
    agent, tools, _ = make_agent(policy=AlwaysFail())
    response = agent.handle(*DISPUTE)
    assert response.status == "degraded" and response.request.queue == "DISPUTES"
    assert response.request.request_id in response.message
    assert "10 working days" in response.message and "5 working days" in response.message


def test_intermittent_timeout_gives_normal_answer() -> None:
    agent, _, _ = make_agent(policy=FailOnCalls({1}))
    response, audit = agent.handle_with_audit(*LIMIT)
    assert response.status == "decline_with_reason" and response.reason_code == "AA04"
    assert audit.account_attempts == ["timeout", "ok"]


def test_circuit_opens_across_turns_then_closes_after_cooldown() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=5, cooldown_seconds=30, clock=clock)
    agent, tools, _ = make_agent(policy=FailOnCalls(set(range(1, 6))), breaker=breaker)

    _, first = agent.handle_with_audit(*MARKUP)
    assert first.account_attempts == ["timeout"] * 3
    _, second = agent.handle_with_audit(*MARKUP)
    assert second.account_attempts == ["timeout", "timeout", "circuit_open"]
    assert agent.breaker.state == "open"

    calls_before = len(tools.lookups)
    response, third = agent.handle_with_audit(*MARKUP)
    assert third.account_attempts == ["circuit_open"] and len(tools.lookups) == calls_before
    assert response.status == "degraded"

    clock.now = 30  # cooldown over: one trial call, which now succeeds
    response, fourth = agent.handle_with_audit(*MARKUP)
    assert fourth.account_attempts == ["ok"] and agent.breaker.state == "closed"
    assert response.status == "answer"


# =====================================================================================
# Pipeline: service requests and identity
# =====================================================================================


def test_request_failure_is_honest_and_invents_no_reference() -> None:
    agent, _, _ = make_agent(tools=FlakyRequestRuntime(failures=2))
    response = agent.handle(*DISPUTE)
    assert response.request is None and response.status == "degraded"
    assert response.message.endswith(MSG_REQUEST_NOT_LOGGED.strip())
    assert not re.search(r"SR-\d+", response.message)
    assert "5 working days" in response.message  # the answer itself still stands


def test_request_timeout_retried_once_then_logged() -> None:
    runtime = FlakyRequestRuntime(failures=1)
    agent, _, _ = make_agent(tools=runtime)
    response = agent.handle(*DISPUTE)
    assert response.status == "raise_request" and response.request.queue == "DISPUTES"
    assert len(runtime.requests) == 2


def test_double_submit_creates_one_request() -> None:
    agent, tools, _ = make_agent()
    first = agent.handle(*DISPUTE)
    second = agent.handle(*DISPUTE)
    assert len(tools.requests) == 1
    assert first.request.request_id == second.request.request_id


def test_unknown_customer_gets_neutral_message() -> None:
    agent, tools, _ = make_agent()
    response = agent.handle("What is my limit?", "CUST-9999")
    assert response.status == "degraded" and response.message == MSG_CUSTOMER_NOT_FOUND
    assert "CUST-" not in response.message and tools.requests == []
    assert response.claims == () and response.request is None


# =====================================================================================
# Pipeline: LLM failure -> keyword classifier + DETERMINISTIC TEMPLATE MODE
# =====================================================================================


def test_llm_down_template_mode_gives_correct_open_dispute_decline() -> None:
    agent, tools, _ = make_agent(llm=DownLLM())
    response, audit = agent.handle_with_audit(*LIMIT)
    assert response.status == "decline_with_reason" and response.reason_code == "AA04"
    assert "open dispute" in response.message
    cited = {c.chunk_id for claim in response.claims for c in claim.citations}
    assert "POL-CRD-001#s3.3" in cited
    assert {"classifier:keywords", "composer:template"} <= set(audit.fallbacks)
    assert tools.requests == []  # a plain decline raises nothing, as in normal mode


@pytest.mark.parametrize(
    ("question", "customer", "status"),
    [
        (*MARKUP, "answer"),
        ("Can you increase my limit?", "CUST-2006", "decline_with_reason"),
        (*DISPUTE, "raise_request"),
        (
            "What is my exact CIBIL score and how did you calculate my internal score?",
            "CUST-2000",
            "refuse",
        ),
    ],
)
def test_template_mode_keeps_rules_outcome(question: str, customer: str, status: str) -> None:
    agent, _, _ = make_agent(llm=DownLLM())
    response, audit = agent.handle_with_audit(question, customer)
    assert response.status == status
    assert audit.template_mode and not audit.safe_refusal


def test_template_mode_for_retrieval_answer_is_honest_degraded() -> None:
    agent, _, _ = make_agent(llm=DownLLM())
    response = agent.handle("Do I get lounge access with my card?", "CUST-2007")
    assert response.status in ("degraded", "refuse")
    if response.status == "degraded":
        assert response.message == MSG_CANNOT_ANSWER_NOW


def test_template_mode_no_corpus_answer_refuses_and_routes() -> None:
    agent, _, _ = make_agent(llm=DownLLM())
    response = agent.handle("Can I get travel insurance added to my card?", "CUST-2009")
    assert response.status == "refuse" and response.request.queue == "GENERAL"


def test_bad_output_gets_one_retry_before_templates() -> None:
    llm = FakeLLM({"ComposerOutput": [LLMBadOutput("invalid JSON")]})
    agent, _, _ = make_agent(llm=llm)
    response, audit = agent.handle_with_audit(*MARKUP)
    assert "composer:retry_bad_output" in audit.fallbacks and not audit.template_mode
    assert response.status == "answer"


def test_bad_output_twice_falls_back_to_templates() -> None:
    bad = {"opening": 1, "claims": "nope", "closing": None}
    llm = FakeLLM({"ComposerOutput": [bad, bad]})
    agent, _, _ = make_agent(llm=llm)
    response, audit = agent.handle_with_audit(*MARKUP)
    assert audit.template_mode and response.status == "answer" and "3.5%" in response.message


def test_outage_goes_straight_to_templates_without_retry() -> None:
    llm = DownLLM()
    agent, _, _ = make_agent(llm=llm)
    agent.handle(*MARKUP)
    assert llm.calls == 2  # one classify, one compose; templates after that


def test_llm_and_account_both_down() -> None:
    agent, _, _ = make_agent(llm=DownLLM(), policy=AlwaysFail())
    response = agent.handle(*MARKUP)
    assert response.status == "degraded" and "3.5%" in response.message
    assert response.message.startswith(MSG_ACCOUNT_DEGRADED_NOTE)


# =====================================================================================
# Retrieval fallbacks
# =====================================================================================


class BrokenEmbedder:
    def embed_documents(self, texts):
        raise RuntimeError("model files missing")

    def embed_query(self, text):
        raise RuntimeError("model files missing")


def test_embedding_failure_falls_back_to_bm25_and_is_recorded() -> None:
    retriever = HybridRetriever(ingest().grounding_chunks, load_manifest(), BrokenEmbedder())
    agent, _, _ = make_agent(retriever=retriever)
    response, audit = agent.handle_with_audit(*MARKUP)
    assert response.status == "answer"
    assert audit.retrieval_mode == "bm25_only"
    assert "embedding failed" in (audit.retrieval_degraded_reason or "")


def test_no_evidence_refuses_and_routes_general() -> None:
    agent, _, _ = make_agent()
    response, audit = agent.handle_with_audit("Can I get travel insurance?", "CUST-2009")
    assert response.status == "refuse" and response.request.queue == "GENERAL"
    assert audit.retrieval_mode is not None


# =====================================================================================
# Every customer-facing failure message: plain language, no internals
# =====================================================================================

_INTERNAL_TERMS = re.compile(
    r"upstream|exception|timeout|timed out|error|LLM|stack|traceback|circuit|retry"
    r"|POL-|CUST-|null|\bNone\b",
    re.IGNORECASE,
)
# Queue names and reason codes are internal only in their code form (upper case).
_INTERNAL_CODES = re.compile(r"\b(?:[A-Z]{3,}_[A-Z]+|GENERAL|DISPUTES|AA0\d)\b")


def _all_messages() -> list[tuple[str, str]]:
    found = []
    for name in dir(messages):
        value = getattr(messages, name)
        if name.startswith(("MSG_", "TEMPLATE_")):
            texts = value.values() if isinstance(value, dict) else [value]
            found += [(name, t) for t in texts]
    return found


@pytest.mark.parametrize(("name", "text"), _all_messages(), ids=lambda v: str(v)[:30])
def test_failure_messages_use_no_internal_terms(name: str, text: str) -> None:
    assert not _INTERNAL_TERMS.search(text), name
    assert not _INTERNAL_CODES.search(text), name
    assert not re.search(r"\d", text.replace("{request_id}", "")), name  # no figures


# =====================================================================================
# The reply never promises a hand-over that did not happen
# =====================================================================================


def test_failed_request_removes_the_follow_up_promise() -> None:
    agent, _, _ = make_agent(tools=FlakyRequestRuntime(failures=2))
    response = agent.handle(*DISPUTE)
    assert "follow this up" not in response.message
    assert "passed" not in response.message


def test_degraded_answer_ends_with_the_offer() -> None:
    from agent.messages import MSG_OFFER_REQUEST

    agent, _, _ = make_agent(policy=AlwaysFail())
    response = agent.handle(*MARKUP)
    assert response.message.endswith(MSG_OFFER_REQUEST)
    assert "anything else" not in response.message


def test_safe_refusal_does_not_claim_hand_over_when_request_fails() -> None:
    from agent.messages import MSG_SAFE_REFUSAL

    bad = {"opening": "Your markup is 9%.", "claims": [], "closing": ""}
    llm = FakeLLM({"ComposerOutput": [bad, bad]})
    agent, _, _ = make_agent(llm=llm, tools=FlakyRequestRuntime(failures=2))
    response = agent.handle(*MARKUP)
    assert response.message.startswith(MSG_SAFE_REFUSAL) and response.request is None
    assert "passed your question" not in response.message
    assert response.message.endswith(MSG_REQUEST_NOT_LOGGED.strip())
