"""Behaviour of the two supplied tools against their contracts in data/tools.md.

No test sleeps: a recording fake replaces time.sleep, which also lets us assert the
400ms latency is requested.
"""

from __future__ import annotations

import pytest

from agent.config import load_settings
from agent.errors import CustomerNotFound, InvalidCategory, UpstreamTimeout, ValidationFailure
from tools.account_tools import (
    SIMULATED_LATENCY_SECONDS,
    SUMMARY_MAX_CHARS,
    AccountTools,
    load_accounts,
)
from tools.failures import AlwaysFail, FailOnCalls, NeverFail, RandomFailure
from tools.routing import QUEUE_SLA_HOURS
from tools.runtime import ToolRuntime, build_tool_runtime

SETTINGS = load_settings({})
ACCOUNTS = load_accounts(SETTINGS.data_dir / "accounts.json")


class RecordingSleep:
    def __init__(self) -> None:
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def make_tools(policy=None, sleep=None) -> AccountTools:
    return AccountTools(ACCOUNTS, policy or NeverFail(), sleep=sleep or RecordingSleep())


# --- get_account_state -----------------------------------------------------------


def test_found_returns_record_and_simulates_latency() -> None:
    sleep = RecordingSleep()
    record = make_tools(sleep=sleep).get_account_state("CUST-2003")
    assert record["customer_id"] == "CUST-2003"
    assert record["open_dispute"] is True
    assert sleep.calls == [SIMULATED_LATENCY_SECONDS]


def test_returned_record_is_a_copy() -> None:
    tools = make_tools()
    tools.get_account_state("CUST-2000")["current_limit"] = 1
    assert tools.get_account_state("CUST-2000")["current_limit"] == 120000


def test_not_found() -> None:
    with pytest.raises(CustomerNotFound):
        make_tools().get_account_state("CUST-9999")


def test_forced_timeout() -> None:
    with pytest.raises(UpstreamTimeout):
        make_tools(AlwaysFail()).get_account_state("CUST-2000")


def test_fail_on_specific_call_number() -> None:
    tools = make_tools(FailOnCalls({2}))
    tools.get_account_state("CUST-2000")
    with pytest.raises(UpstreamTimeout):
        tools.get_account_state("CUST-2000")
    tools.get_account_state("CUST-2000")


def test_invalid_input_does_not_consume_a_call_number() -> None:
    tools = make_tools(FailOnCalls({1}))
    with pytest.raises(ValidationFailure):
        tools.get_account_state("not-an-id")
    with pytest.raises(UpstreamTimeout):
        tools.get_account_state("CUST-2000")


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_seeded_failure_rate_is_plausible(seed: int) -> None:
    tools = make_tools(RandomFailure(seed=seed))
    calls, failures = 1200, 0
    for _ in range(calls):
        try:
            tools.get_account_state("CUST-2000")
        except UpstreamTimeout:
            failures += 1
    # Expected 100 (1/12); bounds are roughly +/-4 standard deviations.
    assert 60 <= failures <= 140


def test_same_seed_gives_same_failure_sequence() -> None:
    def sequence(seed: int) -> list[bool]:
        policy = RandomFailure(seed=seed)
        return [policy.should_fail(n) for n in range(1, 101)]

    assert sequence(7) == sequence(7)
    assert sequence(7) != sequence(8)


@pytest.mark.parametrize(
    "bad_id", ["", "cust-2000", "CUST-20", " CUST-2000", "CUST-2000\n", "2000", None, 2000]
)
def test_bad_customer_id_rejected_before_upstream(bad_id: object) -> None:
    sleep = RecordingSleep()
    with pytest.raises(ValidationFailure):
        make_tools(sleep=sleep).get_account_state(bad_id)  # type: ignore[arg-type]
    assert sleep.calls == []


# --- raise_service_request -------------------------------------------------------


@pytest.mark.parametrize("queue", sorted(QUEUE_SLA_HOURS))
def test_each_queue_returns_its_sla(queue: str) -> None:
    result = make_tools().raise_service_request("CUST-2002", queue, "Customer needs help")
    assert result["queue"] == queue
    assert result["sla_hours"] == QUEUE_SLA_HOURS[queue]
    assert result["request_id"].startswith("SR-")
    assert set(result) == {"request_id", "queue", "sla_hours"}


@pytest.mark.parametrize(
    "category", ["disputes", " DISPUTES", "DISPUTE", "FRAUD", "", "CREDIT OPS", None]
)
def test_invalid_category_never_guessed(category: object) -> None:
    with pytest.raises(InvalidCategory):
        make_tools().raise_service_request("CUST-2002", category, "x")  # type: ignore[arg-type]


def test_request_ids_unique_and_sequential() -> None:
    tools = make_tools()
    ids = [
        tools.raise_service_request("CUST-2002", "DISPUTES", "s")["request_id"] for _ in range(3)
    ]
    assert ids == ["SR-000001", "SR-000002", "SR-000003"]


@pytest.mark.parametrize(
    "summary", ["", "   ", "\x00\x07\n\t", "x" * (SUMMARY_MAX_CHARS + 1), None, 42]
)
def test_bad_summary_rejected(summary: object) -> None:
    with pytest.raises(ValidationFailure):
        make_tools().raise_service_request("CUST-2002", "DISPUTES", summary)  # type: ignore[arg-type]


def test_control_characters_do_not_count_toward_content() -> None:
    result = make_tools().raise_service_request("CUST-2002", "DISPUTES", "card\x00 used\x1b")
    assert result["queue"] == "DISPUTES"


def test_service_request_for_unknown_customer() -> None:
    with pytest.raises(CustomerNotFound):
        make_tools().raise_service_request("CUST-9999", "GENERAL", "help")


def test_service_request_bad_customer_id() -> None:
    with pytest.raises(ValidationFailure):
        make_tools().raise_service_request("CUST-1", "GENERAL", "help")


# --- ToolRuntime -----------------------------------------------------------------


def test_runtime_delegates_both_tools() -> None:
    runtime = ToolRuntime(make_tools())
    assert runtime.get_account_state("CUST-2001")["customer_id"] == "CUST-2001"
    assert runtime.raise_service_request("CUST-2001", "CREDIT_OPS", "s")["sla_hours"] == 72


def test_build_tool_runtime_uses_settings_and_overrides() -> None:
    sleep = RecordingSleep()
    runtime = build_tool_runtime(SETTINGS, failure_policy=AlwaysFail(), sleep=sleep)
    with pytest.raises(UpstreamTimeout):
        runtime.get_account_state("CUST-2000")
    assert sleep.calls == [SIMULATED_LATENCY_SECONDS]
