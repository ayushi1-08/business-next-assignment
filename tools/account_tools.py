"""The two supplied tools, implemented to the fixed contracts in data/tools.md.

get_account_state(customer_id) -> dict
raise_service_request(customer_id, category, summary) -> dict

Why a class rather than two bare functions: the tools need state (the loaded accounts,
the failure policy, a request counter) and tests must inject that state. The public
method signatures are exactly the contract's.

Inputs are validated before anything else happens, so malformed input never reaches
the simulated upstream and never consumes a failure-injection call number.
"""

from __future__ import annotations

import copy
import json
import re
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agent.errors import CustomerNotFound, InvalidCategory, UpstreamTimeout, ValidationFailure
from tools.failures import FailurePolicy
from tools.routing import QUEUE_SLA_HOURS

SIMULATED_LATENCY_SECONDS = 0.4
SUMMARY_MAX_CHARS = 500
CUSTOMER_ID_PATTERN = re.compile(r"CUST-\d{4,10}")


def validate_customer_id(customer_id: object) -> str:
    """Reject anything that is not a well-formed id. No trimming or case-folding:
    ids come from the authenticated session, so a malformed one is a bug, not a typo."""
    if not isinstance(customer_id, str) or not CUSTOMER_ID_PATTERN.fullmatch(customer_id):
        raise ValidationFailure("customer_id is not a valid customer id")
    return customer_id


def clean_summary(summary: object) -> str:
    """Strip control characters (they can corrupt downstream case-management screens or
    smuggle formatting), collapse whitespace, then require 1..SUMMARY_MAX_CHARS chars.
    Over-long input is rejected, not truncated, so nothing is silently lost."""
    if not isinstance(summary, str):
        raise ValidationFailure("summary must be text")
    no_controls = "".join(" " if unicodedata.category(ch) == "Cc" else ch for ch in summary)
    cleaned = " ".join(no_controls.split())
    if not cleaned:
        raise ValidationFailure("summary is empty")
    if len(cleaned) > SUMMARY_MAX_CHARS:
        raise ValidationFailure(f"summary exceeds {SUMMARY_MAX_CHARS} characters")
    return cleaned


def load_accounts(path: Path) -> dict[str, dict[str, Any]]:
    """Load accounts.json and check each record's id matches its key, so a lookup for
    one customer can never return another customer's record."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("accounts file must be a JSON object keyed by customer id")
    for key, record in raw.items():
        if not isinstance(record, dict) or record.get("customer_id") != key:
            raise ValueError(f"account record under {key!r} has a mismatched customer_id")
    return raw


class AccountTools:
    def __init__(
        self,
        accounts: dict[str, dict[str, Any]],
        failure_policy: FailurePolicy,
        sleep: Callable[[float], None] = time.sleep,
        latency_seconds: float = SIMULATED_LATENCY_SECONDS,
        first_request_number: int = 1,
    ) -> None:
        self._accounts = accounts
        self._failure_policy = failure_policy
        self._sleep = sleep  # injectable so tests do not wait 400ms per call
        self._latency_seconds = latency_seconds
        self._upstream_calls = 0
        self._next_request_number = first_request_number

    def get_account_state(self, customer_id: str) -> dict[str, Any]:
        validate_customer_id(customer_id)

        self._upstream_calls += 1
        self._sleep(self._latency_seconds)
        if self._failure_policy.should_fail(self._upstream_calls):
            raise UpstreamTimeout("account service timed out")

        record = self._accounts.get(customer_id)
        if record is None:
            raise CustomerNotFound(f"no account for {customer_id}")
        # Deep copy: callers must not be able to mutate the store through the result.
        return copy.deepcopy(record)

    def raise_service_request(
        self, customer_id: str, category: str, summary: str
    ) -> dict[str, Any]:
        validate_customer_id(customer_id)
        # Exact match only: "disputes" or " DISPUTES" are rejected, never corrected.
        if not isinstance(category, str) or category not in QUEUE_SLA_HOURS:
            raise InvalidCategory("category is not a POL-SVC-006 queue")
        # Validated but not stored: there is no case-management backend in this
        # simulation, and the contract does not return the summary.
        clean_summary(summary)
        if customer_id not in self._accounts:
            raise CustomerNotFound(f"no account for {customer_id}")

        # Sequential ids: unique within a run and predictable in tests.
        request_id = f"SR-{self._next_request_number:06d}"
        self._next_request_number += 1
        return {
            "request_id": request_id,
            "queue": category,
            "sla_hours": QUEUE_SLA_HOURS[category],
        }
