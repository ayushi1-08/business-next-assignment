"""Resilience around the account tools: retries, a circuit breaker, duplicate protection.

Why here and not in tools/: the tool contracts are fixed and the tools simulate the
bank's upstream. How hard the AGENT leans on a flaky upstream is the agent's decision.

- get_account_state: up to 2 retries (3 attempts) on UpstreamTimeout with short jittered
  backoff. Jitter spreads retries out so many sessions do not retry in lockstep.
- A circuit breaker counts consecutive failed attempts. After `failure_threshold` it
  OPENS: calls fail fast without touching the upstream, so a down service is not
  hammered. After `cooldown_seconds` it goes HALF-OPEN and lets one trial call through:
  success closes it, failure re-opens it.
- raise_service_request: one retry on UpstreamTimeout. Duplicate protection: the same
  (customer, category, summary) within one session returns the request already
  created instead of creating a second one.

Sleep, clock and randomness are injectable so tests are instant and deterministic.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from agent.errors import UpstreamTimeout
from tools.runtime import ToolRuntime

BreakerState = Literal["closed", "open", "half_open"]


class CircuitOpen(UpstreamTimeout):
    """Raised instead of calling the upstream while the breaker is open. A subclass of
    UpstreamTimeout so every caller treats it as 'account details unavailable'."""


@dataclass(frozen=True)
class RetryPolicy:
    retries: int = 2  # extra attempts after the first
    base_delay_seconds: float = 0.1
    max_jitter_seconds: float = 0.05

    def delay(self, attempt: int, rng: random.Random) -> float:
        """Linear backoff plus jitter: attempt 1 -> ~0.1s, attempt 2 -> ~0.2s. Short on
        purpose: a customer is waiting, and the breaker handles long outages."""
        return self.base_delay_seconds * attempt + rng.uniform(0, self.max_jitter_seconds)


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> BreakerState:
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self._cooldown:
            return "half_open"
        return "open"

    def allow(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        # A failed half-open trial re-opens immediately; otherwise count towards the limit.
        if self.state == "half_open":
            self._opened_at = self._clock()
            return
        self._failures += 1
        if self._failures >= self._threshold:
            self._opened_at = self._clock()


class ResilientTools:
    """Wraps a ToolRuntime. One instance per session (the request ledger is per session)."""

    def __init__(
        self,
        tools: ToolRuntime,
        retry: RetryPolicy | None = None,
        breaker: CircuitBreaker | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._tools = tools
        self._retry = retry or RetryPolicy()
        self.breaker = breaker or CircuitBreaker()
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._ledger: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.attempts: list[str] = []  # "ok" / "timeout" / "circuit_open", for the audit
        self.last_request_deduplicated = False  # for the trace

    def get_account_state(self, customer_id: str) -> dict[str, Any]:
        for attempt in range(self._retry.retries + 1):
            if attempt:
                self._sleep(self._retry.delay(attempt, self._rng))
            if not self.breaker.allow():
                self.attempts.append("circuit_open")
                raise CircuitOpen("account service circuit is open")
            try:
                result = self._tools.get_account_state(customer_id)
            except UpstreamTimeout:
                self.attempts.append("timeout")
                self.breaker.record_failure()
                continue
            # CustomerNotFound and validation errors are answers, not outages: they
            # propagate unretried and do not count against the breaker.
            self.attempts.append("ok")
            self.breaker.record_success()
            return result
        raise UpstreamTimeout("account service unavailable after retries")

    def raise_service_request(self, customer_id: str, category: str, summary: str) -> dict:
        key = (customer_id, category, summary)
        self.last_request_deduplicated = key in self._ledger
        if self.last_request_deduplicated:
            return self._ledger[key]
        try:
            result = self._tools.raise_service_request(customer_id, category, summary)
        except UpstreamTimeout:
            self._sleep(self._retry.delay(1, self._rng))
            result = self._tools.raise_service_request(customer_id, category, summary)
        self._ledger[key] = result
        return result
