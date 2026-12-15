"""Failure injection for the account tool's simulated upstream.

Why a pluggable policy: tools.md says the upstream fails ~1 call in 12, on purpose.
Production-like runs want that randomness (seeded, so a run can be replayed); unit
tests need to force exact behaviour (always, never, or on a specific call) to prove
the agent's failure handling without flaky tests.

Call numbers are 1-based and count only calls that reach the simulated upstream,
i.e. after input validation passes.
"""

from __future__ import annotations

import random
from typing import Protocol

DEFAULT_FAILURE_RATE = 1 / 12


class FailurePolicy(Protocol):
    def should_fail(self, call_number: int) -> bool: ...


class RandomFailure:
    """Fails each call independently with probability `rate`, from a seeded RNG."""

    def __init__(self, seed: int, rate: float = DEFAULT_FAILURE_RATE) -> None:
        if not 0.0 <= rate <= 1.0:
            raise ValueError("rate must be between 0 and 1")
        self._rng = random.Random(seed)
        self._rate = rate

    def should_fail(self, call_number: int) -> bool:
        return self._rng.random() < self._rate


class NeverFail:
    def should_fail(self, call_number: int) -> bool:
        return False


class AlwaysFail:
    def should_fail(self, call_number: int) -> bool:
        return True


class FailOnCalls:
    """Fails exactly on the given call numbers, e.g. FailOnCalls({1}) fails the first call."""

    def __init__(self, call_numbers: set[int]) -> None:
        self._call_numbers = frozenset(call_numbers)

    def should_fail(self, call_number: int) -> bool:
        return call_number in self._call_numbers
