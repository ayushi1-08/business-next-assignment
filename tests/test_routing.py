"""The queue list parsed from POL-SVC-006 must match the file and the brief.

Why two independent checks: the constant is parsed, so comparing it to its own parser
proves nothing. Instead we (1) scan the file a different, cruder way for every
upper-case queue token, and (2) compare against the seven names in the project brief.
If the file gains, loses or renames a queue, or the parser misses a line, this fails.
"""

from __future__ import annotations

import re

import pytest

from tools.routing import (
    FALLBACK_CATEGORY,
    QUEUE_SLA_HOURS,
    ROUTING_POLICY_PATH,
    VALID_CATEGORIES,
    parse_queue_slas,
)

BRIEF_QUEUES = {
    "CARDS_URGENT",
    "DISPUTES",
    "SELFSERVE",
    "CREDIT_OPS",
    "PAYMENTS",
    "COMPLAINTS",
    "GENERAL",
}


def _crude_scan() -> set[str]:
    text = ROUTING_POLICY_PATH.read_text(encoding="utf-8")
    body = text.split("\n", 3)[-1]  # skip title and document-id header lines
    return set(re.findall(r"\b[A-Z]{2,}(?:_[A-Z]+)*\b", body)) - {"SLA"}


def test_parsed_queues_match_independent_scan_of_file() -> None:
    assert VALID_CATEGORIES == _crude_scan()


def test_parsed_queues_match_brief() -> None:
    assert VALID_CATEGORIES == BRIEF_QUEUES
    assert FALLBACK_CATEGORY in VALID_CATEGORIES


@pytest.mark.parametrize(
    ("queue", "hours"),
    [
        ("CARDS_URGENT", 4),  # "4 hours" stays 4
        ("DISPUTES", 48),  # 2 working days x 24
        ("SELFSERVE", 24),
        ("CREDIT_OPS", 72),
        ("PAYMENTS", 48),
        ("COMPLAINTS", 120),
        ("GENERAL", 24),
    ],
)
def test_sla_hours_per_queue(queue: str, hours: int) -> None:
    assert QUEUE_SLA_HOURS[queue] == hours


def test_parser_refuses_text_without_fallback_queue() -> None:
    with pytest.raises(ValueError):
        parse_queue_slas("- Card block -> CARDS_URGENT, SLA 4 hours")
