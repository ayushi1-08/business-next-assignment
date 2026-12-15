"""Service-request queues and SLAs, parsed from POL-SVC-006 at import time.

Why parse instead of hand-typing: the policy file is the source of truth. If someone
edits the policy, the valid categories change with it; a hand-typed list would silently
drift. tests/test_routing.py checks the parsed result against an independent scan of
the file, so a parser that misses a queue fails the build.

SLA conversion assumption (documented in README): 1 working day = 24 hours. The policy
gives working days, the tool contract wants hours, and the corpus defines no business-
hours calendar. 24h is the simplest reading; an "8 business hours" reading would also be
defensible and is noted as a known assumption. Hour-based SLAs ("4 hours") stay as-is.
"""

from __future__ import annotations

import re
from pathlib import Path

from agent.config import REPO_ROOT

ROUTING_POLICY_PATH = (
    REPO_ROOT / "data" / "policy_corpus" / "POL-SVC-006_service_request_routing.md"
)
HOURS_PER_WORKING_DAY = 24

# "- Transaction dispute -> DISPUTES, SLA 2 working days"
_ROUTE_LINE = re.compile(
    r"->\s*(?P<queue>[A-Z_]+),\s*SLA\s+(?P<n>\d+)\s+(?P<unit>hours?|working days?)"
)
# "...routed to GENERAL and must be reviewed by a human within 1 working day."
_FALLBACK_LINE = re.compile(
    r"routed to (?P<queue>[A-Z_]+) and must be reviewed by a human within\s+"
    r"(?P<n>\d+)\s+(?P<unit>hours?|working days?)"
)


def _to_hours(n: str, unit: str) -> int:
    return int(n) if unit.startswith("hour") else int(n) * HOURS_PER_WORKING_DAY


def parse_queue_slas(text: str) -> dict[str, int]:
    """Return {queue_name: sla_hours} from the routing policy text.

    Raises ValueError rather than returning a partial table: an empty or incomplete
    queue list would make every request look invalid, or worse, valid when it is not.
    """
    slas: dict[str, int] = {}
    for match in _ROUTE_LINE.finditer(text):
        slas[match["queue"]] = _to_hours(match["n"], match["unit"])

    # The policy's catch-all is a separate sentence, not a list item.
    fallback = _FALLBACK_LINE.search(" ".join(text.split()))
    if fallback is None:
        raise ValueError("Routing policy has no fallback (GENERAL) queue sentence")
    slas[fallback["queue"]] = _to_hours(fallback["n"], fallback["unit"])

    if len(slas) < 2:
        raise ValueError("Routing policy yielded too few queues; parser or file changed")
    return slas


def load_queue_slas(path: Path = ROUTING_POLICY_PATH) -> dict[str, int]:
    return parse_queue_slas(path.read_text(encoding="utf-8"))


QUEUE_SLA_HOURS: dict[str, int] = load_queue_slas()
VALID_CATEGORIES: frozenset[str] = frozenset(QUEUE_SLA_HOURS)
FALLBACK_CATEGORY = "GENERAL"
