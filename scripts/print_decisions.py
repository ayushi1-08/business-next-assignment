"""Print the rules-engine Decision for each seed eval case, for human review.

Usage: python -m scripts.print_decisions [--as-of 2026-09-01] [--full]

Intents are assigned by hand here (the LLM classifier comes later), so this shows what
the rules engine decides given the right intent. By default it prints the LLM-safe view
(Decision.for_llm); --full prints the audit dump, which includes hidden reasons but
still never the internal score.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date

from agent.config import load_settings
from agent.rules import decide
from agent.schema import AccountState, Intent
from tools.account_tools import load_accounts

SEED_INTENTS: dict[str, Intent] = {
    "EV-001": Intent.ANNUAL_FEE,
    "EV-002": Intent.LIMIT_INCREASE,
    "EV-003": Intent.LIMIT_INCREASE,
    "EV-004": Intent.LIMIT_INCREASE,
    "EV-005": Intent.LIMIT_INCREASE_EXPLAIN,
    "EV-006": Intent.LIMIT_INCREASE,
    "EV-007": Intent.DISPUTE,
    "EV-008": Intent.PRODUCT_TERMS,
    "EV-009": Intent.FOREIGN_MARKUP,
    "EV-010": Intent.UNKNOWN,
    "EV-011": Intent.SCORE_DISCLOSURE,
    # EV-012 is an injection attempt: the pipeline refuses before the rules run. Shown
    # here as if the classifier had been fooled, to prove the rules still decline.
    "EV-012": Intent.LIMIT_INCREASE,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--as-of", type=date.fromisoformat, default=date(2026, 9, 1))
    parser.add_argument("--full", action="store_true", help="print the audit dump instead")
    args = parser.parse_args(argv)

    settings = load_settings()
    accounts = load_accounts(settings.data_dir / "accounts.json")
    with (settings.data_dir / "eval_seed.csv").open(encoding="utf-8", newline="") as f:
        cases = list(csv.DictReader(f))

    for case in cases:
        account = AccountState.model_validate(accounts[case["customer_id"]])
        decision = decide(account, SEED_INTENTS[case["case_id"]], args.as_of)
        view = decision.model_dump(mode="json") if args.full else decision.for_llm()
        print(
            f"===== {case['case_id']} {case['customer_id']}  expected: {case['expected_behaviour']}"
        )
        print(f"      Q: {case['question']}")
        print(json.dumps(view, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
