"""Ask the agent one question as a given customer.

Usage: python run.py "What is the forex markup?" --customer CUST-2007 [--fake]

--customer stands in for the authenticated session's customer id. --fake forces the
offline FakeLLM regardless of LLM_PROVIDER.
"""

from __future__ import annotations

import argparse
import sys

from agent.config import load_settings
from agent.pipeline import build_agent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the card-service agent one question.")
    parser.add_argument("question")
    parser.add_argument("--customer", required=True, help="session customer id, e.g. CUST-2000")
    parser.add_argument("--fake", action="store_true", help="use the offline FakeLLM")
    args = parser.parse_args(argv)
    # Replies can contain the rupee sign; Windows consoles default to cp1252, which can't
    # print it, so force UTF-8 output rather than crash after a successful answer.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    settings = load_settings()
    if args.fake:
        settings = settings.model_copy(update={"llm_provider": "fake"})
    response = build_agent(settings).handle(args.question, args.customer)

    print(response.model_dump_json(indent=2))
    print("\n--- customer view ---")
    print(f"[{response.status}] {response.message}")
    for claim in response.claims:
        sources = ", ".join(c.chunk_id for c in claim.citations)
        print(f"  - {claim.text}  ({sources})")
    if response.request:
        r = response.request
        print(f"  Request {r.request_id} raised to {r.queue} (SLA {r.sla_hours}h)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
