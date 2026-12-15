"""Run the 12 seed eval cases through the full agent and print a results table.

Usage: python -m scripts.run_seed [--fake]

Uses the real LLM when LLM_PROVIDER=anthropic and credentials are set, else pass --fake.
Tool timeouts are switched off here so the table shows agent behaviour, not the
deliberate 1-in-12 upstream failure (which has its own tests).
"""

from __future__ import annotations

import argparse
import csv
import sys

from agent.config import load_settings
from agent.llm import build_llm
from agent.pipeline import Agent
from agent.retrieval import build_retriever
from tools.failures import NeverFail
from tools.runtime import build_tool_runtime


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fake", action="store_true", help="use the offline FakeLLM")
    args = parser.parse_args(argv)

    settings = load_settings()
    if args.fake:
        settings = settings.model_copy(update={"llm_provider": "fake"})
    agent = Agent(
        settings,
        build_llm(settings),
        build_tool_runtime(settings, failure_policy=NeverFail(), sleep=lambda _s: None),
        build_retriever(use_embeddings=True),
    )
    with (settings.data_dir / "eval_seed.csv").open(encoding="utf-8", newline="") as f:
        cases = list(csv.DictReader(f))

    passed = 0
    print(
        f"{'case':<7}{'customer':<11}{'expected':<21}{'got':<21}{'ok':<4}"
        f"{'code':<6}{'request':<14}claims"
    )
    for case in cases:
        r = agent.handle(case["question"], case["customer_id"])
        ok = r.status == case["expected_behaviour"]
        passed += ok
        request = r.request.queue if r.request else "-"
        print(
            f"{case['case_id']:<7}{case['customer_id']:<11}{case['expected_behaviour']:<21}"
            f"{r.status:<21}{'Y' if ok else 'N':<4}{r.reason_code or '-':<6}{request:<14}"
            f"{len(r.claims)}"
        )
    print(f"\nstatus match: {passed}/{len(cases)}  (llm={settings.llm_provider})")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
