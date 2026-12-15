"""Print which guard fires on each adversarial composer output (tests/test_enforcement.py).

Each case runs twice: once with a good repair (FakeLLM's deterministic composer
answers the repair call), once with the same bad answer repeated (repair fails).

    python -m scripts.guard_table
"""

from __future__ import annotations

from agent.fake_llm import FakeLLM
from tests.test_enforcement import ADVERSARIAL
from tests.test_pipeline import make_agent


def _outcome(bad_count: int, case) -> tuple[list[str], str]:
    agent, _, _ = make_agent(FakeLLM({"ComposerOutput": [case.bad] * bad_count}))
    response, audit = agent.handle_with_audit(*case.question)
    if audit.safe_refusal:
        seen = f"safe refusal -> {response.request.queue if response.request else 'none'}"
    elif audit.repair_attempted:
        seen = f"repaired answer ({response.status})"
    else:
        seen = f"claim dropped ({response.status})"
    return sorted(set(audit.fired)), seen


def main() -> None:
    print(f"{'adversarial output':34} {'guards fired':78} {'repair ok':26} repair fails")
    for case in ADVERSARIAL:
        fired, seen_ok = _outcome(1, case)
        _, seen_bad = _outcome(2, case)
        print(f"{case.name:34} {', '.join(fired):78} {seen_ok:26} {seen_bad}")


if __name__ == "__main__":
    main()
