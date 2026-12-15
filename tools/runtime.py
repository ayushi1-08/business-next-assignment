"""ToolRuntime: the single doorway through which the pipeline calls tools.

Why a thin wrapper: retry-on-timeout and tracing belong to the agent, not to the tool
implementations (whose contracts are fixed). Routing every call through here means
those concerns can be added in one place later without editing tools/account_tools.py.
For now it only delegates.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from agent.config import Settings
from tools.account_tools import AccountTools, load_accounts
from tools.failures import FailurePolicy, RandomFailure


class ToolRuntime:
    def __init__(self, tools: AccountTools) -> None:
        self._tools = tools

    def get_account_state(self, customer_id: str) -> dict[str, Any]:
        return self._tools.get_account_state(customer_id)

    def raise_service_request(
        self, customer_id: str, category: str, summary: str
    ) -> dict[str, Any]:
        return self._tools.raise_service_request(customer_id, category, summary)


def build_tool_runtime(
    settings: Settings,
    failure_policy: FailurePolicy | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> ToolRuntime:
    """Default wiring: random ~1/12 failures seeded from TOOL_TIMEOUT_SEED.
    Tests override `failure_policy` and `sleep`."""
    policy = failure_policy or RandomFailure(seed=settings.tool_timeout_seed)
    accounts = load_accounts(settings.data_dir / "accounts.json")
    return ToolRuntime(AccountTools(accounts, policy, sleep=sleep))
