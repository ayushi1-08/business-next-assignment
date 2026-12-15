"""Typed exceptions for the agent and its tools.

Why typed: the pipeline maps each failure class to a specific, pre-written customer
message and routing outcome. Catching by type (not by message text) keeps that mapping
explicit and testable, and means no exception text ever reaches the customer.
Tool exception names match tools.md exactly.
"""

from __future__ import annotations


class AgentError(Exception):
    """Base for every error this codebase raises deliberately."""


class ToolError(AgentError):
    """Base for failures raised by the supplied tools (contracts in data/tools.md)."""


class CustomerNotFound(ToolError):
    """get_account_state was given an id that is not in the account store."""


class UpstreamTimeout(ToolError):
    """The account tool's simulated upstream timed out (deliberately ~1 call in 12)."""


class InvalidCategory(ToolError):
    """raise_service_request was given a category that is not a POL-SVC-006 queue."""


class ValidationFailure(AgentError):
    """Input or output failed schema validation at a boundary."""


class ConfigError(AgentError):
    """Settings are missing or inconsistent, e.g. Anthropic selected but no API key."""


class LLMUnavailable(AgentError):
    """The LLM call failed or returned output we could not use."""


class LLMBadOutput(LLMUnavailable):
    """The LLM answered, but the output was unusable (truncated or invalid JSON). Unlike
    an outage, one more attempt may succeed, so the pipeline retries once before
    falling back to templates. Transport errors (timeouts, rate limits) are already
    retried by the SDK itself (max_retries=2), so they go straight to templates."""
