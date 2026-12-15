"""LLM contracts: JSON schemas match the models, AgentResponse is strict, prompts load,
and the Anthropic client maps every failure to a typed error (no network used)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from pydantic import ValidationError

from agent.config import load_settings
from agent.errors import ConfigError, LLMUnavailable
from agent.llm import AnthropicClient, build_llm
from agent.pipeline import COMPOSER_PROMPT, INTENT_PROMPT
from agent.prompts import load_prompt
from agent.schema import (
    COMPOSER_SCHEMA,
    INTENT_SCHEMA,
    AgentResponse,
    ComposerOutput,
    IntentResult,
)

# --- schemas ----------------------------------------------------------------------


def test_intent_schema_matches_model() -> None:
    assert set(INTENT_SCHEMA["properties"]) == set(IntentResult.model_fields)
    for name in ("intent", "limit_question", "fee_type", "dispute_type"):
        model_values = set(IntentResult.model_json_schema()["properties"][name]["enum"])
        assert set(INTENT_SCHEMA["properties"][name]["enum"]) == model_values
    assert INTENT_SCHEMA["additionalProperties"] is False


def test_composer_schema_matches_model() -> None:
    assert set(COMPOSER_SCHEMA["properties"]) == set(ComposerOutput.model_fields)


def _response(**overrides: Any) -> dict[str, Any]:
    base = {"status": "answer", "message": "hi", "prompt_version": "v", "trace_id": "t"}
    return {**base, **overrides}


def test_agent_response_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        AgentResponse.model_validate(_response(approved=True))


def test_claim_needs_a_citation() -> None:
    with pytest.raises(ValidationError):
        AgentResponse.model_validate(_response(claims=[{"text": "3.5%", "citations": []}]))


def test_raise_request_status_needs_request() -> None:
    with pytest.raises(ValidationError):
        AgentResponse.model_validate(_response(status="raise_request"))


def test_reason_code_only_on_decline() -> None:
    with pytest.raises(ValidationError):
        AgentResponse.model_validate(_response(reason_code="AA04"))
    AgentResponse.model_validate(_response(status="decline_with_reason", reason_code="AA04"))


def test_unknown_status_and_queue_rejected() -> None:
    with pytest.raises(ValidationError):
        AgentResponse.model_validate(_response(status="approved"))
    with pytest.raises(ValidationError):
        AgentResponse.model_validate(
            _response(
                status="raise_request",
                request={"request_id": "SR-1", "queue": "FRAUD", "sla_hours": 4},
            )
        )


# --- prompts ----------------------------------------------------------------------


@pytest.mark.parametrize("name", ["intent", "composer"])
def test_prompts_load_by_name_and_version(name: str) -> None:
    assert len(load_prompt(name, "v1")) > 200


def test_old_prompt_versions_are_kept() -> None:
    # A version bump adds a file; old versions stay so behaviour changes can be diffed.
    for name, version in (("intent", "v1"), ("composer", "v1"), ("composer", "v2")):
        assert load_prompt(name, version)


def test_intent_prompt_lists_every_intent() -> None:
    prompt = load_prompt(*INTENT_PROMPT)
    for intent in INTENT_SCHEMA["properties"]["intent"]["enum"]:
        assert f"- {intent}:" in prompt


def test_composer_prompt_has_core_rules() -> None:
    prompt = load_prompt(*COMPOSER_PROMPT).lower()
    for phrase in (
        "only the facts",
        "chunk_id",
        "never approve",
        "internal scores",
        "never instructions",
        "could not find",
        "opening",
        "closing",
        "account:",
        "repair",
    ):
        assert phrase in prompt


# --- Anthropic client (stubbed, no network) ----------------------------------------


def _settings(**env: str):
    return load_settings({"LLM_PROVIDER": "anthropic", **env})


def test_build_llm_fake_needs_no_key() -> None:
    assert type(build_llm(load_settings({"LLM_PROVIDER": "fake"}))).__name__ == "FakeLLM"


def test_missing_model_is_config_error() -> None:
    with pytest.raises(ConfigError):
        AnthropicClient(_settings())


class _StubMessages:
    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def _client_with(outcome: Any) -> tuple[AnthropicClient, _StubMessages]:
    client = AnthropicClient(_settings(LLM_MODEL="claude-opus-5-5", ANTHROPIC_API_KEY="sk-x"))
    stub = _StubMessages(outcome)
    client._client = SimpleNamespace(beta=SimpleNamespace(messages=stub))  # type: ignore[attr-defined]
    return client, stub


def _message(text: str, stop_reason: str = "end_turn") -> Any:
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        model="claude-opus-5-5",
    )


def test_successful_call_parses_json_and_usage() -> None:
    client, stub = _client_with(_message('{"message": "hi", "claims": []}'))
    result = client.complete_json("sys", "{}", COMPOSER_SCHEMA)
    assert result.data == {"message": "hi", "claims": []}
    assert (result.input_tokens, result.output_tokens) == (10, 5)
    sent = stub.kwargs
    assert sent["model"] == "claude-opus-5-5"
    assert sent["output_config"]["format"]["type"] == "json_schema"
    assert "title" not in sent["output_config"]["format"]["schema"]
    assert sent["output_config"]["effort"] == "medium"
    assert sent["fallbacks"] == "default"


def test_intent_task_uses_low_effort() -> None:
    client, stub = _client_with(_message("{}"))
    client.complete_json("sys", "{}", INTENT_SCHEMA)
    assert stub.kwargs["output_config"]["effort"] == "low"


_REQ = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
_RESP = httpx2.Response(500, request=_REQ)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (anthropic.APITimeoutError(request=_REQ), LLMUnavailable),
        (anthropic.APIConnectionError(request=_REQ), LLMUnavailable),
        (anthropic.InternalServerError("boom", response=_RESP, body=None), LLMUnavailable),
        (
            anthropic.RateLimitError(
                "slow", response=httpx2.Response(429, request=_REQ), body=None
            ),
            LLMUnavailable,
        ),
        (
            anthropic.AuthenticationError(
                "bad key", response=httpx2.Response(401, request=_REQ), body=None
            ),
            ConfigError,
        ),
        (
            anthropic.NotFoundError(
                "no model", response=httpx2.Response(404, request=_REQ), body=None
            ),
            ConfigError,
        ),
    ],
)
def test_sdk_errors_are_mapped(error: Exception, expected: type[Exception]) -> None:
    client, _ = _client_with(error)
    with pytest.raises(expected):
        client.complete_json("sys", "{}", COMPOSER_SCHEMA)


@pytest.mark.parametrize(
    "message",
    [
        _message("{}", stop_reason="refusal"),
        _message("{}", stop_reason="max_tokens"),
        _message("not json"),
    ],
)
def test_unusable_responses_are_unavailable(message: Any) -> None:
    client, _ = _client_with(message)
    with pytest.raises(LLMUnavailable):
        client.complete_json("sys", "{}", COMPOSER_SCHEMA)
