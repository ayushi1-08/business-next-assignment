"""LLMClient interface and the Anthropic implementation.

Why an interface: the LLM only classifies intent and words replies, so it must be
swappable. Tests and offline runs use FakeLLM (agent/fake_llm.py) with no API key; the
Anthropic client is used when LLM_PROVIDER=anthropic.

Every SDK failure is mapped to one of our typed errors (LLMUnavailable, ConfigError),
so the pipeline can show a designed message and never leaks SDK text to a customer.
"""

from __future__ import annotations

import json
import time
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from agent.config import Settings
from agent.errors import ConfigError, LLMBadOutput, LLMUnavailable


class LLMResult(BaseModel):
    """Parsed JSON plus the usage data later phases put into traces."""

    model_config = ConfigDict(frozen=True)

    data: dict[str, Any]
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    model: str


class LLMClient(Protocol):
    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> LLMResult:
        """Return JSON conforming to `schema`. `schema["title"]` names the task."""
        ...


# Per-task request settings. Classification is easy and short; composing needs a
# little more room. Effort is set explicitly because the model's default may change.
_TASK_SETTINGS: dict[str, dict[str, Any]] = {
    "IntentResult": {"effort": "low", "max_tokens": 4000},
    "ComposerOutput": {"effort": "medium", "max_tokens": 8000},
}
REQUEST_TIMEOUT_SECONDS = 30.0


class AnthropicClient:
    """Claude via the Messages API with structured outputs (output_config.format).

    Server-side refusal fallbacks are enabled ("default" routing): if the model declines
    on a safety classifier, the API reruns the request on a fallback model inside the
    same call. If the final answer is still a refusal we raise LLMUnavailable.
    """

    def __init__(self, settings: Settings) -> None:
        if not settings.llm_model:
            raise ConfigError("LLM_MODEL must be set when LLM_PROVIDER=anthropic")
        import anthropic  # imported here so offline runs never need the package configured

        self._anthropic = anthropic
        api_key = (
            settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
        )
        # With no key, the SDK falls back to other credential sources (e.g. `ant auth login`).
        self._client = anthropic.Anthropic(api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS)
        self._model = settings.llm_model

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> LLMResult:
        task = schema.get("title", "")
        task_settings = _TASK_SETTINGS.get(task, {"effort": "medium", "max_tokens": 8000})
        wire_schema = {k: v for k, v in schema.items() if k != "title"}
        errors = self._anthropic
        started = time.perf_counter()
        try:
            response = self._client.beta.messages.create(
                model=self._model,
                max_tokens=task_settings["max_tokens"],
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={
                    "effort": task_settings["effort"],
                    "format": {"type": "json_schema", "schema": wire_schema},
                },
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except errors.AuthenticationError as exc:
            raise ConfigError("LLM credentials were rejected") from exc
        except errors.PermissionDeniedError as exc:
            raise ConfigError("LLM credentials lack permission for this model") from exc
        except errors.NotFoundError as exc:
            raise ConfigError("LLM model not found; check LLM_MODEL") from exc
        except errors.APITimeoutError as exc:
            raise LLMUnavailable("LLM request timed out") from exc
        except errors.RateLimitError as exc:
            raise LLMUnavailable("LLM rate limited") from exc
        except errors.APIStatusError as exc:
            raise LLMUnavailable(f"LLM API error {exc.status_code}") from exc
        except errors.APIConnectionError as exc:
            raise LLMUnavailable("LLM connection failed") from exc
        latency_ms = round((time.perf_counter() - started) * 1000)

        if response.stop_reason == "refusal":
            raise LLMUnavailable("LLM declined the request")
        if response.stop_reason == "max_tokens":
            raise LLMBadOutput("LLM output was truncated")
        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMBadOutput("LLM returned invalid JSON") from exc
        return LLMResult(
            data=data,
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_ms=latency_ms,
            model=response.model,
        )


def build_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "fake":
        from agent.fake_llm import FakeLLM

        return FakeLLM()
    return AnthropicClient(settings)
