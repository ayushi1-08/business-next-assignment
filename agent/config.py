"""Typed runtime settings, read from the environment.

Why this exists: every knob that changes behaviour (model, as-of date, timeout seed,
paths) is read in one place and validated at startup, so a bad value fails loudly at
boot instead of surfacing as a wrong answer to a customer.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, SecretStr

REPO_ROOT = Path(__file__).resolve().parents[1]

# Fixed default so evals are deterministic. Chosen inside the window where POL-CRD-001's
# 6-month bar and POL-CRD-011's 3-month figure disagree for CUST-2001 (last increase
# 2026-06-19), so the precedence rule is actually exercised. Rules must take this value,
# never date.today().
DEFAULT_AS_OF = date(2026, 10, 15)


class Settings(BaseModel):
    """Immutable settings. The API key is a SecretStr so it never prints in logs or reprs."""

    model_config = ConfigDict(frozen=True)

    llm_provider: Literal["anthropic", "fake"] = "anthropic"
    # No model default: the brief requires the model to come from the environment.
    # Its absence is checked when the Anthropic client is built, not here, so the test
    # suite (which uses the fake provider) loads settings without any LLM config.
    llm_model: str | None = None
    anthropic_api_key: SecretStr | None = None
    as_of_date: date = DEFAULT_AS_OF
    tool_timeout_seed: int = 0
    data_dir: Path = REPO_ROOT / "data"
    trace_dir: Path = REPO_ROOT / "traces"
    # Off by default: traces store message length only. When on, the message text is
    # stored with known customer names redacted. For local debugging, never production.
    debug_trace_payloads: bool = False
    # USD per million tokens, for the cost estimate in traces (defaults: Claude Opus 5.5).
    price_input_per_mtok: float = 4.0
    price_output_per_mtok: float = 20.0


_ENV_TO_FIELD = {
    "LLM_PROVIDER": "llm_provider",
    "LLM_MODEL": "llm_model",
    "ANTHROPIC_API_KEY": "anthropic_api_key",
    "AS_OF_DATE": "as_of_date",
    "TOOL_TIMEOUT_SEED": "tool_timeout_seed",
    "DATA_DIR": "data_dir",
    "TRACE_DIR": "trace_dir",
    "DEBUG_TRACE_PAYLOADS": "debug_trace_payloads",
    "PRICE_INPUT_PER_MTOK": "price_input_per_mtok",
    "PRICE_OUTPUT_PER_MTOK": "price_output_per_mtok",
}


def _resolve(path: Path) -> Path:
    """Relative paths are taken from the repo root, not the current directory, so the
    same command works whichever folder it is run from."""
    return path if path.is_absolute() else REPO_ROOT / path


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build Settings from `env`, or from the process environment plus `.env` if omitted.

    Tests pass an explicit mapping so a developer's local `.env` cannot change results.
    Empty strings are treated as unset, which is how a blank line in `.env` reads.
    """
    if env is None:
        load_dotenv(REPO_ROOT / ".env", override=False)
        env = os.environ

    values = {
        field: env[name] for name, field in _ENV_TO_FIELD.items() if env.get(name, "").strip()
    }
    settings = Settings.model_validate(values)
    return settings.model_copy(
        update={
            "data_dir": _resolve(settings.data_dir),
            "trace_dir": _resolve(settings.trace_dir),
        }
    )
