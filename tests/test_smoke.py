"""Smoke test: every module imports and settings load without any API key or .env file.

Why: catches a broken scaffold or a missing dependency before any logic exists, and
proves the suite runs offline.
"""

from __future__ import annotations

import importlib
from datetime import date

import pytest
import yaml
from pydantic import ValidationError

from agent.config import DEFAULT_AS_OF, REPO_ROOT, load_settings

MODULES = [
    "agent",
    "agent.config",
    "agent.schema",
    "agent.pipeline",
    "agent.retrieval",
    "agent.rules",
    "agent.guards",
    "agent.llm",
    "agent.errors",
    "tools",
    "agent.corpus",
    "agent.ingest",
    "agent.query",
    "scripts.search",
    "scripts.print_decisions",
    "scripts.run_seed",
    "agent.fake_llm",
    "agent.prompts",
    "agent.messages",
    "agent.templates",
    "agent.keyword_intent",
    "agent.resilience",
    "run",
    "web",
    "web.app",
    "tools.account_tools",
    "tools.failures",
    "tools.routing",
    "tools.runtime",
    "observability",
    "observability.tracing",
    "observability.report",
    "evals.run_evals",
    "scripts.break_demo",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(name)


def test_settings_defaults_need_no_key() -> None:
    settings = load_settings({})
    assert settings.as_of_date == DEFAULT_AS_OF
    assert settings.anthropic_api_key is None
    assert settings.data_dir == REPO_ROOT / "data"
    assert (settings.data_dir / "accounts.json").is_file()
    assert len(list((settings.data_dir / "policy_corpus").glob("POL-*.md"))) == 12


def test_settings_read_from_env() -> None:
    settings = load_settings(
        {
            "LLM_PROVIDER": "fake",
            "AS_OF_DATE": "2026-09-01",
            "TOOL_TIMEOUT_SEED": "7",
            "ANTHROPIC_API_KEY": "sk-test",
            "TRACE_DIR": "out/traces",
        }
    )
    assert settings.llm_provider == "fake"
    assert settings.as_of_date == date(2026, 9, 1)
    assert settings.tool_timeout_seed == 7
    assert settings.trace_dir == REPO_ROOT / "out" / "traces"
    assert "sk-test" not in repr(settings)  # key must never print


def test_bad_setting_fails_loudly() -> None:
    with pytest.raises(ValidationError):
        load_settings({"LLM_PROVIDER": "openai"})


def test_manifest_is_valid_yaml() -> None:
    manifest = yaml.safe_load((REPO_ROOT / "corpus" / "manifest.yaml").read_text(encoding="utf-8"))
    assert len(manifest["documents"]) == 12
