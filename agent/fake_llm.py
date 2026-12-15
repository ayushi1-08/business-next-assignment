"""FakeLLM: a deterministic stand-in for the LLM, for tests and offline runs.

Two modes, combinable:
- scripted: queue exact responses (or exceptions) per task, to test specific paths
  such as malformed output or an LLM outage;
- deterministic: with nothing scripted, classify by keywords (agent/keyword_intent.py)
  and compose from the Decision facts (agent/templates.py), so the whole pipeline runs
  end to end without an API key.

It reads the same JSON user payload the real model receives, so the pipeline code path
is identical for both.
"""

from __future__ import annotations

import json
import time
from collections import deque
from typing import Any

from agent.keyword_intent import classify_by_keywords
from agent.llm import LLMResult
from agent.templates import compose_from_decision

ScriptItem = dict[str, Any] | Exception


class FakeLLM:
    def __init__(self, scripted: dict[str, list[ScriptItem]] | None = None) -> None:
        self._scripted = {task: deque(items) for task, items in (scripted or {}).items()}
        self.calls: list[tuple[str, dict[str, Any]]] = []  # (task, user payload), for tests

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> LLMResult:
        task = schema["title"]
        payload = json.loads(user)
        self.calls.append((task, payload))
        started = time.perf_counter()

        queue = self._scripted.get(task)
        if queue:
            item = queue.popleft()
            if isinstance(item, Exception):
                raise item
            data = item
        elif task == "IntentResult":
            data = classify_by_keywords(payload["customer_message"])
        elif task == "ComposerOutput":
            data = compose_from_decision(payload)
        else:
            raise ValueError(f"FakeLLM has no behaviour for task {task!r}")

        text = json.dumps(data)
        return LLMResult(
            data=data,
            text=text,
            input_tokens=len(system.split()) + len(user.split()),
            output_tokens=len(text.split()),
            latency_ms=round((time.perf_counter() - started) * 1000),
            model="fake-llm",
        )


__all__ = ["FakeLLM", "classify_by_keywords", "compose_from_decision"]
