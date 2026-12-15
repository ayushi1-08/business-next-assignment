"""Per-request traces: structured JSON, one file per request, no external services.

Why plain JSON files: the brief asks for traces with tokens, latency and errors, and
nothing more is needed to answer "what happened on this turn and what did it cost".
A file per request is easy to read by hand, diff, and aggregate (observability.report).

Privacy rules, enforced by what this module accepts rather than by after-the-fact
scrubbing:
- the customer id is stored only as a salted hash;
- the message is stored as its length; the text itself only when DEBUG_TRACE_PAYLOADS
  is set, and then with known customer names redacted;
- spans receive scalar attributes chosen by the pipeline: never account objects,
  internal scores, or the API key (Settings keeps it as a SecretStr).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# A fixed salt only stops casual reversal (customer ids are short and guessable); in
# production it would be a secret from the environment.
_ID_SALT = "card-agent-trace-v1"


def hash_customer_id(customer_id: str) -> str:
    return hashlib.sha256(f"{_ID_SALT}:{customer_id}".encode()).hexdigest()[:16]


def redact_names(text: str, names: Iterable[str]) -> str:
    for name in names:
        if name:
            text = text.replace(name, "[name]")
    return text


@dataclass
class Span:
    name: str
    attrs: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"  # ok | error
    error: str | None = None
    latency_ms: int = 0

    def set(self, **attrs: Any) -> None:
        self.attrs.update(attrs)

    def fail(self, error: str) -> None:
        """Record a failure that the pipeline handled (e.g. a timeout it retried)."""
        self.status = "error"
        self.error = error

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "status": self.status}
        if self.error:
            out["error"] = self.error
        out["latency_ms"] = self.latency_ms
        out.update(self.attrs)
        return out


@dataclass(frozen=True)
class Prices:
    """USD per million tokens. Configurable because prices differ by model and change."""

    input_per_mtok: float = 4.0
    output_per_mtok: float = 20.0

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return round(
            (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1e6, 6
        )


class Trace:
    def __init__(
        self,
        trace_id: str,
        customer_id: str,
        message: str,
        prompt_versions: dict[str, str],
        *,
        prices: Prices | None = None,
        debug_payloads: bool = False,
        redact: Iterable[str] = (),
        clock: Any = time.perf_counter,
    ) -> None:
        self.trace_id = trace_id
        self._clock = clock
        self._started = clock()
        self._prices = prices or Prices()
        self.spans: list[Span] = []
        self.errors: list[str] = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.status: str | None = None
        self._finished: float | None = None
        self.header: dict[str, Any] = {
            "trace_id": trace_id,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "customer": hash_customer_id(customer_id),
            "message_length": len(message),
            "prompt_versions": prompt_versions,
        }
        if debug_payloads:
            self.header["message"] = redact_names(message, redact)

    @contextmanager
    def span(self, name: str) -> Iterator[Span]:
        """Time a step. An exception is recorded on the span (type only: messages can
        carry ids or internals) and re-raised, so tracing never changes behaviour."""
        current = Span(name)
        self.spans.append(current)
        started = self._clock()
        try:
            yield current
        except Exception as exc:
            current.fail(type(exc).__name__)
            raise
        finally:
            current.latency_ms = round((self._clock() - started) * 1000)
            if current.error:
                self.errors.append(f"{name}:{current.error}")

    def finish(self) -> None:
        """Freeze the total latency at the end of the request."""
        if self._finished is None:
            self._finished = self._clock()

    def add_tokens(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.header,
            "status": self.status,
            "spans": [s.to_dict() for s in self.spans],
            "totals": {
                "latency_ms": round(((self._finished or self._clock()) - self._started) * 1000),
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "estimated_cost_usd": self._prices.cost(self.input_tokens, self.output_tokens),
            },
            "errors": list(self.errors),
        }


class TraceWriter:
    """Writes one pretty-printed JSON file per request: <trace_dir>/<trace_id>.json."""

    def __init__(self, trace_dir: Path) -> None:
        self.trace_dir = trace_dir

    def write(self, trace: dict[str, Any]) -> Path:
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        path = self.trace_dir / f"{trace['trace_id']}.json"
        path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
        return path
