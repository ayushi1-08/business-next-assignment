"""Aggregate a directory of traces into a short metrics summary.

    python -m observability.report              # reads TRACE_DIR
    python -m observability.report docs/sample_traces

Reports p50/p95 latency, tokens per request, error and degraded rates, how often each
guard fired, and tool retry counts. Reads only the trace files; no external services.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from agent.config import load_settings


def load_traces(directory: Path) -> list[dict[str, Any]]:
    traces = []
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue  # a half-written or foreign file must not break the report
        if isinstance(data, dict) and "trace_id" in data and "spans" in data:
            traces.append(data)
    return traces


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile: simple and exact for small samples."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def summarise(traces: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(traces)
    latencies = [t["totals"]["latency_ms"] for t in traces]
    tokens = [t["totals"]["input_tokens"] + t["totals"]["output_tokens"] for t in traces]
    statuses = Counter(t.get("status") for t in traces)
    guard_fires: Counter[str] = Counter()
    account_retries = 0
    circuit_open = 0
    request_failures = 0
    composer_repairs = 0
    template_mode = 0
    for t in traces:
        for span in t["spans"]:
            if span["name"] == "guards":
                guard_fires.update(span.get("fired", []))
                for reasons in span.get("claims_dropped", []):
                    guard_fires.update(f"claim:{r}" for r in reasons)
            elif span["name"] == "input_guard" and span.get("injection_detected"):
                guard_fires["input_injection:injection_detected"] += 1
            elif span["name"] == "tool_get_account_state":
                account_retries += max(0, span.get("attempts", 1) - 1)
                circuit_open += "circuit_open" in span.get("attempt_results", [])
            elif span["name"] == "tool_raise_service_request" and span["status"] == "error":
                request_failures += 1
            elif span["name"] == "composer":
                composer_repairs += span.get("purpose") == "repair" and span.get("call") == 1
                template_mode += span.get("mode") == "template"
    return {
        "requests": n,
        "latency_ms": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
        "tokens_per_request": round(sum(tokens) / n, 1) if n else 0,
        "estimated_cost_usd": round(sum(t["totals"]["estimated_cost_usd"] for t in traces), 4),
        "status_counts": dict(statuses),
        "degraded_rate": round(statuses.get("degraded", 0) / n, 3) if n else 0,
        "error_rate": round(sum(1 for t in traces if t["errors"]) / n, 3) if n else 0,
        "guard_fires": dict(guard_fires.most_common()),
        "tool_retries": {
            "get_account_state_retries": account_retries,
            "circuit_open_fast_fails": circuit_open,
            "raise_service_request_failures": request_failures,
        },
        "composer": {"repairs": composer_repairs, "template_mode_calls": template_mode},
    }


def render(summary: dict[str, Any]) -> str:
    lines = [
        f"Requests:             {summary['requests']}",
        f"Latency p50 / p95:    {summary['latency_ms']['p50']} ms / "
        f"{summary['latency_ms']['p95']} ms",
        f"Tokens per request:   {summary['tokens_per_request']}",
        f"Estimated cost:       ${summary['estimated_cost_usd']}",
        f"Degraded rate:        {summary['degraded_rate']:.1%}",
        f"Error rate:           {summary['error_rate']:.1%} (requests with any recorded error)",
        f"Statuses:             {summary['status_counts']}",
        "Tool retries:         "
        + ", ".join(f"{k}={v}" for k, v in summary["tool_retries"].items()),
        "Composer:             " + ", ".join(f"{k}={v}" for k, v in summary["composer"].items()),
        "Guard fires:",
    ]
    lines += [f"  {count:>4}  {name}" for name, count in summary["guard_fires"].items()] or [
        "     -  none"
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarise a directory of agent traces.")
    parser.add_argument("directory", nargs="?", help="defaults to TRACE_DIR")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = parser.parse_args(argv)
    directory = Path(args.directory) if args.directory else load_settings().trace_dir
    traces = load_traces(directory)
    if not traces:
        print(f"No traces found in {directory}")
        return 1
    summary = summarise(traces)
    print(json.dumps(summary, indent=2) if args.json else render(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
