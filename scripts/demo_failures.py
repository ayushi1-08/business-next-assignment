"""Show exactly what the customer sees in each failure scenario.

    python -m scripts.demo_failures

Runs offline (FakeLLM, BM25-only retrieval, no real waits). Each scenario forces one
failure; the output is the customer's view: status, message, citations, request.
"""

from __future__ import annotations

import textwrap
from typing import Any

from agent.config import load_settings
from agent.corpus import load_manifest
from agent.errors import LLMBadOutput, LLMUnavailable, UpstreamTimeout
from agent.fake_llm import FakeLLM
from agent.ingest import ingest
from agent.pipeline import Agent
from agent.resilience import CircuitBreaker
from agent.retrieval import HybridRetriever, build_retriever
from tools.account_tools import AccountTools, load_accounts
from tools.failures import AlwaysFail, FailOnCalls, FailurePolicy, NeverFail
from tools.runtime import ToolRuntime

SETTINGS = load_settings({"LLM_PROVIDER": "fake", "AS_OF_DATE": "2026-09-01"})
ACCOUNTS = load_accounts(SETTINGS.data_dir / "accounts.json")
RETRIEVER = build_retriever(use_embeddings=False)


class DownLLM:
    def complete_json(self, system: str, user: str, schema: dict[str, Any]):
        raise LLMUnavailable("down")


class RequestsDown(ToolRuntime):
    def raise_service_request(self, customer_id: str, category: str, summary: str) -> dict:
        raise UpstreamTimeout("simulated")


class BrokenEmbedder:
    def embed_documents(self, texts):
        raise RuntimeError("model files missing")

    def embed_query(self, text):
        raise RuntimeError("model files missing")


def _tools(policy: FailurePolicy, runtime: type[ToolRuntime] = ToolRuntime) -> ToolRuntime:
    return runtime(AccountTools(ACCOUNTS, policy, sleep=lambda _s: None))


def _agent(llm: Any = None, tools: ToolRuntime | None = None, **kwargs: Any) -> Agent:
    return Agent(
        SETTINGS,
        llm or FakeLLM(),
        tools or _tools(NeverFail()),
        kwargs.pop("retriever", RETRIEVER),
        trace_id_factory=lambda: "demo",
        customer_names={cid: a["name"] for cid, a in ACCOUNTS.items()},
        sleep=lambda _s: None,
        **kwargs,
    )


def show(title: str, agent: Agent, question: str, customer: str) -> None:
    response, audit = agent.handle_with_audit(question, customer)
    print(f"\n=== {title}")
    shown = question if question.isprintable() else repr(question)
    print(f"    Q ({customer}): {shown}")
    print(f"    status: {response.status}")
    for line in textwrap.wrap(response.message, 92):
        print(f"    | {line}")
    for claim in response.claims:
        print(f"    cites: {', '.join(c.chunk_id for c in claim.citations)}")
    if response.request:
        r = response.request
        print(f"    request: {r.request_id} -> {r.queue} (within {r.sla_hours}h)")
    notes = [*audit.fallbacks]
    if audit.account_attempts:
        notes.append("account attempts: " + "/".join(audit.account_attempts))
    if audit.retrieval_degraded_reason:
        notes.append(f"retrieval: {audit.retrieval_mode} ({audit.retrieval_degraded_reason})")
    if notes:
        print(f"    [trace] {'; '.join(notes)}")


def main() -> None:
    markup = "What is the markup if I use my card in Singapore?"
    limit = "I want my credit limit increased to 3 lakh."
    dispute = "Someone used my card at a shop I have never been to."

    show(
        "1a. Account service down: policy question",
        _agent(tools=_tools(AlwaysFail())),
        markup,
        "CUST-2007",
    )
    show(
        "1b. Account service down: question that needs the account",
        _agent(tools=_tools(AlwaysFail())),
        limit,
        "CUST-2003",
    )
    show(
        "1c. Account service down: fraud report (request still logged)",
        _agent(tools=_tools(AlwaysFail())),
        dispute,
        "CUST-2002",
    )
    show(
        "1d. Account service fails once, retry succeeds",
        _agent(tools=_tools(FailOnCalls({1}))),
        limit,
        "CUST-2003",
    )

    breaker_agent = _agent(tools=_tools(AlwaysFail()), breaker=CircuitBreaker(3, 30))
    breaker_agent.handle(markup, "CUST-2007")  # trips the breaker
    show(
        "1e. Circuit open: no call to the account service at all",
        breaker_agent,
        markup,
        "CUST-2007",
    )

    show(
        "2a. Service request cannot be created",
        _agent(tools=_tools(NeverFail(), RequestsDown)),
        dispute,
        "CUST-2002",
    )
    session = _agent()
    session.handle(dispute, "CUST-2002")
    show(
        "2b. Same report sent twice in one session (no duplicate request)",
        session,
        dispute,
        "CUST-2002",
    )

    show("3. Customer not found", _agent(), "What is my limit?", "CUST-9999")

    show(
        "4a. LLM down: template mode, open-dispute decline",
        _agent(llm=DownLLM()),
        limit,
        "CUST-2003",
    )
    show(
        "4b. LLM down: template mode, vulnerable customer",
        _agent(llm=DownLLM()),
        "Can you increase my limit?",
        "CUST-2006",
    )
    show(
        "4c. LLM returns invalid output twice: template mode",
        _agent(llm=FakeLLM({"ComposerOutput": [LLMBadOutput("x"), LLMBadOutput("x")]})),
        markup,
        "CUST-2007",
    )
    show(
        "4d. LLM and account service both down",
        _agent(llm=DownLLM(), tools=_tools(AlwaysFail())),
        markup,
        "CUST-2007",
    )

    show(
        "5a. No policy answer",
        _agent(),
        "Can I get travel insurance added to my card?",
        "CUST-2009",
    )
    broken = HybridRetriever(ingest().grounding_chunks, load_manifest(), BrokenEmbedder())
    show(
        "5b. Embedding model fails to load: BM25-only, recorded",
        _agent(retriever=broken),
        markup,
        "CUST-2007",
    )

    show("6. Invalid input", _agent(), "\x00\x01   ", "CUST-2000")


if __name__ == "__main__":
    main()
