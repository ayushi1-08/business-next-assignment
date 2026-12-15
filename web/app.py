"""HTTP API and chat UI around the agent. A thin demo layer: no logic lives here.

    python -m uvicorn web.app:app --port 8000
    chat UI:  http://localhost:8000/
    Swagger:  http://localhost:8000/docs

Why the customer id is in the request body: there is no login in this demo, so the
caller states which customer's session it is, exactly like run.py's --customer flag.
In production it would come from the authenticated session (a token), never from the
body, and never from the message text (the agent already ignores ids in the text).

One Agent per customer id, so the per-session duplicate-request protection works
across turns. The LLM, retriever, account tools and circuit breaker are shared:
building them is slow and they hold no per-customer state (the breaker tracks the
health of the one upstream, so sharing it is the point).

If no LLM is configured (no LLM_MODEL / provider set to fake) the app runs offline
with FakeLLM and says so in /health and in the UI banner, rather than failing.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from agent.config import Settings, load_settings
from agent.errors import ConfigError
from agent.fake_llm import FakeLLM
from agent.guards import MAX_MESSAGE_CHARS
from agent.llm import LLMClient, build_llm
from agent.pipeline import Agent
from agent.resilience import CircuitBreaker
from agent.retrieval import HybridRetriever, build_retriever
from agent.schema import AgentResponse
from observability.tracing import TraceWriter
from tools.account_tools import load_accounts
from tools.runtime import ToolRuntime, build_tool_runtime

STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        min_length=1,
        max_length=MAX_MESSAGE_CHARS,
        examples=["What is the markup if I use my card in Singapore?"],
    )
    customer_id: str = Field(
        pattern=r"^CUST-\d{4,10}$",
        description="Stands in for the logged-in customer's session id.",
        examples=["CUST-2007"],
    )


class Health(BaseModel):
    status: Literal["ok"]
    llm_mode: Literal["claude", "offline"]
    llm_note: str
    retrieval: str


class ChatService:
    """Holds the shared, slow-to-build parts and one Agent per customer session."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.llm, self.llm_mode, self.llm_note = _choose_llm(settings)
        self.retriever: HybridRetriever = build_retriever(use_embeddings=True)
        self.tools: ToolRuntime = build_tool_runtime(settings)
        self.breaker = CircuitBreaker()
        self.trace_writer: TraceWriter | None = TraceWriter(settings.trace_dir)
        accounts = load_accounts(settings.data_dir / "accounts.json")
        self.customer_ids = sorted(accounts)
        self._names = {cid: acc["name"] for cid, acc in accounts.items()}
        self._agents: dict[str, Agent] = {}

    def agent_for(self, customer_id: str) -> Agent:
        if customer_id not in self._agents:
            self._agents[customer_id] = Agent(
                self.settings,
                self.llm,
                self.tools,
                self.retriever,
                customer_names=self._names,
                breaker=self.breaker,
                trace_writer=self.trace_writer,
            )
        return self._agents[customer_id]

    @property
    def retrieval_mode(self) -> str:
        return self.retriever.retrieve("credit limit").mode


def _choose_llm(settings: Settings) -> tuple[LLMClient, Literal["claude", "offline"], str]:
    if settings.llm_provider == "fake":
        return FakeLLM(), "offline", "LLM_PROVIDER=fake: keyword intent + fixed templates."
    try:
        return build_llm(settings), "claude", f"Claude model {settings.llm_model}."
    except ConfigError:
        return (
            FakeLLM(),
            "offline",
            "No LLM configured (set LLM_MODEL and ANTHROPIC_API_KEY in .env): "
            "running offline with keyword intent + fixed templates.",
        )


@lru_cache(maxsize=1)
def get_service() -> ChatService:
    return ChatService(load_settings())


app = FastAPI(
    title="Card Service Agent",
    version="0.1.0",
    description=(
        "Grounded credit-card assistant. Code decides, the LLM words it; it never approves "
        "a limit increase. Every factual claim in a reply carries a verified citation."
    ),
)


@app.post("/ask", response_model=AgentResponse, summary="Ask the assistant one question")
def ask(request: AskRequest) -> AgentResponse:
    """Failures inside the agent are already turned into designed customer messages
    (status `degraded` / `refuse`), so this endpoint returns 200 with a valid
    AgentResponse for every well-formed request. Malformed bodies get a 422."""
    return get_service().agent_for(request.customer_id).handle(request.message, request.customer_id)


@app.get("/health", response_model=Health, summary="Which LLM and retrieval mode are in use")
def health() -> Health:
    service = get_service()
    return Health(
        status="ok",
        llm_mode=service.llm_mode,
        llm_note=service.llm_note,
        retrieval=service.retrieval_mode,
    )


@app.get("/customers", response_model=list[str], summary="Demo customer ids (no names)")
def customers() -> list[str]:
    """Only for the demo's 'log in as' picker. Ids only: names never leave the server."""
    return get_service().customer_ids


@app.get("/", include_in_schema=False)
def chat_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
