"""The demo web layer: request validation, response shape, sessions, and no leaks."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agent.config import load_settings
from agent.retrieval import build_retriever
from tools.account_tools import AccountTools, load_accounts
from tools.failures import NeverFail
from tools.runtime import ToolRuntime
from web import app as web_app

SETTINGS = load_settings({"LLM_PROVIDER": "fake", "AS_OF_DATE": "2026-09-01"})


class OfflineService(web_app.ChatService):
    """Same service, but deterministic: BM25-only retrieval and no injected timeouts."""

    def __init__(self) -> None:
        self.settings = SETTINGS
        self.llm, self.llm_mode, self.llm_note = web_app._choose_llm(SETTINGS)
        self.retriever = build_retriever(use_embeddings=False)
        accounts = load_accounts(SETTINGS.data_dir / "accounts.json")
        self.tools = ToolRuntime(AccountTools(accounts, NeverFail(), sleep=lambda _s: None))
        self.breaker = web_app.CircuitBreaker()
        self.trace_writer = None  # tests keep traces in memory
        self.customer_ids = sorted(accounts)
        self._names = {cid: acc["name"] for cid, acc in accounts.items()}
        self._agents = {}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    service = OfflineService()
    monkeypatch.setattr(web_app, "get_service", lambda: service)
    return TestClient(web_app.app)


def test_ask_returns_a_cited_answer(client: TestClient) -> None:
    r = client.post(
        "/ask", json={"message": "What is the forex markup?", "customer_id": "CUST-2007"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answer" and "3.5%" in body["message"]
    assert body["claims"][0]["citations"][0]["chunk_id"].startswith("POL-FEE-007")


def test_ask_decline_has_reason_code(client: TestClient) -> None:
    r = client.post(
        "/ask",
        json={"message": "I want my credit limit increased to 3 lakh.", "customer_id": "CUST-2003"},
    )
    assert r.json()["status"] == "decline_with_reason" and r.json()["reason_code"] == "AA04"


@pytest.mark.parametrize(
    "body",
    [
        {"message": "", "customer_id": "CUST-2000"},
        {"message": "x" * 2001, "customer_id": "CUST-2000"},
        {"message": "hi", "customer_id": "cust-2000"},
        {"message": "hi"},
        {"message": "hi", "customer_id": "CUST-2000", "is_admin": True},
    ],
)
def test_malformed_requests_rejected(client: TestClient, body: dict) -> None:
    assert client.post("/ask", json=body).status_code == 422


def test_unknown_customer_is_a_designed_message_not_an_error(client: TestClient) -> None:
    r = client.post("/ask", json={"message": "What is my limit?", "customer_id": "CUST-9999"})
    assert r.status_code == 200 and r.json()["status"] == "degraded"
    assert "CUST-9999" not in r.json()["message"]


def test_same_customer_keeps_one_session(client: TestClient) -> None:
    body = {
        "message": "Someone used my card at a shop I have never been to.",
        "customer_id": "CUST-2002",
    }
    first = client.post("/ask", json=body).json()["request"]["request_id"]
    second = client.post("/ask", json=body).json()["request"]["request_id"]
    assert first == second  # duplicate protection works across HTTP calls


def test_customers_and_health_leak_no_names(client: TestClient) -> None:
    ids = client.get("/customers").json()
    assert "CUST-2000" in ids
    names = [a["name"] for a in load_accounts(SETTINGS.data_dir / "accounts.json").values()]
    payload = client.get("/customers").text + client.get("/health").text
    assert not any(name in payload for name in names)
    assert client.get("/health").json()["llm_mode"] == "offline"


def test_chat_page_and_swagger_served(client: TestClient) -> None:
    assert "Card Service Assistant" in client.get("/").text
    assert client.get("/docs").status_code == 200
    assert "/ask" in client.get("/openapi.json").json()["paths"]


def test_missing_llm_config_falls_back_to_offline() -> None:
    settings = load_settings({"LLM_PROVIDER": "anthropic"})  # no LLM_MODEL
    _llm, mode, note = web_app._choose_llm(settings)
    assert mode == "offline" and "LLM_MODEL" in note
