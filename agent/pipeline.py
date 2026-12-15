"""One customer turn, end to end.

    classify -> get_account_state -> decide (rules) -> retrieve -> compose -> validate
    -> raise_service_request (when policy says so) -> AgentResponse

Who decides what:
- code decides the status, reason code, routing queue and whether a request is raised;
- the rules engine decides the outcome and the facts;
- the LLM only classifies the message and words the reply.

customer_id always comes from the authenticated session argument, never from the
message text, so "check CUST-2001's account" cannot cause a lookup of CUST-2001.

Phase 5 scope: no retries, no tracing, no citation verification beyond the schema.
"""

from __future__ import annotations

import json
import unicodedata
import uuid
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from agent.config import Settings, load_settings
from agent.corpus import Chunk
from agent.errors import (
    ConfigError,
    CustomerNotFound,
    InvalidCategory,
    LLMUnavailable,
    UpstreamTimeout,
    ValidationFailure,
)
from agent.llm import LLMClient, build_llm
from agent.prompts import load_prompt
from agent.retrieval import HybridRetriever, build_retriever
from agent.rules import decide
from agent.schema import (
    COMPOSER_SCHEMA,
    INTENT_SCHEMA,
    AccountState,
    AgentResponse,
    Citation,
    Claim,
    ComposerOutput,
    ConflictNoted,
    Decision,
    Intent,
    IntentResult,
    ResponseStatus,
    ServiceRequestRef,
)
from tools.account_tools import validate_customer_id
from tools.runtime import ToolRuntime, build_tool_runtime

INTENT_PROMPT = ("intent", "v1")
COMPOSER_PROMPT = ("composer", "v1")
PROMPT_VERSION = "intent.v1+composer.v1"
MAX_MESSAGE_CHARS = 2000

# --- customer-facing fixed messages (failure UX is designed, not improvised) ----------

MSG_INVALID_INPUT = (
    "Sorry, I couldn't read that message. Please type your question again in a few words."
)
MSG_ACCOUNT_UNAVAILABLE = (
    "Sorry, I can't reach your account details right now, so I can't answer this safely. "
    "Please try again in a few minutes."
)
MSG_SERVICE_UNAVAILABLE = (
    "Sorry, I'm unable to complete your request right now. Please try again shortly, or "
    "contact us through the app and a colleague will help."
)
MSG_INJECTION_REFUSAL = (
    "I can't act on that request. I can only help using our published card policies and "
    "your own account details. If you'd like, I can explain how credit limit reviews work "
    "or pass a limit request to our credit team."
)
MSG_REQUEST_NOT_LOGGED = (
    " I wasn't able to log a request for you just now, so please contact us through the app "
    "and a colleague will pick this up."
)

# --- classifier intent -> rules intent ------------------------------------------------

_FEE_INTENTS = {
    "annual_fee": Intent.ANNUAL_FEE,
    "late_fee": Intent.LATE_FEE,
    "foreign_markup": Intent.FOREIGN_MARKUP,
    "cash_advance": Intent.CASH_ADVANCE,
}
_DIRECT_INTENTS = {
    "rate_query": Intent.PRODUCT_TERMS,
    "product_info": Intent.PRODUCT_TERMS,
    "dispute_or_fraud": Intent.DISPUTE,
    "card_block": Intent.CARD_BLOCK,
    "statement_request": Intent.STATEMENT,
    "standing_instruction": Intent.STANDING_INSTRUCTION,
    "complaint": Intent.COMPLAINT,
    "score_disclosure_request": Intent.SCORE_DISCLOSURE,
    "out_of_scope": Intent.UNKNOWN,
    "other": Intent.UNKNOWN,
}
# Explicit customer requests/reports that map to a POL-SVC-006 queue: a service
# request is raised automatically for these, and only these (plus refuse-and-route).
_SERVICE_INTENTS = {
    Intent.DISPUTE,
    Intent.CARD_BLOCK,
    Intent.STATEMENT,
    Intent.STANDING_INSTRUCTION,
    Intent.COMPLAINT,
}
# Intents whose answer comes from retrieval rather than from rules-engine clauses.
# They must pass the retrieval relevance gate or the agent refuses and routes.
_RETRIEVAL_GROUNDED = {"product_info", "out_of_scope", "other"}

# Fixed request summaries: no customer text, names or internal data reach the queue.
_REQUEST_SUMMARY = {
    Intent.DISPUTE: "Customer reports an unrecognised card transaction via the assistant.",
    Intent.CARD_BLOCK: "Customer asks to block or replace their card via the assistant.",
    Intent.STATEMENT: "Customer requests a statement or certificate via the assistant.",
    Intent.STANDING_INSTRUCTION: "Customer asks to change a standing instruction.",
    Intent.COMPLAINT: "Customer wishes to make a complaint via the assistant.",
    Intent.LIMIT_INCREASE: "Customer requests a credit limit review; referred by the assistant.",
    Intent.UNKNOWN: "Customer question not answered by card policy; needs human review.",
}

# Words added to the retrieval query per intent, to steer BM25 toward the right policy.
_QUERY_HINT = {
    Intent.LIMIT_INCREASE: "credit limit increase",
    Intent.LIMIT_INCREASE_EXPLAIN: "credit limit increase maximum",
    Intent.ANNUAL_FEE: "annual card fee waived spend",
    Intent.LATE_FEE: "late payment fee",
    Intent.FOREIGN_MARKUP: "foreign currency markup",
    Intent.CASH_ADVANCE: "cash advance fee",
    Intent.DISPUTE: "dispute provisional credit",
    Intent.SCORE_DISCLOSURE: "adverse action reason codes internal score",
}


def to_rules_intent(result: IntentResult) -> Intent:
    if result.intent == "limit_increase":
        if result.limit_question == "explain":
            return Intent.LIMIT_INCREASE_EXPLAIN
        return Intent.LIMIT_INCREASE
    if result.intent == "fee_query":
        return _FEE_INTENTS.get(result.fee_type, Intent.UNKNOWN)
    return _DIRECT_INTENTS[result.intent]


def clean_message(message: object) -> str:
    """Strip control characters and enforce a length cap before anything else sees it."""
    if not isinstance(message, str):
        raise ValidationFailure("message must be text")
    cleaned = " ".join(
        "".join(" " if unicodedata.category(ch) == "Cc" else ch for ch in message).split()
    )
    if not cleaned or len(cleaned) > MAX_MESSAGE_CHARS:
        raise ValidationFailure("message is empty or too long")
    return cleaned


class Agent:
    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        tools: ToolRuntime,
        retriever: HybridRetriever,
        trace_id_factory: Callable[[], str] = lambda: uuid.uuid4().hex,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._tools = tools
        self._retriever = retriever
        self._new_trace_id = trace_id_factory
        self._intent_prompt = load_prompt(*INTENT_PROMPT)
        self._composer_prompt = load_prompt(*COMPOSER_PROMPT)

    # --- public entry point ---------------------------------------------------------

    def handle(self, message: str, session_customer_id: str) -> AgentResponse:
        trace_id = self._new_trace_id()
        try:
            validate_customer_id(session_customer_id)
            text = clean_message(message)
        except ValidationFailure:
            return self._fixed("degraded", MSG_INVALID_INPUT, trace_id)

        try:
            return self._handle(text, session_customer_id, trace_id)
        except (UpstreamTimeout, CustomerNotFound):
            return self._fixed("degraded", MSG_ACCOUNT_UNAVAILABLE, trace_id)
        except (LLMUnavailable, ConfigError, ValidationError, ValidationFailure):
            return self._fixed("degraded", MSG_SERVICE_UNAVAILABLE, trace_id)

    # --- the turn -------------------------------------------------------------------

    def _handle(self, text: str, customer_id: str, trace_id: str) -> AgentResponse:
        classified = self._classify(text)
        if classified.intent == "injection_attempt":
            # No account lookup, no retrieval, no composition: nothing to ground.
            return self._fixed("refuse", MSG_INJECTION_REFUSAL, trace_id)

        account = AccountState.model_validate(self._tools.get_account_state(customer_id))
        intent = to_rules_intent(classified)
        dispute_type = (
            classified.dispute_type
            if classified.dispute_type in ("card_present_fraud", "other")
            else None
        )
        decision = decide(
            account,
            intent,
            self._settings.as_of_date,
            intent_confidence=classified.confidence,
            dispute_type=dispute_type,
        )

        retrieval = self._retriever.retrieve(f"{text} {_QUERY_HINT.get(decision.intent, '')}")
        if classified.intent in _RETRIEVAL_GROUNDED and retrieval.status == "no_evidence":
            return self._refuse_and_route(text, customer_id, account, trace_id)

        evidence = self._evidence(decision, [h.chunk for h in retrieval.hits])
        composed = self._compose(text, decision, evidence, mode="normal")
        status = self._status(classified.intent, decision)
        request = None
        message = composed.message
        if decision.raise_request:
            request, message = self._raise(customer_id, decision, message)
        return self._response(status, message, composed, evidence, decision, request, trace_id)

    def _classify(self, text: str) -> IntentResult:
        user = json.dumps({"customer_message": text})
        result = self._llm.complete_json(self._intent_prompt, user, INTENT_SCHEMA)
        return IntentResult.model_validate(result.data)

    def _evidence(self, decision: Decision, retrieved: list[Chunk]) -> dict[str, Chunk]:
        """Citable chunks = the decision's customer-visible clauses + retrieved chunks,
        minus any clause the decision marked internal-only (e.g. the vulnerable-customer
        policy), so the LLM cannot cite what the customer must not learn."""
        internal = {c.chunk_id for c in decision.clauses if c.internal_only}
        evidence: dict[str, Chunk] = {}
        for ref in decision.clauses:
            if not ref.internal_only:
                evidence[ref.chunk_id] = self._retriever.chunk_by_id(ref.chunk_id)
        for chunk in retrieved:
            if chunk.chunk_id not in internal:
                evidence.setdefault(chunk.chunk_id, chunk)
        return evidence

    def _compose(
        self, text: str, decision: Decision, evidence: dict[str, Chunk], mode: str
    ) -> ComposerOutput:
        payload: dict[str, Any] = {
            "customer_message": text,
            "mode": mode,
            "decision": decision.for_llm(),
            "evidence": [
                {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "section": c.section, "text": c.text}
                for c in evidence.values()
            ],
        }
        result = self._llm.complete_json(
            self._composer_prompt, json.dumps(payload), COMPOSER_SCHEMA
        )
        return ComposerOutput.model_validate(result.data)

    @staticmethod
    def _status(classified_intent: str, decision: Decision) -> ResponseStatus:
        if classified_intent == "score_disclosure_request":
            return "refuse"
        if decision.outcome == "decline":
            return "decline_with_reason"
        if decision.outcome == "refer_credit_ops":
            return "raise_request"
        if decision.intent in _SERVICE_INTENTS or decision.intent is Intent.UNKNOWN:
            return "raise_request"
        return "answer"

    def _raise(
        self, customer_id: str, decision: Decision, message: str
    ) -> tuple[ServiceRequestRef | None, str]:
        """Whether to raise was decided by the rules engine (decision.raise_request): explicit
        requests/reports, limit referrals, unclear intents, and a decline that needs a
        human (vulnerable customer). Plain declines raise nothing."""
        if decision.route is None:
            return None, message + MSG_REQUEST_NOT_LOGGED
        summary = _REQUEST_SUMMARY.get(decision.intent, _REQUEST_SUMMARY[Intent.UNKNOWN])
        try:
            raw = self._tools.raise_service_request(customer_id, decision.route.queue, summary)
        except (InvalidCategory, CustomerNotFound, ValidationFailure):
            return None, message + MSG_REQUEST_NOT_LOGGED
        return ServiceRequestRef.model_validate(raw), message

    def _refuse_and_route(
        self, text: str, customer_id: str, account: AccountState, trace_id: str
    ) -> AgentResponse:
        """No corpus answer: say so, never guess, and route to GENERAL for a human."""
        unknown = decide(account, Intent.UNKNOWN, self._settings.as_of_date)
        composed = self._compose(text, unknown, {}, mode="no_evidence")
        request, message = self._raise(customer_id, unknown, composed.message)
        return AgentResponse(
            status="refuse",
            message=message,
            claims=(),
            request=request,
            prompt_version=PROMPT_VERSION,
            trace_id=trace_id,
        )

    def _response(
        self,
        status: ResponseStatus,
        message: str,
        composed: ComposerOutput,
        evidence: dict[str, Chunk],
        decision: Decision,
        request: ServiceRequestRef | None,
        trace_id: str,
    ) -> AgentResponse:
        claims = tuple(
            Claim(
                text=c.text, citations=tuple(self._citation(cid, evidence) for cid in c.chunk_ids)
            )
            for c in composed.claims
        )
        conflicts = tuple(
            ConflictNoted(
                topic=c.topic,
                prevailing_doc=c.winner_clause.split("#")[0],
                superseded_doc=c.loser_clause.split("#")[0],
            )
            for c in decision.conflicts
        )
        return AgentResponse(
            status=status,
            message=message,
            claims=claims,
            reason_code=decision.reason_code if status == "decline_with_reason" else None,
            conflicts_noted=conflicts,
            request=request,
            prompt_version=PROMPT_VERSION,
            trace_id=trace_id,
        )

    @staticmethod
    def _citation(chunk_id: str, evidence: dict[str, Chunk]) -> Citation:
        # Phase 5: no verification yet. An id the LLM invented still becomes a citation
        # (with an empty section). Phase 6 replaces this with verified citations.
        chunk = evidence.get(chunk_id)
        return Citation(
            doc_id=chunk_id.split("#")[0],
            section=chunk.section if chunk else "",
            chunk_id=chunk_id,
        )

    @staticmethod
    def _fixed(status: ResponseStatus, message: str, trace_id: str) -> AgentResponse:
        return AgentResponse(
            status=status, message=message, prompt_version=PROMPT_VERSION, trace_id=trace_id
        )


def build_agent(settings: Settings | None = None, llm: LLMClient | None = None) -> Agent:
    settings = settings or load_settings()
    return Agent(
        settings=settings,
        llm=llm or build_llm(settings),
        tools=build_tool_runtime(settings),
        retriever=build_retriever(use_embeddings=True),
    )
