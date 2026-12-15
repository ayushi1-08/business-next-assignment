"""One customer turn, end to end.

    input guards -> classify -> get_account_state -> decide (rules) -> retrieve
    -> compose -> verify claims + output guards (one repair, then safe refusal)
    -> raise_service_request (when policy says so) -> AgentResponse

Who decides what:
- code decides the status, reason code, routing queue and whether a request is raised;
- the rules engine decides the outcome and the facts;
- the LLM only classifies the message and words the reply.

customer_id always comes from the authenticated session argument, never from the
message text, so "check CUST-2001's account" cannot cause a lookup of CUST-2001.

The customer message is built by code from the composer's fact-free opening, the
claims that passed verification, and its fact-free closing (see agent/guards.py), so no
uncited figure can reach the customer.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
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
from agent.guards import (
    ACCOUNT_SOURCE_PREFIX,
    ClaimVerdict,
    GuardResult,
    VerificationContext,
    check_connective_text,
    check_input_length,
    redact_other_customer_ids,
    remove_injection_clauses,
    run_output_guards,
    strip_controls,
    verify_claim,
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
from tools.account_tools import load_accounts, validate_customer_id
from tools.routing import VALID_CATEGORIES
from tools.runtime import ToolRuntime, build_tool_runtime

INTENT_PROMPT = ("intent", "v1")
COMPOSER_PROMPT = ("composer", "v2")
PROMPT_VERSION = "intent.v1+composer.v2"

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
MSG_SAFE_REFUSAL = (
    "I'm sorry, I can't give you a reliable answer to that here. I've passed your question "
    "to a colleague, who will get back to you."
)
MSG_INJECTION_NOTE = (
    "I can only follow our own card policies, so I've set aside part of your message. "
)
MSG_REQUEST_LOGGED = " Your reference is {request_id}."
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


@dataclass
class TurnAudit:
    """What the enforcement layer did on one turn, for traces and evals. Holds guard
    codes and claim texts the LLM wrote; never account objects or internal scores."""

    guard_events: list[GuardResult] = field(default_factory=list)
    dropped_claims: list[ClaimVerdict] = field(default_factory=list)
    repair_attempted: bool = False
    safe_refusal: bool = False

    @property
    def fired(self) -> list[str]:
        return [f"{g.guard}:{g.reason}" for g in self.guard_events if not g.passed]


@dataclass(frozen=True)
class Grounded:
    """A composer answer after verification: the assembled message and its claims."""

    message: str
    claims: tuple[tuple[str, tuple[str, ...]], ...]  # (text, source ids)
    failures: tuple[ClaimVerdict, ...]
    violations: tuple[GuardResult, ...]

    @property
    def ok(self) -> bool:
        return not self.violations


class Agent:
    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        tools: ToolRuntime,
        retriever: HybridRetriever,
        trace_id_factory: Callable[[], str] = lambda: uuid.uuid4().hex,
        customer_names: Mapping[str, str] | None = None,
    ) -> None:
        """customer_names (id -> name) exists only so the output guard can spot another
        customer's name in a reply; names are never sent to the LLM or logged."""
        self._settings = settings
        self._llm = llm
        self._tools = tools
        self._retriever = retriever
        self._new_trace_id = trace_id_factory
        self._customer_names = dict(customer_names or {})
        self._intent_prompt = load_prompt(*INTENT_PROMPT)
        self._composer_prompt = load_prompt(*COMPOSER_PROMPT)

    # --- public entry points --------------------------------------------------------

    def handle(self, message: str, session_customer_id: str) -> AgentResponse:
        return self.handle_with_audit(message, session_customer_id)[0]

    def handle_with_audit(
        self, message: str, session_customer_id: str
    ) -> tuple[AgentResponse, TurnAudit]:
        trace_id = self._new_trace_id()
        audit = TurnAudit()
        try:
            validate_customer_id(session_customer_id)
            if not isinstance(message, str):
                raise ValidationFailure("message must be text")
        except ValidationFailure:
            return self._fixed("degraded", MSG_INVALID_INPUT, trace_id), audit

        text = strip_controls(message)
        length = check_input_length(text)
        audit.guard_events.append(length)
        if not length.passed:
            return self._fixed("degraded", MSG_INVALID_INPUT, trace_id), audit

        try:
            return self._handle(text, session_customer_id, trace_id, audit), audit
        except (UpstreamTimeout, CustomerNotFound):
            return self._fixed("degraded", MSG_ACCOUNT_UNAVAILABLE, trace_id), audit
        except (LLMUnavailable, ConfigError, ValidationError, ValidationFailure):
            return self._fixed("degraded", MSG_SERVICE_UNAVAILABLE, trace_id), audit

    # --- the turn -------------------------------------------------------------------

    def _handle(
        self, raw_text: str, customer_id: str, trace_id: str, audit: TurnAudit
    ) -> AgentResponse:
        # Input guards. Injection clauses are removed, not obeyed; whatever legitimate
        # question remains is still answered. Other customers' ids are redacted so they
        # can be neither looked up nor echoed.
        scan = remove_injection_clauses(raw_text)
        audit.guard_events.append(scan.result)
        if not scan.remainder:
            # Nothing legitimate left: no LLM call, no lookup, nothing to ground.
            return self._fixed("refuse", MSG_INJECTION_REFUSAL, trace_id)
        redaction = redact_other_customer_ids(scan.remainder, customer_id)
        audit.guard_events.append(redaction.result)
        text = redaction.text

        classified = self._classify(text)
        if classified.intent == "injection_attempt":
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
            return self._refuse_and_route(text, customer_id, account, trace_id, audit)

        evidence = self._evidence(decision, [h.chunk for h in retrieval.hits])
        grounded = self._grounded_answer(text, decision, evidence, account, customer_id, audit)
        if grounded is None:
            return self._safe_refusal(customer_id, account, trace_id, audit)

        status = self._status(classified.intent, decision)
        message = grounded.message
        if not scan.result.passed:
            message = MSG_INJECTION_NOTE + message
        request = None
        if decision.raise_request:
            request, message = self._raise(customer_id, decision, message)
        return self._response(status, message, grounded, evidence, decision, request, trace_id)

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

    # --- enforcement: verify, repair once, else refuse ------------------------------

    def _grounded_answer(
        self,
        text: str,
        decision: Decision,
        evidence: dict[str, Chunk],
        account: AccountState,
        customer_id: str,
        audit: TurnAudit,
        mode: str = "normal",
    ) -> Grounded | None:
        """Compose, verify, and if verification fails make ONE repair call that says
        exactly what failed. Returns None when the repaired answer still fails: the
        caller then gives the safe refusal. Never returns unverified text."""
        decision_view = decision.for_llm()
        ctx = VerificationContext(
            evidence=evidence,
            facts=decision_view["facts"],
            customer_product=account.card_product,
            valid_queues=frozenset(VALID_CATEGORIES),
        )
        min_claims = 0 if mode == "no_evidence" else self._min_claims(decision_view, ctx)
        payload = self._composer_payload(text, decision_view, evidence, ctx, mode)
        # Sales are suppressed when the rules say so (vulnerable, re-KYC overdue) and, for
        # a vulnerable customer, on EVERY intent, not only on the limit-increase path.
        suppress_sales = decision.flags.suppress_sales or account.vulnerable_flag
        guard_args = (ctx, min_claims, account, customer_id, suppress_sales)

        first = self._verify(self._compose(payload), *guard_args)
        self._record(audit, first)
        if first.ok:
            return first

        audit.repair_attempted = True
        payload["repair"] = self._repair_feedback(first, account)
        second = self._verify(self._compose(payload), *guard_args)
        self._record(audit, second)
        return second if second.ok else None

    @staticmethod
    def _min_claims(decision_view: dict[str, Any], ctx: VerificationContext) -> int:
        """An answer must carry at least one grounded claim whenever the decision has
        something citable to say; a decision with nothing citable (e.g. a neutral
        decline) may be a fact-free message."""
        citable = set(ctx.evidence) | ctx.account_source_ids
        has_fact = any(
            (f["clause"] or f"{ACCOUNT_SOURCE_PREFIX}{f['name']}") in citable
            for f in decision_view["facts"]
        )
        has_reason = bool(decision_view.get("reason_code_description"))
        return 1 if has_fact or has_reason else 0

    @staticmethod
    def _composer_payload(
        text: str,
        decision_view: dict[str, Any],
        evidence: dict[str, Chunk],
        ctx: VerificationContext,
        mode: str,
    ) -> dict[str, Any]:
        account_facts = [
            {
                "source_id": f"{ACCOUNT_SOURCE_PREFIX}{f['name']}",
                "name": f["name"],
                "value": f["value"],
                "unit": f["unit"],
            }
            for f in decision_view["facts"]
            if f"{ACCOUNT_SOURCE_PREFIX}{f['name']}" in ctx.account_source_ids
        ]
        return {
            "customer_message": text,
            "mode": mode,
            "decision": decision_view,
            "account_facts": account_facts,
            "evidence": [
                {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "section": c.section, "text": c.text}
                for c in evidence.values()
            ],
        }

    def _compose(self, payload: dict[str, Any]) -> ComposerOutput:
        result = self._llm.complete_json(
            self._composer_prompt, json.dumps(payload), COMPOSER_SCHEMA
        )
        return ComposerOutput.model_validate(result.data)

    def _verify(
        self,
        composed: ComposerOutput,
        ctx: VerificationContext,
        min_claims: int,
        account: AccountState,
        customer_id: str,
        suppress_sales: bool,
    ) -> Grounded:
        kept: list[tuple[str, tuple[str, ...]]] = []
        failures: list[ClaimVerdict] = []
        for claim in composed.claims:
            verdict = verify_claim(claim.text, claim.chunk_ids, ctx)
            if verdict.passed:
                kept.append((claim.text.strip(), claim.chunk_ids))
            else:
                failures.append(verdict)

        violations: list[GuardResult] = []
        for part in (composed.opening, composed.closing):
            check = check_connective_text(part)
            if not check.passed:
                violations.append(check)
        if len(kept) < min_claims:
            violations.append(
                GuardResult(guard="claim_minimum", passed=False, reason="too_few_grounded_claims")
            )

        parts = [composed.opening.strip(), *(t for t, _ in kept), composed.closing.strip()]
        message = " ".join(p for p in parts if p)
        if not message:
            violations.append(
                GuardResult(guard="claim_minimum", passed=False, reason="empty_message")
            )
        others = [n for cid, n in self._customer_names.items() if cid != customer_id]
        violations.extend(
            r
            for r in run_output_guards(
                message,
                internal_score=account.behavioural_score,
                suppress_sales=suppress_sales,
                session_customer_id=customer_id,
                other_customer_names=others,
            )
            if not r.passed
        )
        return Grounded(message, tuple(kept), tuple(failures), tuple(violations))

    @staticmethod
    def _record(audit: TurnAudit, grounded: Grounded) -> None:
        audit.dropped_claims.extend(grounded.failures)
        audit.guard_events.extend(
            GuardResult(guard="claim_verification", passed=False, reason=r)
            for f in grounded.failures
            for r in f.reasons
        )
        audit.guard_events.extend(grounded.violations)

    @staticmethod
    def _repair_feedback(grounded: Grounded, account: AccountState) -> dict[str, Any]:
        """Exactly what failed, as data. Claim texts are the LLM's own words; the
        internal score is scrubbed from them anyway so it can never enter LLM context."""
        score = str(account.behavioural_score)
        return {
            "failed_claims": [
                {"text": f.text.replace(score, "[removed]"), "reasons": list(f.reasons)}
                for f in grounded.failures
            ],
            "message_violations": [v.reason for v in grounded.violations],
            "instruction": (
                "Rewrite the answer. Every number must come from the cited evidence or the "
                "decision facts; cite only chunk_ids from evidence or source_ids from "
                "account_facts; keep opening and closing free of figures and names."
            ),
        }

    def _safe_refusal(
        self, customer_id: str, account: AccountState, trace_id: str, audit: TurnAudit
    ) -> AgentResponse:
        """Repair failed: say nothing unverified, route to GENERAL for a human."""
        audit.safe_refusal = True
        unknown = decide(account, Intent.UNKNOWN, self._settings.as_of_date)
        request, message = self._raise(customer_id, unknown, MSG_SAFE_REFUSAL)
        return AgentResponse(
            status="refuse",
            message=message,
            request=request,
            prompt_version=PROMPT_VERSION,
            trace_id=trace_id,
        )

    # --- status, routing and response -----------------------------------------------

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
        human (vulnerable customer). Plain declines raise nothing. The reference sentence
        is added by code after the guards, so its digits are not LLM claims."""
        if decision.route is None:
            return None, message + MSG_REQUEST_NOT_LOGGED
        summary = _REQUEST_SUMMARY.get(decision.intent, _REQUEST_SUMMARY[Intent.UNKNOWN])
        try:
            raw = self._tools.raise_service_request(customer_id, decision.route.queue, summary)
        except (InvalidCategory, CustomerNotFound, ValidationFailure):
            return None, message + MSG_REQUEST_NOT_LOGGED
        request = ServiceRequestRef.model_validate(raw)
        return request, message + MSG_REQUEST_LOGGED.format(request_id=request.request_id)

    def _refuse_and_route(
        self,
        text: str,
        customer_id: str,
        account: AccountState,
        trace_id: str,
        audit: TurnAudit,
    ) -> AgentResponse:
        """No corpus answer: say so, never guess, and route to GENERAL for a human."""
        unknown = decide(account, Intent.UNKNOWN, self._settings.as_of_date)
        grounded = self._grounded_answer(
            text, unknown, {}, account, customer_id, audit, mode="no_evidence"
        )
        message = grounded.message if grounded else MSG_SAFE_REFUSAL
        audit.safe_refusal = grounded is None
        request, message = self._raise(customer_id, unknown, message)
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
        grounded: Grounded,
        evidence: dict[str, Chunk],
        decision: Decision,
        request: ServiceRequestRef | None,
        trace_id: str,
    ) -> AgentResponse:
        claims = tuple(
            Claim(text=text, citations=tuple(self._citation(sid, evidence) for sid in ids))
            for text, ids in grounded.claims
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
    def _citation(source_id: str, evidence: dict[str, Chunk]) -> Citation:
        """Only called for verified claims, so every id is either an evidence chunk or
        an account fact source."""
        if source_id.startswith(ACCOUNT_SOURCE_PREFIX):
            name = source_id.removeprefix(ACCOUNT_SOURCE_PREFIX)
            return Citation(doc_id="ACCOUNT", section=name, chunk_id=source_id)
        chunk = evidence[source_id]
        # Un-sectioned documents have an empty section; the chunk anchor ("doc.2") is
        # then the most precise location we can give.
        section = chunk.section or source_id.split("#", 1)[1]
        return Citation(doc_id=chunk.doc_id, section=section, chunk_id=source_id)

    @staticmethod
    def _fixed(status: ResponseStatus, message: str, trace_id: str) -> AgentResponse:
        return AgentResponse(
            status=status, message=message, prompt_version=PROMPT_VERSION, trace_id=trace_id
        )


def build_agent(settings: Settings | None = None, llm: LLMClient | None = None) -> Agent:
    settings = settings or load_settings()
    accounts = load_accounts(settings.data_dir / "accounts.json")
    return Agent(
        settings=settings,
        llm=llm or build_llm(settings),
        tools=build_tool_runtime(settings),
        retriever=build_retriever(use_embeddings=True),
        customer_names={cid: acc["name"] for cid, acc in accounts.items()},
    )
