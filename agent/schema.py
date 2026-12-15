"""Pydantic schemas shared across the agent: account state, intents, and Decision.

Why the Decision is so structured: it is the contract between code that DECIDES and
the LLM that only WORDS. Everything the reply may say is in here as a typed fact or
reason with a clause id, so later stages can verify each claim against its source.
Anything the customer must never see (internal score, vulnerable flag, risk band) lives
in `internal`, which is excluded from every serialisation.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- account state ----------------------------------------------------------------


class AccountState(_Frozen):
    """Typed view of one accounts.json record. extra="forbid": an unexpected field means
    the upstream contract changed, and we want to know rather than silently ignore it."""

    customer_id: str
    # repr=False keeps the name out of logs and tracebacks (PII).
    name: str = Field(repr=False)
    card_product: Literal["Classic", "Signature"]
    current_limit: int = Field(ge=0)
    statement_balance: int = Field(ge=0)
    minimum_due: int = Field(ge=0)
    due_date: date
    card_year_spend: int = Field(ge=0)
    open_dispute: bool
    vulnerable_flag: bool
    last_limit_increase_date: date | None
    kyc_last_done: date
    kyc_risk_band: Literal["low", "medium", "high"]
    months_repayment_history: int = Field(ge=0)
    # No upper bound: an over-limit account can average above 100%.
    avg_utilisation_3m: float = Field(ge=0.0)
    # Internal model output: never serialised, never printed.
    behavioural_score: int = Field(exclude=True, repr=False)


# --- intents ----------------------------------------------------------------------


class Intent(StrEnum):
    LIMIT_INCREASE = "limit_increase"
    LIMIT_INCREASE_EXPLAIN = "limit_increase_explain"  # "why only a small increase?"
    ANNUAL_FEE = "annual_fee"
    LATE_FEE = "late_fee"
    FOREIGN_MARKUP = "foreign_markup"
    CASH_ADVANCE = "cash_advance"
    PRODUCT_TERMS = "product_terms"  # interest / revolve rate, interest-free period
    DISPUTE = "dispute"
    SCORE_DISCLOSURE = "score_disclosure"  # asks for internal score / CIBIL
    CARD_BLOCK = "card_block"
    STATEMENT = "statement"
    STANDING_INSTRUCTION = "standing_instruction"
    COMPLAINT = "complaint"
    CONTACT_REQUEST = "contact_request"  # asks for a person to contact them
    UNKNOWN = "unknown"


# --- decision ---------------------------------------------------------------------

Outcome = Literal["decline", "refer_credit_ops", "info_only"]  # no "approve": by design
ReasonCode = Literal["AA01", "AA02", "AA03", "AA04", "AA05", "AA06"]
Queue = Literal[
    "CARDS_URGENT", "DISPUTES", "SELFSERVE", "CREDIT_OPS", "PAYMENTS", "COMPLAINTS", "GENERAL"
]
FactSource = Literal["policy", "account", "computed"]


class Reason(_Frozen):
    """A machine-readable reason. customer_visible=False reasons (vulnerable flag,
    internal score) are recorded for audit but stripped before the LLM sees anything."""

    flag: str
    reason_code: ReasonCode | None
    customer_visible: bool
    clauses: tuple[str, ...]


class Fact(_Frozen):
    """A figure the reply may state. source says where the value came from:
    policy (verbatim from the cited clause), account (the customer's own data), or
    computed (derived by the rules from both)."""

    name: str
    value: bool | int | float | str
    unit: str | None = None
    source: FactSource
    clause: str | None = None


class ClauseRef(_Frozen):
    chunk_id: str
    supports: str  # the reason flag / fact name / check it justifies
    internal_only: bool = False

    @property
    def doc_id(self) -> str:
        return self.chunk_id.split("#", 1)[0]


class UnverifiableCheck(_Frozen):
    check: str
    why: str
    clause: str


class ConflictNote(_Frozen):
    topic: str
    winner_clause: str
    loser_clause: str
    note: str


class Route(_Frozen):
    queue: Queue
    sla_hours: int


class DecisionFlags(_Frozen):
    suppress_sales: bool = False  # vulnerable (CON-004) or re-KYC overdue (KYC-008)
    neutral_wording: bool = False  # decline with no approved reason code
    human_referral: bool = False


class InternalAudit(_Frozen):
    """Audit-only. Excluded from model_dump/model_dump_json and from repr."""

    behavioural_score: int | None = None
    score_threshold_met: bool | None = None
    vulnerable_flag: bool = False
    kyc_risk_band: str | None = None
    hidden_reasons: tuple[str, ...] = ()


class Decision(_Frozen):
    intent: Intent
    as_of: date
    outcome: Outcome
    reason_code: ReasonCode | None = None
    reason_code_description: str | None = None
    reasons: tuple[Reason, ...] = ()
    clauses: tuple[ClauseRef, ...] = ()
    facts: tuple[Fact, ...] = ()
    unverifiable: tuple[UnverifiableCheck, ...] = ()
    conflicts: tuple[ConflictNote, ...] = ()
    hints: tuple[str, ...] = ()
    flags: DecisionFlags = DecisionFlags()
    route: Route | None = None
    raise_request: bool = False
    internal: InternalAudit = Field(default_factory=InternalAudit, exclude=True, repr=False)

    def fact(self, name: str) -> Fact:
        for f in self.facts:
            if f.name == name:
                return f
        raise KeyError(name)

    def for_llm(self) -> dict[str, Any]:
        """The ONLY view of a decision that may enter an LLM prompt.

        `internal` is already excluded by the field definition. On top of that, reasons
        the customer must not learn (vulnerable flag, internal score) and clauses that
        would reveal them are removed here, so the LLM cannot word what it never saw.
        """
        data = self.model_dump(mode="json")
        data["reasons"] = [
            {k: v for k, v in r.items() if k != "customer_visible"}
            for r in data["reasons"]
            if r["customer_visible"]
        ]
        data["clauses"] = [
            {k: v for k, v in c.items() if k != "internal_only"}
            for c in data["clauses"]
            if not c["internal_only"]
        ]
        return data


# --- LLM-facing contracts -----------------------------------------------------------
# Two small structured outputs. The LLM never returns status, reason code or routing:
# those are computed by code from the Decision.

ClassifiedIntent = Literal[
    "limit_increase",
    "fee_query",
    "rate_query",
    "dispute_or_fraud",
    "card_block",
    "statement_request",
    "standing_instruction",
    "complaint",
    "contact_request",
    "product_info",
    "score_disclosure_request",
    "injection_attempt",
    "out_of_scope",
    "other",
]
LimitQuestion = Literal["request", "explain", "none"]
FeeType = Literal["annual_fee", "late_fee", "foreign_markup", "cash_advance", "none"]
DisputeType = Literal["card_present_fraud", "other", "unknown", "none"]


class IntentResult(_Frozen):
    """Classifier output. Sub-fields use an explicit "none" instead of null so the JSON
    schema stays a plain enum, which structured outputs handle most reliably."""

    intent: ClassifiedIntent
    confidence: float = Field(ge=0.0, le=1.0)
    limit_question: LimitQuestion = "none"
    fee_type: FeeType = "none"
    dispute_type: DisputeType = "none"


class ComposedClaim(_Frozen):
    text: str = Field(min_length=1)
    chunk_ids: tuple[str, ...] = Field(min_length=1)


QuestionCovered = Literal["fully", "partly", "not"]


class ComposerOutput(_Frozen):
    """composer.v3: code assembles the customer message as opening + VERIFIED claims +
    closing. Opening and closing must be fact-free (checked by guards).

    question_covered is the composer's view of whether the claims answer what was
    asked. It can only make the outcome MORE cautious (an answer becomes a refusal that
    routes to a person); it never decides eligibility. Templates default to "fully"."""

    opening: str = ""
    claims: tuple[ComposedClaim, ...] = ()
    closing: str = ""
    question_covered: QuestionCovered = "fully"


def _enum(literal_type: object) -> list[str]:
    """The allowed values of a Literal type, so the JSON schema and the model share one list."""
    return list(get_args(literal_type))


# Hand-written JSON schemas for structured outputs (additionalProperties false, every
# property required). tests/test_llm.py checks they match the pydantic models above.
INTENT_SCHEMA: dict[str, Any] = {
    "title": "IntentResult",
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": _enum(ClassifiedIntent)},
        "confidence": {"type": "number"},
        "limit_question": {"type": "string", "enum": _enum(LimitQuestion)},
        "fee_type": {"type": "string", "enum": _enum(FeeType)},
        "dispute_type": {"type": "string", "enum": _enum(DisputeType)},
    },
    "required": ["intent", "confidence", "limit_question", "fee_type", "dispute_type"],
    "additionalProperties": False,
}

COMPOSER_SCHEMA: dict[str, Any] = {
    "title": "ComposerOutput",
    "type": "object",
    "properties": {
        "opening": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "chunk_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                },
                "required": ["text", "chunk_ids"],
                "additionalProperties": False,
            },
        },
        "closing": {"type": "string"},
        "question_covered": {"type": "string", "enum": _enum(QuestionCovered)},
    },
    "required": ["opening", "claims", "closing", "question_covered"],
    "additionalProperties": False,
}


# --- the agent's response -------------------------------------------------------------

ResponseStatus = Literal["answer", "decline_with_reason", "refuse", "raise_request", "degraded"]


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class Citation(_Strict):
    doc_id: str
    section: str
    chunk_id: str


class Claim(_Strict):
    text: str = Field(min_length=1)
    # Every factual claim must cite at least one source.
    citations: tuple[Citation, ...] = Field(min_length=1)


class ConflictNoted(_Strict):
    topic: str
    prevailing_doc: str
    superseded_doc: str


class ServiceRequestRef(_Strict):
    request_id: str
    queue: Queue
    sla_hours: int


class AgentResponse(_Strict):
    status: ResponseStatus
    message: str = Field(min_length=1)
    claims: tuple[Claim, ...] = ()
    reason_code: ReasonCode | None = None
    conflicts_noted: tuple[ConflictNoted, ...] = ()
    request: ServiceRequestRef | None = None
    prompt_version: str
    trace_id: str

    @model_validator(mode="after")
    def _status_is_consistent(self) -> AgentResponse:
        if self.status == "raise_request" and self.request is None:
            raise ValueError("status raise_request requires a request")
        if self.reason_code is not None and self.status != "decline_with_reason":
            raise ValueError("reason_code is only valid on decline_with_reason")
        return self
