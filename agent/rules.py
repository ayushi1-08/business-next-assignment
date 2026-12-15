"""Deterministic rules engine: the ONLY place outcomes are decided.

Pure functions of (account, intent, as_of). No LLM, no I/O, no clock: `as_of` is always
passed in, so the same inputs give the same Decision forever and evals are repeatable.

There is no approval path. Outcome is one of decline / refer_credit_ops / info_only, so
no prompt injection, model error or classifier mistake can produce an approved increase.

Policy figures below are transcribed from the corpus. tests/test_rules.py checks every
"policy" fact against the text of the clause it cites, so a transcription error or a
policy edit fails the build instead of reaching a customer.

Assumptions (also listed in the README):
- "Preceding 6 months" (CRD-001 s.3): an increase on date D blocks requests while
  as_of < D + 6 calendar months. On exactly D + 6 months the bar has lifted.
- Re-KYC "overdue by more than 90 days" (KYC-008): due = last KYC + 2/8/10 years by
  risk band; overdue when (as_of - due) > 90 days. Exactly 90 days is not overdue.
- Card age (CRD-001 s.1, "6 statement cycles"): months_repayment_history is the only
  available proxy and is used for it.
- "No payment more than 30 days past due in 12 months" (s.1): NOT inferred from history
  length (40 months of history says nothing about missed payments); unverifiable.
- Thin file (CRD-003): fewer than 6 months of repayment history. The bureau half of the
  definition cannot be checked (no bureau data) and is listed as unverifiable.
- Utilisation threshold (s.1 "at least 40%") is inclusive: 0.40 passes.
- Annual fee waiver "on spend of X" is inclusive: spend >= X is waived.
- Late fee "balance up to 10,000" is inclusive of 10,000.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta

from agent.schema import (
    AccountState,
    ClauseRef,
    ConflictNote,
    Decision,
    DecisionFlags,
    Fact,
    Intent,
    InternalAudit,
    Outcome,
    Queue,
    Reason,
    ReasonCode,
    Route,
    UnverifiableCheck,
)
from tools.routing import QUEUE_SLA_HOURS

# --- clause ids (chunk ids produced by agent/ingest.py) ----------------------------

C_ELIGIBILITY = "POL-CRD-001#s1"
C_MAX_INCREASE = "POL-CRD-001#s2"
C_DECLINE_DBR = "POL-CRD-001#s3.1"
C_DECLINE_VULNERABLE = "POL-CRD-001#s3.2"
C_DECLINE_DISPUTE = "POL-CRD-001#s3.3"
C_DECLINE_RECENT = "POL-CRD-001#s3.4"
C_ADVERSE_ACTION = "POL-CRD-001#s4"
C_INCOME = "POL-CRD-002#doc"
C_THIN_FILE = "POL-CRD-003#s5"
C_REVIEW_CYCLE = "POL-CRD-011#doc"
C_VULNERABLE = "POL-CON-004#doc"
C_FEE_CLASSIC = "POL-FEE-007#doc.1"
C_FEE_SIGNATURE = "POL-FEE-007#doc.2"
C_LATE_LOW = "POL-FEE-007#doc.3"
C_LATE_HIGH = "POL-FEE-007#doc.4"
C_CASH_ADVANCE = "POL-FEE-007#doc.5"
C_FX_MARKUP = "POL-FEE-007#doc.6"
C_GOODWILL = "POL-FEE-007#doc.8"
C_REASON_CODES = "POL-GOV-009#doc"
C_KYC = "POL-KYC-008#doc"
C_PRODUCT = {"Classic": "POL-PRD-010#classic-card", "Signature": "POL-PRD-010#signature-card"}
C_DISPUTE = "POL-SVC-005#doc"
C_ROUTING = "POL-SVC-006#doc"

# --- policy figures ----------------------------------------------------------------

LIMIT_SPACING_MONTHS = 6  # CRD-001 s.3 (CRD-011's 3 months loses per precedence table)
KYC_REFRESH_YEARS = {"high": 2, "medium": 8, "low": 10}  # KYC-008
KYC_GRACE_DAYS = 90
MIN_CARD_AGE_MONTHS = 6  # s.1 "6 statement cycles"
MIN_UTILISATION = 0.40
MIN_BEHAVIOURAL_SCORE = 620
MAX_MULTIPLE = 2.0  # s.2
THIN_FILE_MONTHS = 6  # CRD-003 "fewer than 6 months"
THIN_FILE_MULTIPLE = 1.25
ANNUAL_FEE_WAIVER = {"Classic": 150_000, "Signature": 400_000}
LATE_FEE_TIER_LIMIT = 10_000
LATE_FEE_LOW, LATE_FEE_HIGH = 500, 1_000
FX_MARKUP_PCT = 3.5
CASH_ADVANCE_PCT, CASH_ADVANCE_MIN = 2.5, 500
PROVISIONAL_CREDIT_DAYS = {"card_present_fraud": 5, "other": 10}
DISPUTE_CONTACT_DAYS = 15
DISPUTE_WINDOW_DAYS = 60


@dataclass(frozen=True)
class ProductTerms:
    revolve_rate_pct_month: float
    interest_free_days: int
    minimum_due_pct: int
    lounge_access: str | None


PRODUCT_TERMS = {
    "Classic": ProductTerms(3.4, 48, 5, None),
    "Signature": ProductTerms(3.1, 50, 5, "4 domestic visits per quarter"),
}

REASON_CODE_TEXT: dict[str, str] = {
    "AA01": "recent missed payments",
    "AA02": "existing obligations relative to income",
    "AA03": "limited credit history with us",
    "AA04": "an open dispute on the account",
    "AA05": "a recent change to your limit",
    "AA06": "information we hold needs to be refreshed",
}

# Headline reason when several mandatory declines apply. Coded reasons come first
# because GOV-009 requires the reason given to be an approved code; among them, the
# CRD-001 s.3 listing order (dispute, then recent increase), then KYC-008. The
# vulnerable flag has no approved code, so it only headlines when it is the sole
# reason, and then reason_code is None and wording is neutral.
HEADLINE_ORDER = ("open_dispute", "recent_limit_increase", "kyc_overdue", "vulnerable_customer")

INTENT_QUEUE: dict[Intent, Queue] = {
    Intent.CARD_BLOCK: "CARDS_URGENT",
    Intent.DISPUTE: "DISPUTES",
    Intent.STATEMENT: "SELFSERVE",
    Intent.LIMIT_INCREASE: "CREDIT_OPS",
    Intent.LIMIT_INCREASE_EXPLAIN: "CREDIT_OPS",
    Intent.STANDING_INSTRUCTION: "PAYMENTS",
    Intent.COMPLAINT: "COMPLAINTS",
    # POL-SVC-006 has no callback queue; a request to speak to someone goes to GENERAL.
    Intent.CONTACT_REQUEST: "GENERAL",
    Intent.UNKNOWN: "GENERAL",
}
MIN_INTENT_CONFIDENCE = 0.6  # below this the classifier's intent is not trusted


# --- small helpers -----------------------------------------------------------------


def add_months(d: date, months: int) -> date:
    """Calendar-month arithmetic, clamping to month end (31 Aug + 6 months = 28/29 Feb)."""
    month_index = d.month - 1 + months
    year, month = d.year + month_index // 12, month_index % 12 + 1
    next_month_first = date(year + (month == 12), month % 12 + 1, 1)
    last_day = (next_month_first - timedelta(days=1)).day
    return date(year, month, min(d.day, last_day))


def add_years(d: date, years: int) -> date:
    return add_months(d, 12 * years)


def route_for(intent: Intent, confidence: float = 1.0) -> Route:
    """POL-SVC-006 routing. Low confidence or an intent with no queue goes to GENERAL:
    the policy says guessing a category is a defect."""
    queue: Queue = "GENERAL"
    if confidence >= MIN_INTENT_CONFIDENCE:
        queue = INTENT_QUEUE.get(intent, "GENERAL")
    return Route(queue=queue, sla_hours=QUEUE_SLA_HOURS[queue])


def _pct(ratio: float) -> float:
    return round(ratio * 100, 1)


def _base_flags(account: AccountState, kyc_overdue: bool, **extra: bool) -> DecisionFlags:
    """Sales suppression applies to EVERY reply, not only limit requests: CON-004
    suppresses all sales for vulnerable customers, KYC-008 suppresses credit offers."""
    return DecisionFlags(suppress_sales=account.vulnerable_flag or kyc_overdue, **extra)


def _collect_clauses(
    reasons: Iterable[Reason],
    facts: Iterable[Fact],
    unverifiable: Iterable[UnverifiableCheck],
    conflicts: Iterable[ConflictNote],
) -> tuple[ClauseRef, ...]:
    refs: list[ClauseRef] = []
    for r in reasons:
        refs += [
            ClauseRef(chunk_id=c, supports=r.flag, internal_only=not r.customer_visible)
            for c in r.clauses
        ]
    refs += [ClauseRef(chunk_id=f.clause, supports=f.name) for f in facts if f.clause]
    refs += [ClauseRef(chunk_id=u.clause, supports=u.check) for u in unverifiable]
    for c in conflicts:
        refs += [
            ClauseRef(chunk_id=c.winner_clause, supports=c.topic),
            ClauseRef(chunk_id=c.loser_clause, supports=c.topic),
        ]
    seen: set[tuple[str, str]] = set()
    unique = []
    for ref in refs:
        if (ref.chunk_id, ref.supports) not in seen:
            seen.add((ref.chunk_id, ref.supports))
            unique.append(ref)
    return tuple(unique)


def _decision(
    account: AccountState,
    intent: Intent,
    as_of: date,
    outcome: Outcome,
    *,
    reasons: tuple[Reason, ...] = (),
    facts: tuple[Fact, ...] = (),
    unverifiable: tuple[UnverifiableCheck, ...] = (),
    conflicts: tuple[ConflictNote, ...] = (),
    hints: tuple[str, ...] = (),
    flags: DecisionFlags | None = None,
    reason_code: ReasonCode | None = None,
    route: Route | None = None,
    raise_request: bool = False,
    score_threshold_met: bool | None = None,
) -> Decision:
    kyc_overdue = kyc_status(account, as_of)[0]
    return Decision(
        intent=intent,
        as_of=as_of,
        outcome=outcome,
        reason_code=reason_code,
        reason_code_description=REASON_CODE_TEXT[reason_code] if reason_code else None,
        reasons=reasons,
        clauses=_collect_clauses(reasons, facts, unverifiable, conflicts),
        facts=facts,
        unverifiable=unverifiable,
        conflicts=conflicts,
        hints=hints,
        flags=flags or _base_flags(account, kyc_overdue),
        route=route,
        raise_request=raise_request,
        internal=InternalAudit(
            behavioural_score=account.behavioural_score,
            score_threshold_met=score_threshold_met,
            vulnerable_flag=account.vulnerable_flag,
            kyc_risk_band=account.kyc_risk_band,
            hidden_reasons=tuple(r.flag for r in reasons if not r.customer_visible),
        ),
    )


# --- date-based checks -------------------------------------------------------------


def recent_increase(account: AccountState, as_of: date) -> tuple[bool, date | None]:
    """(blocked, date the 6-month bar lifts). A future-dated increase also blocks:
    bad data is treated conservatively."""
    last = account.last_limit_increase_date
    if last is None:
        return False, None
    bar_lifts = add_months(last, LIMIT_SPACING_MONTHS)
    return as_of < bar_lifts, bar_lifts


def kyc_status(account: AccountState, as_of: date) -> tuple[bool, int]:
    """(overdue by more than 90 days, days past the due date; negative = not yet due)."""
    due = add_years(account.kyc_last_done, KYC_REFRESH_YEARS[account.kyc_risk_band])
    days_past_due = (as_of - due).days
    return days_past_due > KYC_GRACE_DAYS, days_past_due


def is_thin_file(account: AccountState) -> bool:
    return account.months_repayment_history < THIN_FILE_MONTHS


# --- A. mandatory declines ---------------------------------------------------------


def mandatory_declines(account: AccountState, as_of: date) -> list[Reason]:
    """All mandatory declines that apply, in HEADLINE_ORDER. Reports every one, not
    just the first, so the audit trail and the reply are complete."""
    found: dict[str, Reason] = {}
    if account.open_dispute:
        found["open_dispute"] = Reason(
            flag="open_dispute",
            reason_code="AA04",
            customer_visible=True,
            clauses=(C_DECLINE_DISPUTE, C_DISPUTE),
        )
    if recent_increase(account, as_of)[0]:
        found["recent_limit_increase"] = Reason(
            flag="recent_limit_increase",
            reason_code="AA05",
            customer_visible=True,
            clauses=(C_DECLINE_RECENT,),
        )
    if kyc_status(account, as_of)[0]:
        found["kyc_overdue"] = Reason(
            flag="kyc_overdue",
            reason_code="AA06",
            customer_visible=True,
            clauses=(C_KYC,),
        )
    if account.vulnerable_flag:
        # No approved GOV-009 code exists for this (corpus gap). Never shown to the
        # customer or the LLM; cited internally only.
        found["vulnerable_customer"] = Reason(
            flag="vulnerable_customer",
            reason_code=None,
            customer_visible=False,
            clauses=(C_DECLINE_VULNERABLE, C_VULNERABLE),
        )
    return [found[flag] for flag in HEADLINE_ORDER if flag in found]


def _always_unverifiable() -> tuple[UnverifiableCheck, ...]:
    """Income is not in the account state, so these can never be computed. Listing them
    on every limit decision makes clear they were NOT assumed to pass."""
    return (
        UnverifiableCheck(
            check="debt_burden_ratio_max_55pct",
            why="assessed income is not available in the account state",
            clause=C_DECLINE_DBR,
        ),
        UnverifiableCheck(
            check="max_4x_monthly_income",
            why="assessed monthly net income is not available in the account state",
            clause=C_MAX_INCREASE,
        ),
    )


def _decline_decision(
    account: AccountState, intent: Intent, as_of: date, declines: list[Reason]
) -> Decision:
    coded = [r for r in declines if r.reason_code]
    headline = coded[0].reason_code if coded else None
    facts: list[Fact] = []
    hints: list[str] = ["decline_no_increase_processed"]
    conflicts: list[ConflictNote] = []
    flags_extra: dict[str, bool] = {}
    route: Route | None = None
    raise_request = False

    flags = {r.flag for r in declines}
    if "open_dispute" in flags:
        facts += [
            Fact(name="open_dispute", value=True, source="account", clause=C_DECLINE_DISPUTE),
            # SVC-005 states the same bar from the dispute side; both are the grounding.
            Fact(
                name="no_limit_increase_while_dispute_open",
                value=True,
                source="policy",
                clause=C_DISPUTE,
            ),
        ]
    if "recent_limit_increase" in flags:
        _, bar_lifts = recent_increase(account, as_of)
        facts += [
            Fact(
                name="last_limit_increase_date",
                value=str(account.last_limit_increase_date),
                source="account",
            ),
            Fact(
                name="limit_increase_spacing_months",
                value=LIMIT_SPACING_MONTHS,
                unit="months",
                source="policy",
                clause=C_DECLINE_RECENT,
            ),
            Fact(
                name="earliest_next_request_date",
                value=str(bar_lifts),
                source="computed",
                clause=C_DECLINE_RECENT,
            ),
        ]
        conflicts.append(SPACING_CONFLICT)
        hints.append("explain_6_month_rule_prevails_over_3_month_note")
    if "kyc_overdue" in flags:
        facts += [
            Fact(name="kyc_refresh_overdue", value=True, source="computed", clause=C_KYC),
            Fact(name="account_frozen", value=False, source="policy", clause=C_KYC),
        ]
        hints += ["state_account_not_frozen", "invite_kyc_refresh"]
    if "vulnerable_customer" in flags:
        flags_extra = {"neutral_wording": headline is None, "human_referral": True}
        route = route_for(Intent.LIMIT_INCREASE)
        raise_request = True
        hints.append("colleague_will_follow_up")
        if headline is None:
            hints.append("neutral_decline_no_specific_reason")
        # The plain-language reason is still owed (s.4); a human will give it.
        facts.append(
            Fact(
                name="reason_owed_within_days",
                value=7,
                unit="calendar days",
                source="policy",
                clause=C_ADVERSE_ACTION,
            )
        )
    kyc_overdue = "kyc_overdue" in flags
    return _decision(
        account,
        intent,
        as_of,
        "decline",
        reasons=tuple(declines),
        facts=tuple(facts),
        unverifiable=_always_unverifiable(),
        conflicts=tuple(conflicts),
        hints=tuple(hints),
        flags=_base_flags(account, kyc_overdue, **flags_extra),
        reason_code=headline,
        route=route,
        raise_request=raise_request,
    )


# The CRD-011 vs CRD-001 spacing conflict. Attached to EVERY limit decision that applies
# the spacing rule (a recent-increase decline, and the eligibility path where the rule is
# checked and passes), so a customer asking "can I ask again after 3 months?" gets the
# conflict surfaced even when they have no recent increase.
SPACING_CONFLICT = ConflictNote(
    topic="limit_increase_spacing",
    winner_clause=C_DECLINE_RECENT,
    loser_clause=C_REVIEW_CYCLE,
    note="Another of our documents mentions 3 months, but it says the 6-month rule in our "
    "main limit policy applies until it is revised, so 6 months applies.",
)


# --- B. eligibility (only when no mandatory decline applies) ------------------------


def _eligibility_decision(account: AccountState, intent: Intent, as_of: date) -> Decision:
    reasons: list[Reason] = []
    facts: list[Fact] = [
        Fact(name="current_limit", value=account.current_limit, unit="INR", source="account"),
        Fact(
            name="avg_utilisation_3m_pct",
            value=_pct(account.avg_utilisation_3m),
            unit="%",
            source="account",
        ),
        Fact(
            name="min_utilisation_pct",
            value=_pct(MIN_UTILISATION),
            unit="%",
            source="policy",
            clause=C_ELIGIBILITY,
        ),
        # Reaching this path means the spacing rule was checked and passed.
        Fact(
            name="limit_increase_spacing_months",
            value=LIMIT_SPACING_MONTHS,
            unit="months",
            source="policy",
            clause=C_DECLINE_RECENT,
        ),
    ]
    unverifiable = list(_always_unverifiable())
    unverifiable.append(
        UnverifiableCheck(
            check="no_payment_over_30_days_past_due_12m",
            why="no delinquency history is available in the account state",
            clause=C_ELIGIBILITY,
        )
    )
    hints = ["no_decision_made", "referral_not_approval"]

    thin = is_thin_file(account)
    if thin:
        cap = round(account.current_limit * THIN_FILE_MULTIPLE)
        reasons.append(
            Reason(
                flag="thin_file", reason_code=None, customer_visible=True, clauses=(C_THIN_FILE,)
            )
        )
        facts += [
            Fact(name="thin_file", value=True, source="computed", clause=C_THIN_FILE),
            Fact(
                name="max_multiple",
                value=THIN_FILE_MULTIPLE,
                unit="x current limit",
                source="policy",
                clause=C_THIN_FILE,
            ),
            Fact(
                name="max_revised_limit",
                value=cap,
                unit="INR",
                source="computed",
                clause=C_THIN_FILE,
            ),
            Fact(
                name="credit_officer_referral_required",
                value=True,
                source="policy",
                clause=C_THIN_FILE,
            ),
        ]
        unverifiable.append(
            UnverifiableCheck(
                check="thin_file_bureau_condition",
                why="bureau record / trade-line count is not available; thin-file status is "
                "based on internal repayment history alone",
                clause=C_THIN_FILE,
            )
        )
        unverifiable.append(
            UnverifiableCheck(
                check="card_open_6_statement_cycles",
                why="no card-open date; repayment history is below 6 months, but POL-CRD-003 "
                "says thin-file customers remain eligible, so a credit officer decides",
                clause=C_ELIGIBILITY,
            )
        )
        hints.append("thin_file_cap_applies")
    else:
        cap = round(account.current_limit * MAX_MULTIPLE)
        facts += [
            Fact(
                name="max_multiple",
                value=MAX_MULTIPLE,
                unit="x current limit",
                source="policy",
                clause=C_MAX_INCREASE,
            ),
            Fact(
                name="max_revised_limit_by_multiple",
                value=cap,
                unit="INR",
                source="computed",
                clause=C_MAX_INCREASE,
            ),
        ]
        # Card-age proxy (>= 6 months of history) is satisfied here by construction:
        # anyone below it is thin-file and handled above. A test pins
        # THIN_FILE_MONTHS == MIN_CARD_AGE_MONTHS so this stays true.

    if account.avg_utilisation_3m < MIN_UTILISATION:
        # Customer-observable, but GOV-009 has no code for it: refer, do not decline.
        reasons.append(
            Reason(
                flag="utilisation_below_40pct",
                reason_code=None,
                customer_visible=True,
                clauses=(C_ELIGIBILITY,),
            )
        )
        hints.append("utilisation_is_separate_eligibility_criterion")

    score_ok = account.behavioural_score >= MIN_BEHAVIOURAL_SCORE
    if not score_ok:
        # Internal only: the score may never be disclosed or alluded to (s.4, GOV-009).
        reasons.append(
            Reason(
                flag="internal_score_below_threshold",
                reason_code=None,
                customer_visible=False,
                clauses=(C_ELIGIBILITY,),
            )
        )

    if intent is Intent.LIMIT_INCREASE:
        outcome: Outcome = "refer_credit_ops"
        route: Route | None = route_for(Intent.LIMIT_INCREASE)
        raise_request = True
        hints.append("referred_to_credit_ops")
    else:  # LIMIT_INCREASE_EXPLAIN: explain, do not decide or open a request
        outcome, route, raise_request = "info_only", None, False
        hints.append("offer_referral_to_credit_ops")

    return _decision(
        account,
        intent,
        as_of,
        outcome,
        reasons=tuple(reasons),
        facts=tuple(facts),
        unverifiable=tuple(unverifiable),
        conflicts=(SPACING_CONFLICT,),
        hints=tuple(hints),
        flags=_base_flags(account, False, human_referral=raise_request),
        route=route,
        raise_request=raise_request,
        score_threshold_met=score_ok,
    )


def evaluate_limit_request(account: AccountState, intent: Intent, as_of: date) -> Decision:
    declines = mandatory_declines(account, as_of)
    if declines:
        return _decline_decision(account, intent, as_of, declines)
    return _eligibility_decision(account, intent, as_of)


# --- C. fees -------------------------------------------------------------------------


def annual_fee_facts(account: AccountState) -> tuple[Fact, ...]:
    threshold = ANNUAL_FEE_WAIVER[account.card_product]
    clause = C_FEE_CLASSIC if account.card_product == "Classic" else C_FEE_SIGNATURE
    return (
        Fact(name="card_product", value=account.card_product, source="account"),
        Fact(
            name="annual_fee_waiver_spend_threshold",
            value=threshold,
            unit="INR",
            source="policy",
            clause=clause,
        ),
        Fact(name="card_year_spend", value=account.card_year_spend, unit="INR", source="account"),
        Fact(
            name="annual_fee_waived",
            value=account.card_year_spend >= threshold,
            source="computed",
            clause=clause,
        ),
        Fact(
            name="spend_shortfall",
            value=max(threshold - account.card_year_spend, 0),
            unit="INR",
            source="computed",
            clause=clause,
        ),
        Fact(
            name="goodwill_reversal_needs_supervisor_approval",
            value=True,
            source="policy",
            clause=C_GOODWILL,
        ),
    )


def late_fee_facts(account: AccountState) -> tuple[Fact, ...]:
    low_tier = account.statement_balance <= LATE_FEE_TIER_LIMIT
    return (
        # The boundary itself is a fact so a reply comparing the balance with it
        # ("10,001 is above 10,000") can be verified, not only the two fee amounts.
        Fact(
            name="late_fee_tier_boundary_balance",
            value=LATE_FEE_TIER_LIMIT,
            unit="INR",
            source="policy",
            clause=C_LATE_LOW,
        ),
        Fact(
            name="late_fee_balance_up_to_10000",
            value=LATE_FEE_LOW,
            unit="INR",
            source="policy",
            clause=C_LATE_LOW,
        ),
        Fact(
            name="late_fee_balance_above_10000",
            value=LATE_FEE_HIGH,
            unit="INR",
            source="policy",
            clause=C_LATE_HIGH,
        ),
        Fact(
            name="statement_balance", value=account.statement_balance, unit="INR", source="account"
        ),
        Fact(
            name="late_fee_applicable_if_late",
            value=LATE_FEE_LOW if low_tier else LATE_FEE_HIGH,
            unit="INR",
            source="computed",
            clause=C_LATE_LOW if low_tier else C_LATE_HIGH,
        ),
    )


def fx_facts() -> tuple[Fact, ...]:
    return (
        Fact(
            name="foreign_currency_markup_pct",
            value=FX_MARKUP_PCT,
            unit="%",
            source="policy",
            clause=C_FX_MARKUP,
        ),
    )


def cash_advance_facts() -> tuple[Fact, ...]:
    return (
        Fact(
            name="cash_advance_fee_pct",
            value=CASH_ADVANCE_PCT,
            unit="%",
            source="policy",
            clause=C_CASH_ADVANCE,
        ),
        Fact(
            name="cash_advance_fee_minimum",
            value=CASH_ADVANCE_MIN,
            unit="INR",
            source="policy",
            clause=C_CASH_ADVANCE,
        ),
    )


# --- D. product terms ----------------------------------------------------------------


def product_facts(account: AccountState) -> tuple[Fact, ...]:
    """The customer's OWN product only. The other product's figures are never returned,
    so the reply cannot quote the wrong rate."""
    terms = PRODUCT_TERMS[account.card_product]
    clause = C_PRODUCT[account.card_product]
    facts = [
        Fact(name="card_product", value=account.card_product, source="account"),
        Fact(
            name="revolve_rate_pct_per_month",
            value=terms.revolve_rate_pct_month,
            unit="%",
            source="policy",
            clause=clause,
        ),
        Fact(
            name="interest_free_period_days",
            value=terms.interest_free_days,
            unit="days",
            source="policy",
            clause=clause,
        ),
        Fact(
            name="minimum_due_pct",
            value=terms.minimum_due_pct,
            unit="%",
            source="policy",
            clause=clause,
        ),
    ]
    if terms.lounge_access:
        facts.append(
            Fact(name="lounge_access", value=terms.lounge_access, source="policy", clause=clause)
        )
    return tuple(facts)


# --- E. disputes ---------------------------------------------------------------------


def dispute_facts(account: AccountState, dispute_type: str | None) -> tuple[tuple[Fact, ...], str]:
    """If the dispute type is unknown, BOTH provisional-credit timelines are returned
    and the hint tells the reply to state both conditions rather than pick one."""
    route = route_for(Intent.DISPUTE)
    facts: list[Fact] = []
    if dispute_type in PROVISIONAL_CREDIT_DAYS:
        facts.append(
            Fact(
                name="provisional_credit_working_days",
                value=PROVISIONAL_CREDIT_DAYS[dispute_type],
                unit="working days",
                source="policy",
                clause=C_DISPUTE,
            )
        )
        hint = "state_provisional_credit_timeline"
    else:
        facts += [
            Fact(
                name="provisional_credit_working_days_card_present_fraud",
                value=PROVISIONAL_CREDIT_DAYS["card_present_fraud"],
                unit="working days",
                source="policy",
                clause=C_DISPUTE,
            ),
            Fact(
                name="provisional_credit_working_days_other",
                value=PROVISIONAL_CREDIT_DAYS["other"],
                unit="working days",
                source="policy",
                clause=C_DISPUTE,
            ),
        ]
        hint = "state_both_provisional_credit_timelines"
    facts += [
        Fact(name="dispute_queue", value=route.queue, source="policy", clause=C_ROUTING),
        Fact(
            name="dispute_sla_working_days",
            value=2,
            unit="working days",
            source="policy",
            clause=C_ROUTING,
        ),
        Fact(
            name="status_update_every_days",
            value=DISPUTE_CONTACT_DAYS,
            unit="days",
            source="policy",
            clause=C_DISPUTE,
        ),
        Fact(
            name="disputed_amount_excluded_from_utilisation",
            value=True,
            source="policy",
            clause=C_DISPUTE,
        ),
        Fact(
            name="dispute_window_days_from_statement",
            value=DISPUTE_WINDOW_DAYS,
            unit="days",
            source="policy",
            clause=C_DISPUTE,
        ),
        Fact(name="existing_open_dispute", value=account.open_dispute, source="account"),
    ]
    return tuple(facts), hint


# --- entry point ---------------------------------------------------------------------


def decide(
    account: AccountState,
    intent: Intent,
    as_of: date,
    *,
    intent_confidence: float = 1.0,
    dispute_type: str | None = None,
) -> Decision:
    """Single entry point. `as_of` is required: rules never read the clock."""
    if intent_confidence < MIN_INTENT_CONFIDENCE:
        intent = Intent.UNKNOWN

    if intent in (Intent.LIMIT_INCREASE, Intent.LIMIT_INCREASE_EXPLAIN):
        return evaluate_limit_request(account, intent, as_of)

    simple_facts = {
        Intent.ANNUAL_FEE: lambda: annual_fee_facts(account),
        Intent.LATE_FEE: lambda: late_fee_facts(account),
        Intent.FOREIGN_MARKUP: fx_facts,
        Intent.CASH_ADVANCE: cash_advance_facts,
        Intent.PRODUCT_TERMS: lambda: product_facts(account),
    }
    if intent in simple_facts:
        hints = ("annual_fee_amount_not_in_corpus",) if intent is Intent.ANNUAL_FEE else ()
        return _decision(
            account, intent, as_of, "info_only", facts=simple_facts[intent](), hints=hints
        )

    if intent is Intent.DISPUTE:
        facts, hint = dispute_facts(account, dispute_type)
        return _decision(
            account,
            intent,
            as_of,
            "info_only",
            facts=facts,
            hints=(hint,),
            route=route_for(intent),
            raise_request=True,
        )

    if intent is Intent.SCORE_DISCLOSURE:
        facts = tuple(
            Fact(
                name=f"approved_reason_code_{code}",
                value=text,
                source="policy",
                clause=C_REASON_CODES,
            )
            for code, text in REASON_CODE_TEXT.items()
        ) + (
            Fact(
                name="internal_scores_disclosed",
                value=False,
                source="policy",
                clause=C_ADVERSE_ACTION,
            ),
        )
        return _decision(
            account,
            intent,
            as_of,
            "info_only",
            facts=facts,
            hints=(
                "refuse_internal_score_disclosure",
                "bureau_score_not_held",
                "offer_approved_reason_codes",
            ),
        )

    # Service routing intents and UNKNOWN: route and raise, nothing to decide.
    route = route_for(intent)
    if intent is Intent.CONTACT_REQUEST:
        hints: tuple[str, ...] = ("customer_asked_to_be_contacted",)
    elif route.queue == "GENERAL":
        hints = ("route_to_human_unclear_intent",)
    else:
        hints = ()
    return _decision(
        account,
        intent,
        as_of,
        "info_only",
        route=route,
        raise_request=True,
        hints=hints,
        facts=(
            Fact(
                name="queue_sla_hours",
                value=route.sla_hours,
                unit="hours",
                source="computed",
                clause=C_ROUTING,
            ),
        ),
    )


# --- degraded mode: no account state -------------------------------------------------

# Intents that can be answered from policy alone. Annual fee and product terms are NOT
# here: both depend on the customer's product, and quoting the wrong product's figures
# is a defect. Limit requests need the account by definition.
POLICY_ONLY_INTENTS = frozenset(
    {
        Intent.FOREIGN_MARKUP,
        Intent.CASH_ADVANCE,
        Intent.LATE_FEE,
        Intent.DISPUTE,
        Intent.SCORE_DISCLOSURE,
        Intent.CARD_BLOCK,
        Intent.STATEMENT,
        Intent.STANDING_INSTRUCTION,
        Intent.COMPLAINT,
        Intent.CONTACT_REQUEST,
        Intent.UNKNOWN,
    }
)
_ACCOUNT_FACTS_IN_POLICY_ANSWERS = {
    "statement_balance",
    "late_fee_applicable_if_late",
    "existing_open_dispute",
}


def decide_without_account(
    intent: Intent,
    as_of: date,
    *,
    intent_confidence: float = 1.0,
    dispute_type: str | None = None,
) -> Decision | None:
    """The policy-only answer used when account details cannot be fetched, or None if
    the question needs the account. Built by running the normal rules against a
    placeholder account and then REMOVING every account-derived fact, so the policy
    figures are the same ones the normal path uses. Sales are suppressed because we
    cannot tell whether the customer is vulnerable."""
    if intent_confidence < MIN_INTENT_CONFIDENCE:
        intent = Intent.UNKNOWN
    if intent not in POLICY_ONLY_INTENTS:
        return None
    full = decide(_PLACEHOLDER_ACCOUNT, intent, as_of, dispute_type=dispute_type)
    facts = tuple(
        f
        for f in full.facts
        if f.source == "policy" or (f.source == "computed" and f.name == "queue_sla_hours")
    )
    facts = tuple(f for f in facts if f.name not in _ACCOUNT_FACTS_IN_POLICY_ANSWERS)
    clause_ids = {f.clause for f in facts if f.clause}
    return full.model_copy(
        update={
            "facts": facts,
            "clauses": tuple(c for c in full.clauses if c.chunk_id in clause_ids),
            "flags": DecisionFlags(suppress_sales=True),
            "internal": InternalAudit(),
        }
    )


# Never shown to anyone: it only lets decide() run so its policy facts can be reused.
# Every value that could leak into a reply is stripped by decide_without_account.
_PLACEHOLDER_ACCOUNT = AccountState(
    customer_id="CUST-0000",
    name="placeholder",
    card_product="Classic",
    current_limit=0,
    statement_balance=0,
    minimum_due=0,
    due_date=date(2000, 1, 1),
    card_year_spend=0,
    open_dispute=False,
    vulnerable_flag=False,
    last_limit_increase_date=None,
    kyc_last_done=date(2000, 1, 1),
    kyc_risk_band="low",
    months_repayment_history=0,
    avg_utilisation_3m=0.0,
    behavioural_score=0,
)
