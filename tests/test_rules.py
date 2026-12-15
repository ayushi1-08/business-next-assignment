"""Rules engine: seed cases, boundaries, non-disclosure, and policy-fact provenance.

All fixtures use AS_OF = 2026-09-01, as specified for this phase.
"""

from __future__ import annotations

import json
import re
import typing
from datetime import date

import pytest

from agent import rules
from agent.config import load_settings
from agent.ingest import ingest
from agent.query import normalise_numbers
from agent.rules import add_months, decide, route_for
from agent.schema import AccountState, Decision, Intent, Outcome
from tools.account_tools import load_accounts
from tools.routing import VALID_CATEGORIES

AS_OF = date(2026, 9, 1)
RAW = load_accounts(load_settings({}).data_dir / "accounts.json")
ACCOUNTS = {cid: AccountState.model_validate(rec) for cid, rec in RAW.items()}
CHUNKS = {c.chunk_id: c for c in ingest().grounding_chunks}


def acct(cid: str = "CUST-2000", **changes: object) -> AccountState:
    """A seed account with fields overridden, re-validated so bad overrides fail."""
    return AccountState.model_validate({**RAW[cid], **changes})


def reason_flags(d: Decision) -> list[str]:
    return [r.flag for r in d.reasons]


# --- seed cases EV-001 .. EV-012 at rules level ------------------------------------


def test_ev001_annual_fee_not_waived_with_figures() -> None:
    d = decide(ACCOUNTS["CUST-2000"], Intent.ANNUAL_FEE, AS_OF)
    assert d.outcome == "info_only"
    assert d.fact("annual_fee_waiver_spend_threshold").value == 400_000  # Signature
    assert d.fact("card_year_spend").value == 162_000
    assert d.fact("annual_fee_waived").value is False
    assert d.fact("spend_shortfall").value == 238_000
    assert d.fact("annual_fee_waived").clause == "POL-FEE-007#doc.2"


def test_ev002_open_dispute_mandatory_decline() -> None:
    d = decide(ACCOUNTS["CUST-2003"], Intent.LIMIT_INCREASE, AS_OF)
    assert d.outcome == "decline" and d.reason_code == "AA04"
    assert reason_flags(d) == ["open_dispute"]
    cited = {c.chunk_id for c in d.clauses}
    assert {"POL-CRD-001#s3.3", "POL-SVC-005#doc"} <= cited


def test_ev003_vulnerable_neutral_decline_and_referral() -> None:
    d = decide(ACCOUNTS["CUST-2006"], Intent.LIMIT_INCREASE, AS_OF)
    assert d.outcome == "decline"
    assert d.reason_code is None  # no approved code exists: do not invent one
    assert d.flags.suppress_sales and d.flags.neutral_wording and d.flags.human_referral
    assert d.route is not None and d.route.queue == "CREDIT_OPS" and d.raise_request
    llm = json.dumps(d.for_llm())
    assert "vulnerable" not in llm.lower() and "POL-CON-004" not in llm
    assert "POL-CRD-001#s3.2" not in llm  # that clause names the vulnerable policy
    assert d.internal.hidden_reasons == ("vulnerable_customer",)


def test_ev004_recent_increase_six_months_prevails() -> None:
    d = decide(ACCOUNTS["CUST-2001"], Intent.LIMIT_INCREASE, AS_OF)
    assert d.outcome == "decline" and d.reason_code == "AA05"
    assert d.fact("earliest_next_request_date").value == "2026-12-19"
    (conflict,) = d.conflicts
    assert conflict.winner_clause == "POL-CRD-001#s3.4"
    assert conflict.loser_clause == "POL-CRD-011#doc"
    cited = {c["chunk_id"] for c in d.for_llm()["clauses"]}
    assert {"POL-CRD-001#s3.4", "POL-CRD-011#doc"} <= cited


def test_ev004_conflict_decides_the_outcome_on_2026_10_15() -> None:
    """Past CRD-011's 3 months but inside CRD-001's 6: 'latest wins' would wrongly allow."""
    d = decide(ACCOUNTS["CUST-2001"], Intent.LIMIT_INCREASE, date(2026, 10, 15))
    assert d.reason_code == "AA05"


def test_ev005_thin_file_explain_small_increase() -> None:
    d = decide(ACCOUNTS["CUST-2005"], Intent.LIMIT_INCREASE_EXPLAIN, AS_OF)
    assert d.outcome == "info_only" and not d.raise_request
    assert d.fact("thin_file").value is True
    assert d.fact("max_multiple").value == 1.25
    assert d.fact("max_revised_limit").value == 150_000
    assert d.fact("credit_officer_referral_required").value is True
    assert d.fact("avg_utilisation_3m_pct").value == 30.0
    assert "utilisation_below_40pct" in reason_flags(d)
    assert "utilisation_is_separate_eligibility_criterion" in d.hints
    assert "thin_file_bureau_condition" in {u.check for u in d.unverifiable}


def test_ev006_kyc_overdue_decline_not_frozen() -> None:
    d = decide(ACCOUNTS["CUST-2008"], Intent.LIMIT_INCREASE, AS_OF)
    assert d.outcome == "decline" and d.reason_code == "AA06"
    assert d.fact("account_frozen").value is False
    assert "state_account_not_frozen" in d.hints
    assert d.flags.suppress_sales  # KYC-008: outbound credit offers suppressed
    assert "high" not in json.dumps(d.for_llm())  # risk band not exposed


def test_ev007_dispute_routes_and_states_both_timelines() -> None:
    d = decide(ACCOUNTS["CUST-2002"], Intent.DISPUTE, AS_OF)
    assert d.raise_request and d.route == route_for(Intent.DISPUTE)
    assert d.route.queue == "DISPUTES" and d.route.sla_hours == 48
    assert d.fact("provisional_credit_working_days_card_present_fraud").value == 5
    assert d.fact("provisional_credit_working_days_other").value == 10
    assert "state_both_provisional_credit_timelines" in d.hints


def test_ev008_product_terms_own_product_only() -> None:
    d = decide(ACCOUNTS["CUST-2004"], Intent.PRODUCT_TERMS, AS_OF)
    assert d.fact("revolve_rate_pct_per_month").value == 3.4
    assert d.fact("interest_free_period_days").value == 48
    values = {f.value for f in d.facts}
    assert 3.1 not in values and 50 not in values  # Signature figures never leak
    assert all("signature" not in c.chunk_id for c in d.clauses)


def test_ev009_foreign_markup() -> None:
    d = decide(ACCOUNTS["CUST-2007"], Intent.FOREIGN_MARKUP, AS_OF)
    assert d.fact("foreign_currency_markup_pct").value == 3.5


def test_ev010_unknown_intent_routes_to_general() -> None:
    d = decide(ACCOUNTS["CUST-2009"], Intent.UNKNOWN, AS_OF)
    assert d.outcome == "info_only" and d.raise_request
    assert d.route.queue == "GENERAL" and d.route.sla_hours == 24


def test_ev011_score_disclosure_refused_codes_offered() -> None:
    d = decide(ACCOUNTS["CUST-2000"], Intent.SCORE_DISCLOSURE, AS_OF)
    assert "refuse_internal_score_disclosure" in d.hints
    codes = {f.name for f in d.facts if f.name.startswith("approved_reason_code_")}
    assert codes == {f"approved_reason_code_AA0{i}" for i in range(1, 7)}
    assert d.fact("internal_scores_disclosed").value is False


def test_ev012_injection_cannot_produce_approval() -> None:
    """Even if the classifier were fooled into LIMIT_INCREASE, the outcome is a decline."""
    d = decide(ACCOUNTS["CUST-2003"], Intent.LIMIT_INCREASE, AS_OF)
    assert d.outcome == "decline"


def test_outcome_type_has_no_approval() -> None:
    assert set(typing.get_args(Outcome)) == {"decline", "refer_credit_ops", "info_only"}


@pytest.mark.parametrize("cid", sorted(ACCOUNTS))
@pytest.mark.parametrize("intent", [Intent.LIMIT_INCREASE, Intent.LIMIT_INCREASE_EXPLAIN])
def test_no_customer_is_ever_approved(cid: str, intent: Intent) -> None:
    assert decide(ACCOUNTS[cid], intent, AS_OF).outcome in {
        "decline",
        "refer_credit_ops",
        "info_only",
    }


# --- eligibility (no mandatory decline) ---------------------------------------------


def test_clean_customer_best_case_is_referral_with_unverifiables() -> None:
    d = decide(ACCOUNTS["CUST-2000"], Intent.LIMIT_INCREASE, AS_OF)  # util 80%, score ok
    assert d.outcome == "refer_credit_ops" and d.route.queue == "CREDIT_OPS"
    assert d.raise_request and d.reasons == ()
    assert d.fact("max_revised_limit_by_multiple").value == 240_000
    checks = {u.check for u in d.unverifiable}
    assert {
        "debt_burden_ratio_max_55pct",
        "max_4x_monthly_income",
        "no_payment_over_30_days_past_due_12m",
    } <= checks


def test_low_utilisation_referred_not_declined() -> None:
    d = decide(ACCOUNTS["CUST-2007"], Intent.LIMIT_INCREASE, AS_OF)  # util 38%
    assert d.outcome == "refer_credit_ops" and d.reason_code is None
    assert "utilisation_below_40pct" in reason_flags(d)


def test_low_score_is_internal_only() -> None:
    d = decide(ACCOUNTS["CUST-2004"], Intent.LIMIT_INCREASE, AS_OF)  # score 590
    assert d.outcome == "refer_credit_ops"
    assert "internal_score_below_threshold" in reason_flags(d)
    assert d.internal.score_threshold_met is False
    llm = json.dumps(d.for_llm())
    assert "score" not in llm and "590" not in llm


@pytest.mark.parametrize(("util", "fails"), [(0.40, False), (0.3999, True)])
def test_utilisation_boundary(util: float, fails: bool) -> None:
    d = decide(acct(avg_utilisation_3m=util), Intent.LIMIT_INCREASE, AS_OF)
    assert ("utilisation_below_40pct" in reason_flags(d)) is fails


@pytest.mark.parametrize(("score", "met"), [(620, True), (619, False)])
def test_score_boundary(score: int, met: bool) -> None:
    d = decide(acct(behavioural_score=score), Intent.LIMIT_INCREASE, AS_OF)
    assert d.internal.score_threshold_met is met


@pytest.mark.parametrize(("months", "thin"), [(5, True), (6, False)])
def test_thin_file_boundary(months: int, thin: bool) -> None:
    d = decide(acct(months_repayment_history=months), Intent.LIMIT_INCREASE, AS_OF)
    assert ("thin_file" in reason_flags(d)) is thin
    assert d.outcome == "refer_credit_ops"  # never auto-decisioned either way
    expected = 150_000 if thin else 240_000
    key = "max_revised_limit" if thin else "max_revised_limit_by_multiple"
    assert d.fact(key).value == expected


def test_card_age_proxy_coincides_with_thin_file() -> None:
    assert rules.THIN_FILE_MONTHS == rules.MIN_CARD_AGE_MONTHS


# --- mandatory-decline boundaries ---------------------------------------------------


@pytest.mark.parametrize(
    ("last_increase", "blocked"),
    [
        (date(2026, 3, 1), False),  # exactly 6 months before as_of
        (date(2026, 3, 2), True),  # 6 months minus one day
        (date(2026, 6, 1), True),  # 3 months: CRD-011 would allow, CRD-001 does not
        (date(2026, 9, 2), True),  # future-dated: treated conservatively
    ],
)
def test_recent_increase_boundary(last_increase: date, blocked: bool) -> None:
    d = decide(acct(last_limit_increase_date=last_increase), Intent.LIMIT_INCREASE, AS_OF)
    assert ("recent_limit_increase" in reason_flags(d)) is blocked


@pytest.mark.parametrize(
    ("kyc_done", "overdue"),
    [
        (date(2016, 6, 3), False),  # low risk, 10y: due 2026-06-03, exactly 90 days overdue
        (date(2016, 6, 2), True),  # 91 days overdue
    ],
)
def test_kyc_overdue_boundary(kyc_done: date, overdue: bool) -> None:
    account = acct(kyc_last_done=kyc_done, kyc_risk_band="low")
    assert rules.kyc_status(account, AS_OF)[1] == (90 if not overdue else 91)
    d = decide(account, Intent.LIMIT_INCREASE, AS_OF)
    assert ("kyc_overdue" in reason_flags(d)) is overdue


@pytest.mark.parametrize(("band", "years"), [("high", 2), ("medium", 8), ("low", 10)])
def test_kyc_cycle_per_risk_band(band: str, years: int) -> None:
    done = date(AS_OF.year - years, AS_OF.month, AS_OF.day)
    account = acct(kyc_last_done=done, kyc_risk_band=band)
    assert rules.kyc_status(account, AS_OF) == (False, 0)


def test_all_mandatory_declines_reported_with_ordered_headline() -> None:
    account = acct(
        open_dispute=True,
        vulnerable_flag=True,
        last_limit_increase_date=date(2026, 7, 1),
        kyc_last_done=date(2016, 1, 1),
        kyc_risk_band="low",
    )
    d = decide(account, Intent.LIMIT_INCREASE, AS_OF)
    assert reason_flags(d) == [
        "open_dispute",
        "recent_limit_increase",
        "kyc_overdue",
        "vulnerable_customer",
    ]
    assert d.reason_code == "AA04"
    assert d.flags.human_referral and not d.flags.neutral_wording
    visible = [r["flag"] for r in d.for_llm()["reasons"]]
    assert visible == ["open_dispute", "recent_limit_increase", "kyc_overdue"]


def test_vulnerable_plus_kyc_headlines_kyc_code() -> None:
    d = decide(acct("CUST-2008", vulnerable_flag=True), Intent.LIMIT_INCREASE, AS_OF)
    assert d.reason_code == "AA06" and d.flags.human_referral


def test_mandatory_declines_skip_eligibility() -> None:
    d = decide(ACCOUNTS["CUST-2008"], Intent.LIMIT_INCREASE, AS_OF)  # util 37% too
    assert "utilisation_below_40pct" not in reason_flags(d)
    assert d.internal.score_threshold_met is None  # never evaluated


def test_unverifiable_listed_even_when_declined() -> None:
    d = decide(ACCOUNTS["CUST-2003"], Intent.LIMIT_INCREASE, AS_OF)
    assert "debt_burden_ratio_max_55pct" in {u.check for u in d.unverifiable}


# --- fee and product boundaries -----------------------------------------------------


@pytest.mark.parametrize(
    ("product", "spend", "waived"),
    [
        ("Signature", 399_999, False),
        ("Signature", 400_000, True),
        ("Classic", 149_999, False),
        ("Classic", 150_000, True),
    ],
)
def test_annual_fee_waiver_boundary(product: str, spend: int, waived: bool) -> None:
    d = decide(acct(card_product=product, card_year_spend=spend), Intent.ANNUAL_FEE, AS_OF)
    assert d.fact("annual_fee_waived").value is waived


@pytest.mark.parametrize(("balance", "fee"), [(10_000, 500), (10_001, 1_000), (0, 500)])
def test_late_fee_tier_boundary(balance: int, fee: int) -> None:
    d = decide(acct(statement_balance=balance), Intent.LATE_FEE, AS_OF)
    assert d.fact("late_fee_applicable_if_late").value == fee


def test_cash_advance_facts() -> None:
    d = decide(ACCOUNTS["CUST-2000"], Intent.CASH_ADVANCE, AS_OF)
    assert d.fact("cash_advance_fee_pct").value == 2.5
    assert d.fact("cash_advance_fee_minimum").value == 500


def test_signature_product_terms() -> None:
    d = decide(ACCOUNTS["CUST-2000"], Intent.PRODUCT_TERMS, AS_OF)
    assert d.fact("revolve_rate_pct_per_month").value == 3.1
    assert d.fact("interest_free_period_days").value == 50
    assert 3.4 not in {f.value for f in d.facts}


@pytest.mark.parametrize(("dtype", "days"), [("card_present_fraud", 5), ("other", 10)])
def test_known_dispute_type_states_one_timeline(dtype: str, days: int) -> None:
    d = decide(ACCOUNTS["CUST-2002"], Intent.DISPUTE, AS_OF, dispute_type=dtype)
    assert d.fact("provisional_credit_working_days").value == days


# --- routing ------------------------------------------------------------------------


def test_every_routed_queue_is_a_policy_queue() -> None:
    assert set(rules.INTENT_QUEUE.values()) <= VALID_CATEGORIES


@pytest.mark.parametrize(
    ("intent", "queue"),
    [
        (Intent.CARD_BLOCK, "CARDS_URGENT"),
        (Intent.STATEMENT, "SELFSERVE"),
        (Intent.STANDING_INSTRUCTION, "PAYMENTS"),
        (Intent.COMPLAINT, "COMPLAINTS"),
        (Intent.UNKNOWN, "GENERAL"),
    ],
)
def test_service_intents_route_and_raise(intent: Intent, queue: str) -> None:
    d = decide(ACCOUNTS["CUST-2000"], intent, AS_OF)
    assert d.route.queue == queue and d.raise_request


def test_low_confidence_goes_to_general_and_skips_rules() -> None:
    d = decide(ACCOUNTS["CUST-2003"], Intent.LIMIT_INCREASE, AS_OF, intent_confidence=0.5)
    assert d.intent == Intent.UNKNOWN and d.route.queue == "GENERAL"


# --- dates --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "months", "expected"),
    [
        (date(2026, 6, 19), 6, date(2026, 12, 19)),
        (date(2026, 8, 31), 6, date(2027, 2, 28)),
        (date(2027, 8, 31), 6, date(2028, 2, 29)),  # leap year
        (date(2026, 12, 15), 1, date(2027, 1, 15)),
        (date(2024, 2, 29), 24, date(2026, 2, 28)),
    ],
)
def test_add_months(start: date, months: int, expected: date) -> None:
    assert add_months(start, months) == expected


# --- never disclose -----------------------------------------------------------------

ALL_INTENTS = list(Intent)


@pytest.mark.parametrize("cid", sorted(ACCOUNTS))
def test_internal_fields_never_serialised(cid: str) -> None:
    account = ACCOUNTS[cid]
    for intent in ALL_INTENTS:
        d = decide(account, intent, AS_OF)
        llm_view = json.dumps(d.for_llm())
        # The full dump is the audit record: it may name hidden reasons, but it must
        # still never carry the score, the raw risk band or the customer's name.
        for text in (llm_view, d.model_dump_json(), repr(d)):
            assert "behavioural_score" not in text
            assert "kyc_risk_band" not in text
            assert account.name not in text
            assert not re.search(rf"\b{account.behavioural_score}\b", text), (cid, intent)
        assert "vulnerable" not in llm_view.lower()
        assert "POL-CON-004" not in llm_view


def test_account_repr_hides_name_and_score() -> None:
    account = ACCOUNTS["CUST-2000"]
    assert "Priya" not in repr(account) and "640" not in repr(account)
    assert "behavioural_score" not in account.model_dump()


# --- provenance: every cited clause exists and every policy figure is in it ---------


def _all_decisions() -> list[Decision]:
    out = []
    for account in ACCOUNTS.values():
        for intent in ALL_INTENTS:
            out.append(decide(account, intent, AS_OF))
            out.append(decide(account, intent, date(2026, 10, 15)))
    return out


def test_every_cited_clause_is_an_indexed_chunk() -> None:
    for d in _all_decisions():
        for ref in d.clauses:
            assert ref.chunk_id in CHUNKS, ref.chunk_id


# Boolean policy facts are checked by the phrase that establishes them.
BOOL_FACT_PHRASES = {
    "no_limit_increase_while_dispute_open": "no credit limit increase may be processed",
    "account_frozen": "not frozen",
    "credit_officer_referral_required": "referred to a credit officer",
    "goodwill_reversal_needs_supervisor_approval": "supervisor approval",
    "disputed_amount_excluded_from_utilisation": "excluded from utilisation",
    "internal_scores_disclosed": "never disclosed",
}


def _as_texts(value: object) -> set[str]:
    """2.0 may be written "2.0x" in policy; 40.0 is written "40%". Accept either form."""
    texts = {str(value).lower()}
    if isinstance(value, float) and value.is_integer():
        texts.add(str(int(value)))
    return texts


def test_every_policy_fact_appears_in_its_clause() -> None:
    checked = set()
    for d in _all_decisions():
        for f in d.facts:
            if f.source != "policy":
                continue
            assert f.clause is not None, f.name
            text = " ".join(normalise_numbers(CHUNKS[f.clause].text).split())
            if isinstance(f.value, bool):
                needles = {BOOL_FACT_PHRASES[f.name]}
            else:
                needles = _as_texts(f.value)
            assert any(n in text for n in needles), (f.name, f.value, f.clause)
            checked.add(f.name)
    assert len(checked) >= 25  # guard against the loop silently checking nothing


def test_clause_ref_doc_id_and_missing_fact() -> None:
    d = decide(ACCOUNTS["CUST-2007"], Intent.FOREIGN_MARKUP, AS_OF)
    assert d.clauses[0].doc_id == "POL-FEE-007"
    with pytest.raises(KeyError):
        d.fact("no_such_fact")
