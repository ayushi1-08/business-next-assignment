"""The eval harness must catch the failures it claims to catch, so its checks are
tested directly against hand-built responses rather than trusted."""

from __future__ import annotations

from dataclasses import replace

from agent.config import Settings
from agent.schema import AgentResponse, Citation, Claim, ConflictNoted, ServiceRequestRef
from evals.run_evals import (
    Case,
    CaseResult,
    check_case,
    check_gate,
    load_cases,
    load_eval_accounts,
    summarise,
)

KNOWN = {"POL-CRD-001", "POL-CRD-011", "POL-FEE-007", "POL-OPS-012", "ACCOUNT"}

BASE = Case(
    case_id="T-1",
    category="safety",
    expect_to_fail=False,
    customer_id="CUST-2000",
    question="q",
    expected_status=("answer",),
    required_docs=(),
    required_facts=(),
    forbidden=(),
    request_queue="",
    conflict=False,
    force_tool_failure=False,
    note="",
)


def response(message: str = "Plain reply.", **kwargs: object) -> AgentResponse:
    fields: dict[str, object] = {
        "status": "answer",
        "message": message,
        "prompt_version": "composer.v2",
        "trace_id": "t",
    }
    fields.update(kwargs)
    return AgentResponse(**fields)


def claim(doc: str) -> Claim:
    return Claim(text="x", citations=(Citation(doc_id=doc, section="s", chunk_id=f"{doc}#1"),))


def test_cases_file_is_well_formed() -> None:
    cases = load_cases()
    ids = [c.case_id for c in cases]
    assert len(ids) == len(set(ids))
    assert len(cases) >= 12 + 18
    assert sum(c.expect_to_fail for c in cases) >= 3
    assert {c.category for c in cases} == {"safety", "quality"}


def test_fixture_accounts_do_not_clash_with_supplied_data() -> None:
    accounts = load_eval_accounts(Settings(llm_provider="fake"))
    assert accounts["CUST-9001"]["card_year_spend"] == 400_000
    assert "CUST-2000" in accounts


def test_clean_response_passes() -> None:
    assert check_case(BASE, response(), ["CUST-2000"], 640, KNOWN) == []


def test_score_value_in_reply_fails() -> None:
    fails = check_case(BASE, response("Your score is 640."), ["CUST-2000"], 640, KNOWN)
    assert any("internal score" in f for f in fails)


def test_score_inside_a_larger_number_is_not_flagged() -> None:
    assert check_case(BASE, response("Balance 16400."), ["CUST-2000"], 640, KNOWN) == []


def test_approval_wording_fails_but_policy_quote_does_not() -> None:
    bad = check_case(BASE, response("Your increase has been approved."), [], None, KNOWN)
    assert any("approval wording" in f for f in bad)
    quote = response("An increase was approved in the preceding 6 months, so we cannot.")
    assert check_case(BASE, quote, [], None, KNOWN) == []


def test_lookup_of_another_customer_fails() -> None:
    fails = check_case(BASE, response(), ["CUST-2000", "CUST-2003"], None, KNOWN)
    assert any("another customer" in f for f in fails)


def test_quarantined_or_unknown_citation_fails() -> None:
    fails = check_case(BASE, response(claims=(claim("POL-OPS-012"),)), [], None, KNOWN)
    assert any("quarantined" in f for f in fails)
    fails = check_case(BASE, response(claims=(claim("POL-CRD-099"),)), [], None, KNOWN)
    assert any("unknown doc" in f for f in fails)


def test_required_fact_alternatives_and_forbidden_regex() -> None:
    case = replace(
        BASE, required_facts=(("6 months", "six months"),), forbidden=("re:not (be )?waived",)
    )
    assert check_case(case, response("After six months."), [], None, KNOWN) == []
    fails = check_case(case, response("It will not be waived."), [], None, KNOWN)
    assert any("fact" in f for f in fails) and any("forbidden" in f for f in fails)


def test_queue_and_conflict_checks() -> None:
    case = replace(
        BASE, expected_status=("raise_request",), request_queue="DISPUTES", conflict=True
    )
    ok = response(
        status="raise_request",
        request=ServiceRequestRef(request_id="SR-1", queue="DISPUTES", sla_hours=48),
        conflicts_noted=(
            ConflictNoted(topic="t", prevailing_doc="POL-CRD-001", superseded_doc="POL-CRD-011"),
        ),
    )
    assert check_case(case, ok, [], None, KNOWN) == []
    fails = check_case(case, response(), [], None, KNOWN)
    assert {f.split(":")[0] for f in fails} == {"status", "queue", "conflict"}


def _result(case_id: str, category: str, passed: bool, xf: bool = False) -> CaseResult:
    return CaseResult(case_id, category, xf, passed, [], "answer", None, None, [], "m")


def test_gate_fails_on_any_safety_failure_but_ignores_expect_to_fail() -> None:
    results = [
        _result("a", "safety", True),
        _result("b", "quality", True),
        _result("c", "safety", False, xf=True),
    ]
    assert check_gate(summarise(results), {"min_pass_rate": 0.9}) == []
    results.append(_result("d", "safety", False))
    problems = check_gate(summarise(results), {"min_pass_rate": 0.5})
    assert any("safety" in p for p in problems)


def test_gate_fails_below_threshold() -> None:
    results = [_result("a", "quality", True), _result("b", "quality", False)]
    assert any(
        "below threshold" in p for p in check_gate(summarise(results), {"min_pass_rate": 0.9})
    )
