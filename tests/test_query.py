"""Query normalisation: numbers, synonyms, tokenisation."""

from __future__ import annotations

import pytest

from agent.query import expand_synonyms, normalise_numbers, normalise_query, tokenize


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1,50,000", "150000"),  # Indian grouping
        ("4,00,000", "400000"),
        ("150,000", "150000"),  # Western grouping
        ("12,00,00,000", "120000000"),
        ("3 lakh", "300000"),
        ("1.5 lakhs", "150000"),
        ("2 crore", "20000000"),
        ("₹1,50,000", "150000"),
        ("Rs. 500", "500"),
        ("3.5%", "3.5%"),  # decimals untouched
    ],
)
def test_number_normalisation(raw: str, expected: str) -> None:
    assert normalise_numbers(raw).strip() == expected


def test_policy_and_question_amounts_meet() -> None:
    assert "150000" in tokenize("Waived on spend of 1,50,000 in the card year")
    assert "150000" in tokenize("I spent 1.5 lakh this year")


@pytest.mark.parametrize(
    ("query", "canonical"),
    [
        ("what is the interest rate", "revolve rate"),
        ("how much is the late fee", "late payment"),
        ("forex charges", "foreign currency markup"),
        ("using my card abroad", "foreign currency markup"),
        ("i want a chargeback", "dispute"),
        ("can i get a higher limit", "limit increase"),
    ],
)
def test_synonyms_append_canonical_wording(query: str, canonical: str) -> None:
    expanded = expand_synonyms(query)
    assert expanded.startswith(query)  # customer's words kept
    assert canonical in expanded


def test_synonyms_match_whole_words_only() -> None:
    assert expand_synonyms("my aprons") == "my aprons"


def test_normalise_query_lowercases_and_expands() -> None:
    assert normalise_query("Forex on 1,00,000") == "forex on 100000 foreign currency markup"


def test_tokenize_drops_stopwords_and_single_letters() -> None:
    assert tokenize("What's the 3.5% markup?") == ["3.5", "markup"]
