"""Query and text normalisation for retrieval.

Why explicit and small: every transformation here changes what the customer is taken
to have asked. Keeping it a short, readable list (rather than a stemmer or a learned
expander) means each rule can be explained and is unit-tested.

The same number normalisation is applied to chunk text at index time, so "1,50,000"
in a policy and "150000" or "1.5 lakh" in a question become the same token.
"""

from __future__ import annotations

import re

# Grouped numbers in Indian (1,50,000) or Western (150,000) style.
_GROUPED_NUMBER = re.compile(r"\b\d{1,3}(?:,\d{2,3})+\b")
# "3 lakh", "1.5 lakhs", "2 crore"
_LAKH_CRORE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(lakhs?|lacs?|crores?)\b")
_MULTIPLIER = {"lakh": 100_000, "lac": 100_000, "crore": 10_000_000}
_CURRENCY = re.compile(r"₹|\brs\.?(?=\s|\d)|\binr\b")

# phrase found in the query -> canonical policy wording appended to the query.
# Appended, not replaced, so the customer's own words still count. Matching is on
# whole words, so "interest" also covers "interest rate".
SYNONYMS: dict[str, str] = {
    "interest": "revolve rate",
    "apr": "revolve rate",
    "late fee": "late payment",
    "late charge": "late payment",
    "forex": "foreign currency markup",
    "foreign transaction": "foreign currency markup",
    "abroad": "foreign currency markup",
    "overseas": "foreign currency markup",
    "international": "foreign currency markup",
    "chargeback": "dispute",
    "unauthorised": "dispute",
    "unauthorized": "dispute",
    "fraud": "dispute",
    "higher limit": "limit increase",
    "raise my limit": "limit increase",
    "increase my limit": "limit increase",
    "limit enhancement": "limit increase",
    "kyc": "re-kyc refresh",
    "annual fee": "annual card fee",
}

STOPWORDS = frozenset(
    "a an and are be can could did do does for from get got had has have how i if in is "
    "it me my of on or our please so that the this to was we what when where which why "
    "will with would you your".split()
)

_TOKEN = re.compile(r"\d+(?:\.\d+)?|[a-z]+")


def normalise_numbers(text: str) -> str:
    """Lowercase, drop currency markers, and turn grouped / lakh / crore amounts into
    plain digits. Lakh conversion keeps integers integral: "1.5 lakh" -> "150000"."""
    text = _CURRENCY.sub(" ", text.lower())
    text = _GROUPED_NUMBER.sub(lambda m: m.group(0).replace(",", ""), text)

    def _expand(match: re.Match[str]) -> str:
        unit = match.group(2).rstrip("s")
        value = float(match.group(1)) * _MULTIPLIER[unit]
        return str(int(value)) if value.is_integer() else str(value)

    return _LAKH_CRORE.sub(_expand, text)


def format_inr(amount: float) -> str:
    """Indian digit grouping with the rupee sign: 162000 -> "₹1,62,000". The one place
    amounts are formatted for customers, so templates and the LLM's `display` values
    agree, and normalise_numbers() reads them back to the same digits."""
    if isinstance(amount, float) and not amount.is_integer():
        whole, _, paise = f"{amount:.2f}".partition(".")
        return f"{format_inr(int(whole))}.{paise}"
    digits = str(int(abs(amount)))
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    sign = "-" if amount < 0 else ""
    return sign + "₹" + ",".join([*groups, tail])


def expand_synonyms(text: str) -> str:
    """Append the canonical policy phrase for each synonym found (whole words only)."""
    additions = [
        canonical
        for phrase, canonical in SYNONYMS.items()
        if re.search(rf"\b{re.escape(phrase)}\b", text)
    ]
    return " ".join([text, *additions]) if additions else text


def normalise_query(query: str) -> str:
    return expand_synonyms(normalise_numbers(query))


def tokenize(text: str) -> list[str]:
    """Tokens for BM25: numbers (with decimals kept, so 3.5 stays 3.5) and words,
    minus a short stopword list. No stemming, to keep behaviour predictable.
    Single letters are dropped: they come from possessives ("what's", "customer's")
    and would otherwise make unrelated text look like a keyword match."""
    return [
        t
        for t in _TOKEN.findall(normalise_numbers(text))
        if t not in STOPWORDS and (len(t) > 1 or t.isdigit())
    ]
