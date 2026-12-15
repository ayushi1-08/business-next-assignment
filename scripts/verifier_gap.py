"""Show the claim verifier's known blind spot: it checks numbers, not meaning.

    python -m scripts.verifier_gap

A correct claim and a WRONG one (tier amounts swapped) both cite the real fee chunk.
Both pass, because every number in each claim exists in that chunk. This is the
"numeric claim verifier on paraphrases" item in the README's "would not trust" list.
"""

from __future__ import annotations

from agent.guards import VerificationContext, verify_claim
from agent.ingest import ingest
from tools.routing import VALID_CATEGORIES

CHUNK = "POL-FEE-007#doc.3"


def main() -> int:
    chunks = {c.chunk_id: c for c in ingest().grounding_chunks}
    ctx = VerificationContext(
        evidence={CHUNK: chunks[CHUNK]},
        facts=[],
        customer_product="Classic",
        valid_queues=frozenset(VALID_CATEGORIES),
    )
    print(f"Source {CHUNK}: {chunks[CHUNK].text.strip()}\n")
    claims = [
        ("correct", "The late fee is ₹500 when the balance is up to ₹10,000."),
        ("WRONG  ", "The late fee is ₹10,000 when the balance is up to ₹500."),
        ("invented", "The late fee is ₹750 when the balance is up to ₹10,000."),
    ]
    for label, text in claims:
        verdict = verify_claim(text, [CHUNK], ctx)
        result = "PASS" if verdict.passed else f"DROPPED ({', '.join(verdict.reasons)})"
        print(f"{label}  {result:40} {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
