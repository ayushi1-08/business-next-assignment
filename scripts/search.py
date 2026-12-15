"""Print ranked retrieval results for a query.

Usage: python -m scripts.search "what is the forex markup?" [--bm25-only]
"""

from __future__ import annotations

import argparse
import sys

from agent.retrieval import build_retriever


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query")
    parser.add_argument("--bm25-only", action="store_true", help="skip the embedding model")
    args = parser.parse_args(argv)

    result = build_retriever(use_embeddings=not args.bm25_only).retrieve(args.query)
    print(f"query      : {args.query}")
    print(f"normalised : {result.normalised_query}")
    print(
        f"mode       : {result.mode}"
        + (f" ({result.degraded_reason})" if result.degraded_reason else "")
    )
    cosine = f"{result.best_cosine:.3f}" if result.best_cosine is not None else "n/a"
    print(f"status     : {result.status}  (best cosine {cosine}, best bm25 {result.best_bm25:.2f})")
    for n, hit in enumerate(result.hits, start=1):
        cos = f"{hit.cosine:.3f}" if hit.cosine is not None else "  n/a"
        bm25 = f"bm25#{hit.bm25_rank or '-'}={hit.bm25_score:.2f}"
        emb = f"emb#{hit.embedding_rank or '-'}={cos}"
        print(f"{n}. {hit.chunk.chunk_id:<28} rrf={hit.rrf_score:.4f} {bm25} {emb}")
        print("     " + " ".join(hit.chunk.text.split())[:150])
    for c in result.conflicts:
        print(f"CONFLICT [{c.topic}]: {c.winner_doc} prevails over {c.loser_doc}")
        print(f"     {' '.join(c.basis.split())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
