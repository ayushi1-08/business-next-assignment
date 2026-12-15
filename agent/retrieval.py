"""Hybrid retrieval over grounding chunks: BM25 + local embeddings, fused with RRF.

Why hybrid: BM25 catches exact policy vocabulary ("revolve rate", "3.5%"); embeddings
catch paraphrase ("someone used my card at a shop" ~ dispute). Reciprocal Rank Fusion
combines the two rankings without having to calibrate their very different score
scales against each other.

Why a relevance gate: RRF always produces a "top" result, even for a question the
corpus does not cover. The gate looks at the raw retriever scores of the best hit and
returns status "no_evidence" when they are weak, so the agent refuses instead of
answering from a loosely related chunk. Thresholds were calibrated on this corpus
(see tests/test_retrieval.py for the cases that pin them).

Why graceful degradation: the embedding model is a local download. If it cannot load
(offline machine, corrupt cache) the retriever runs BM25-only and says so in the
result, rather than failing the customer's request.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict
from rank_bm25 import BM25Okapi

from agent.config import REPO_ROOT
from agent.corpus import Chunk, Conflict, Manifest, detect_conflicts
from agent.query import normalise_query, tokenize

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_CACHE_DIR = REPO_ROOT / ".fastembed_cache"
RRF_K = 60  # standard RRF constant; dampens the gap between adjacent ranks
DEFAULT_TOP_K = 5
# Gate thresholds, calibrated on this corpus (in-corpus questions scored cosine 0.58-0.89;
# off-corpus ones 0.41-0.71, so cosine alone cannot separate them). See `_passes_gate`.
STRONG_COSINE = 0.70  # semantic match strong enough on its own
SUPPORTED_COSINE = 0.55  # moderate semantic match, accepted only with keyword support
MIN_BM25 = 3.0  # keyword support threshold; also the sole gate in BM25-only mode


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """fastembed wrapper. Uses the model's query/passage variants because BGE models
    are trained with a query instruction prefix that fastembed adds for us."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        from fastembed import TextEmbedding  # imported here so BM25-only never needs it

        self._model = TextEmbedding(model_name, cache_dir=str(EMBEDDING_CACHE_DIR))

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return [float(x) for x in next(iter(self._model.query_embed([text])))]


def load_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> tuple[Embedder | None, str | None]:
    """Return (embedder, None) or (None, reason). Never raises: a missing model is a
    degraded mode, not an outage."""
    try:
        return FastEmbedEmbedder(model_name), None
    except Exception as exc:  # noqa: BLE001 - any load failure means "run BM25-only"
        return None, f"embedding model unavailable: {type(exc).__name__}"


def _unit(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class Hit(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    rrf_score: float
    bm25_rank: int | None  # 1-based; None = no BM25 term overlap
    bm25_score: float
    embedding_rank: int | None  # None when embeddings are not in use
    cosine: float | None


class RetrievalResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "no_evidence"]
    mode: Literal["hybrid", "bm25_only"]
    degraded_reason: str | None
    normalised_query: str
    hits: tuple[Hit, ...]
    best_bm25: float
    best_cosine: float | None
    conflicts: tuple[Conflict, ...]


def _index_text(chunk: Chunk) -> str:
    """Title and section are indexed with the text so "Signature card" can find the
    Signature section even though the section body never repeats the word."""
    return f"{chunk.title}. {chunk.section}. {chunk.text}"


def _ranks(scores: Sequence[float], only_positive: bool) -> dict[int, int]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    if only_positive:
        order = [i for i in order if scores[i] > 0]
    return {idx: rank for rank, idx in enumerate(order, start=1)}


class HybridRetriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        manifest: Manifest,
        embedder: Embedder | None = None,
        degraded_reason: str | None = None,
        top_k: int = DEFAULT_TOP_K,
        strong_cosine: float = STRONG_COSINE,
        supported_cosine: float = SUPPORTED_COSINE,
        min_bm25: float = MIN_BM25,
        quarantined_ids: Sequence[str] = (),
    ) -> None:
        if not chunks:
            raise ValueError("cannot build a retriever over zero chunks")
        # Recorded only so traces can show that quarantined chunks were excluded.
        self.quarantined_ids = tuple(quarantined_ids)
        self._chunks = list(chunks)
        self._manifest = manifest
        self._top_k = top_k
        self._strong_cosine = strong_cosine
        self._supported_cosine = supported_cosine
        self._min_bm25 = min_bm25
        self._bm25 = BM25Okapi([tokenize(_index_text(c)) for c in self._chunks])

        self._embedder = embedder
        self._degraded_reason = degraded_reason
        self._doc_vectors: list[list[float]] | None = None
        if embedder is not None:
            try:
                vectors = embedder.embed_documents([_index_text(c) for c in self._chunks])
                self._doc_vectors = [_unit(v) for v in vectors]
            except Exception as exc:  # noqa: BLE001
                self._embedder = None
                self._degraded_reason = f"document embedding failed: {type(exc).__name__}"
        elif degraded_reason is None:
            self._degraded_reason = "no embedder configured"

    def retrieve(self, query: str) -> RetrievalResult:
        normalised = normalise_query(query)
        bm25_scores = list(self._bm25.get_scores(tokenize(normalised)))
        bm25_ranks = _ranks(bm25_scores, only_positive=True)

        cosines, degraded_reason = self._embedding_scores(normalised)
        embed_ranks = _ranks(cosines, only_positive=False) if cosines else {}

        fused: dict[int, float] = {}
        for ranks in (bm25_ranks, embed_ranks):
            for idx, rank in ranks.items():
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank)
        order = sorted(fused, key=lambda i: fused[i], reverse=True)[: self._top_k]

        hits = tuple(
            Hit(
                chunk=self._chunks[i],
                rrf_score=round(fused[i], 6),
                bm25_rank=bm25_ranks.get(i),
                bm25_score=round(bm25_scores[i], 4),
                embedding_rank=embed_ranks.get(i),
                cosine=round(cosines[i], 4) if cosines else None,
            )
            for i in order
        )
        best_bm25 = max(bm25_scores)
        best_cosine = max(cosines) if cosines else None
        status = "ok" if self._passes_gate(best_bm25, best_cosine) else "no_evidence"
        if status == "no_evidence":
            hits = ()
        return RetrievalResult(
            status=status,
            mode="hybrid" if cosines else "bm25_only",
            degraded_reason=degraded_reason,
            normalised_query=normalised,
            hits=hits,
            best_bm25=round(best_bm25, 4),
            best_cosine=round(best_cosine, 4) if best_cosine is not None else None,
            conflicts=tuple(detect_conflicts((h.chunk.chunk_id for h in hits), self._manifest)),
        )

    def chunk_by_id(self, chunk_id: str) -> Chunk:
        """Lets the caller pull in a precedence winner that was not itself retrieved."""
        for chunk in self._chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        raise KeyError(chunk_id)

    def _embedding_scores(self, normalised: str) -> tuple[list[float], str | None]:
        if self._embedder is None or self._doc_vectors is None:
            return [], self._degraded_reason
        try:
            q = _unit(self._embedder.embed_query(normalised))
        except Exception as exc:  # noqa: BLE001 - per-query failure degrades this query only
            return [], f"query embedding failed: {type(exc).__name__}"
        return [_cosine(q, d) for d in self._doc_vectors], None

    def _passes_gate(self, best_bm25: float, best_cosine: float | None) -> bool:
        """Evidence = a strong semantic match, or a moderate one corroborated by keyword
        overlap. BM25 alone never rescues a weak semantic match in hybrid mode, because
        generic words ("card", "rate") overlap with many chunks.

        BM25-only mode has only keyword scores, so it uses MIN_BM25 alone. That is
        stricter in practice (short questions like "Can you increase my limit?" fall
        below it), which is the right direction when degraded: refuse rather than guess.
        """
        if best_cosine is None:
            return best_bm25 >= self._min_bm25
        if best_cosine >= self._strong_cosine:
            return True
        return best_cosine >= self._supported_cosine and best_bm25 >= self._min_bm25


def build_retriever(use_embeddings: bool = True) -> HybridRetriever:
    """Default wiring: ingest the corpus, load the manifest and (optionally) the local
    embedding model. use_embeddings=False gives deterministic BM25-only retrieval."""
    from agent.corpus import load_manifest
    from agent.ingest import ingest

    result = ingest()
    if use_embeddings:
        embedder, reason = load_embedder()
    else:
        embedder, reason = None, "embeddings disabled by caller"
    return HybridRetriever(
        result.grounding_chunks,
        load_manifest(),
        embedder,
        reason,
        quarantined_ids=[q.chunk.chunk_id for q in result.quarantined],
    )
