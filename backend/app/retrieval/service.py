"""Hybrid retrieval service: FTS, exact cosine search, and RRF fusion."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from uuid import UUID

import psycopg

from app.config import Settings, get_settings
from app.ingest.embeddings import EmbeddingsClient
from app.repositories import get_collection
from app.retrieval.errors import RetrievalConfigError, RetrievalQueryError
from app.retrieval.repository import (
    REQUIRED_EMBEDDING_DIMENSIONS,
    RetrievalCandidate,
    query_has_lexemes,
    search_fts,
    search_vector,
)
from app.retrieval.rrf import RRF_K, fuse_ranked_lists

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvidenceChunk:
    """A fused retrieval hit with the citation metadata stored in M2."""

    chunk_id: UUID
    collection_id: UUID
    document_id: UUID
    ordinal: int
    content: str
    filename: str
    heading_path: str | None
    page_number: int | None
    section_kind: str | None
    openapi_method: str | None
    openapi_path: str | None
    openapi_operation_id: str | None
    fts_rank: int | None
    vector_rank: int | None
    rrf_score: float
    fts_score: float | None
    cosine_similarity: float | None


def retrieve_evidence(
    collection_id: UUID,
    query: str,
    *,
    settings: Settings | None = None,
    embeddings: EmbeddingsClient | None = None,
    connection: psycopg.Connection | None = None,
) -> list[EvidenceChunk]:
    """Return collection-scoped evidence chunks for one query."""
    resolved = settings if settings is not None else get_settings()
    normalized = _normalize_query(query, resolved.retrieval_max_query_characters)
    get_collection(collection_id, connection=connection)
    _require_schema_dimensions(resolved)
    if not query_has_lexemes(normalized, connection=connection):
        raise RetrievalQueryError("Query does not contain searchable terms")

    client = (
        embeddings
        if embeddings is not None
        else EmbeddingsClient.from_settings(resolved)
    )
    vectors = client.embed_texts([normalized])
    if len(vectors) != 1:
        raise RetrievalConfigError("Query embedding count is invalid")
    query_embedding = vectors[0]
    if len(query_embedding) != REQUIRED_EMBEDDING_DIMENSIONS:
        raise RetrievalConfigError(
            "Query embedding dimensions must match the vector(1536) schema"
        )

    fts_hits = search_fts(
        collection_id,
        normalized,
        limit=resolved.retrieval_fts_candidate_limit,
        connection=connection,
    )
    vector_hits = search_vector(
        collection_id,
        query_embedding,
        limit=resolved.retrieval_vector_candidate_limit,
        connection=connection,
    )
    evidence = _fuse_candidates(
        fts_hits,
        vector_hits,
        limit=resolved.retrieval_result_limit,
    )
    logger.info(
        "Hybrid retrieval completed",
        extra={
            "collection_id": str(collection_id),
            "result_count": len(evidence),
        },
    )
    return evidence


def _normalize_query(query: str, max_characters: int) -> str:
    if not isinstance(query, str):
        raise RetrievalQueryError("Query must be a string")
    normalized = query.strip()
    if not normalized:
        raise RetrievalQueryError("Query must not be empty")
    if len(normalized) > max_characters:
        raise RetrievalQueryError("Query exceeds the maximum length")
    return normalized


def _require_schema_dimensions(settings: Settings) -> None:
    if settings.embedding_dimensions != REQUIRED_EMBEDDING_DIMENSIONS:
        raise RetrievalConfigError(
            "EMBEDDING_DIMENSIONS must be 1536 to match the vector schema"
        )


def _fuse_candidates(
    fts_hits: list[RetrievalCandidate],
    vector_hits: list[RetrievalCandidate],
    *,
    limit: int,
) -> list[EvidenceChunk]:
    fused = fuse_ranked_lists(
        [hit.chunk_id for hit in fts_hits],
        [hit.chunk_id for hit in vector_hits],
        k=RRF_K,
        limit=limit,
    )
    fts_by_id = {
        hit.chunk_id: (rank, hit) for rank, hit in enumerate(fts_hits, start=1)
    }
    vector_by_id = {
        hit.chunk_id: (rank, hit) for rank, hit in enumerate(vector_hits, start=1)
    }
    evidence: list[EvidenceChunk] = []
    for chunk_id, score in fused:
        fts_rank, fts_hit = fts_by_id.get(chunk_id, (None, None))
        vector_rank, vector_hit = vector_by_id.get(chunk_id, (None, None))
        source = fts_hit if fts_hit is not None else vector_hit
        assert source is not None
        evidence.append(
            EvidenceChunk(
                chunk_id=source.chunk_id,
                collection_id=source.collection_id,
                document_id=source.document_id,
                ordinal=source.ordinal,
                content=source.content,
                filename=source.filename,
                heading_path=source.heading_path,
                page_number=source.page_number,
                section_kind=source.section_kind,
                openapi_method=source.openapi_method,
                openapi_path=source.openapi_path,
                openapi_operation_id=source.openapi_operation_id,
                fts_rank=fts_rank,
                vector_rank=vector_rank,
                rrf_score=score,
                fts_score=None if fts_hit is None else fts_hit.fts_score,
                cosine_similarity=(
                    None if vector_hit is None else vector_hit.cosine_similarity
                ),
            )
        )
    return evidence
