"""Evaluation-only retrieval helpers that do not change production retrieve_evidence."""

from __future__ import annotations

from uuid import UUID

import psycopg

from app.config import Settings
from app.ingest.embeddings import EmbeddingsClient
from app.repositories import get_collection
from app.retrieval.repository import (
    REQUIRED_EMBEDDING_DIMENSIONS,
    RetrievalCandidate,
    query_has_lexemes,
    search_fts,
    search_vector,
)
from app.retrieval.rrf import RRF_K, fuse_ranked_lists
from app.retrieval.service import EvidenceChunk, retrieve_evidence


def retrieve_naive(
    collection_id: UUID,
    query: str,
    *,
    settings: Settings,
    embeddings: EmbeddingsClient,
    connection: psycopg.Connection | None = None,
) -> list[EvidenceChunk]:
    get_collection(collection_id, connection=connection)
    normalized = query.strip()
    vectors = embeddings.embed_texts([normalized])
    hits = search_vector(
        collection_id,
        vectors[0],
        limit=settings.retrieval_result_limit,
        connection=connection,
    )
    evidence: list[EvidenceChunk] = []
    for rank, hit in enumerate(hits, start=1):
        evidence.append(_candidate_to_evidence(hit, vector_rank=rank, rrf_score=0.0))
    return evidence


def retrieve_hybrid_candidates(
    collection_id: UUID,
    query: str,
    *,
    settings: Settings,
    embeddings: EmbeddingsClient,
    limit: int,
    connection: psycopg.Connection | None = None,
) -> list[EvidenceChunk]:
    get_collection(collection_id, connection=connection)
    normalized = query.strip()
    if not query_has_lexemes(normalized, connection=connection):
        return []
    vectors = embeddings.embed_texts([normalized])
    if len(vectors[0]) != REQUIRED_EMBEDDING_DIMENSIONS:
        raise ValueError("Query embedding dimensions must match the vector schema")
    fts_hits = search_fts(
        collection_id,
        normalized,
        limit=settings.retrieval_fts_candidate_limit,
        connection=connection,
    )
    vector_hits = search_vector(
        collection_id,
        vectors[0],
        limit=settings.retrieval_vector_candidate_limit,
        connection=connection,
    )
    fused = fuse_ranked_lists(
        [hit.chunk_id for hit in fts_hits],
        [hit.chunk_id for hit in vector_hits],
        k=RRF_K,
        limit=limit,
    )
    fts_by_id = {hit.chunk_id: (rank, hit) for rank, hit in enumerate(fts_hits, 1)}
    vector_by_id = {
        hit.chunk_id: (rank, hit) for rank, hit in enumerate(vector_hits, 1)
    }
    evidence: list[EvidenceChunk] = []
    for chunk_id, score in fused:
        fts_rank, fts_hit = fts_by_id.get(chunk_id, (None, None))
        vector_rank, vector_hit = vector_by_id.get(chunk_id, (None, None))
        source = fts_hit if fts_hit is not None else vector_hit
        assert source is not None
        evidence.append(
            _candidate_to_evidence(
                source,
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


def retrieve_hybrid(
    collection_id: UUID,
    query: str,
    *,
    settings: Settings,
    embeddings: EmbeddingsClient,
    connection: psycopg.Connection | None = None,
) -> list[EvidenceChunk]:
    return retrieve_evidence(
        collection_id,
        query,
        settings=settings,
        embeddings=embeddings,
        connection=connection,
    )


def _candidate_to_evidence(
    hit: RetrievalCandidate,
    *,
    fts_rank: int | None = None,
    vector_rank: int | None = None,
    rrf_score: float = 0.0,
    fts_score: float | None = None,
    cosine_similarity: float | None = None,
) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=hit.chunk_id,
        collection_id=hit.collection_id,
        document_id=hit.document_id,
        ordinal=hit.ordinal,
        content=hit.content,
        filename=hit.filename,
        heading_path=hit.heading_path,
        page_number=hit.page_number,
        section_kind=hit.section_kind,
        openapi_method=hit.openapi_method,
        openapi_path=hit.openapi_path,
        openapi_operation_id=hit.openapi_operation_id,
        fts_rank=fts_rank,
        vector_rank=vector_rank,
        rrf_score=rrf_score,
        fts_score=hit.fts_score if fts_score is None else fts_score,
        cosine_similarity=(
            hit.cosine_similarity if cosine_similarity is None else cosine_similarity
        ),
    )
