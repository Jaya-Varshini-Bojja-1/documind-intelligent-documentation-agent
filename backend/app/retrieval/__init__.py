"""Hybrid retrieval over PostgreSQL full-text search and pgvector."""

from app.retrieval.errors import (
    RetrievalConfigError,
    RetrievalError,
    RetrievalQueryError,
)
from app.retrieval.service import EvidenceChunk, retrieve_evidence

__all__ = [
    "EvidenceChunk",
    "RetrievalConfigError",
    "RetrievalError",
    "RetrievalQueryError",
    "retrieve_evidence",
]
