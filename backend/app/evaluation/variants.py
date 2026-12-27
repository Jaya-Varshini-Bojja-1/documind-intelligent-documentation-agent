"""Execute evaluation variants A-E without exposing gold labels."""

from __future__ import annotations

import time
from typing import Any
from uuid import UUID

import psycopg

from app.agent.service import ask_collection
from app.config import Settings
from app.evaluation.generate import generate_from_evidence
from app.evaluation.graph_no_verify import ask_without_verification
from app.evaluation.rerank import rerank_candidates
from app.evaluation.retrieve import (
    retrieve_hybrid,
    retrieve_hybrid_candidates,
    retrieve_naive,
)
from app.evaluation.schemas import ExecutionQuestion, VariantName
from app.ingest.embeddings import EmbeddingsClient
from app.llm.client import LLMClient
from app.llm.errors import LLMError, LLMTimeoutError
from app.retrieval.errors import RetrievalError


def run_variant(
    variant: VariantName,
    question: ExecutionQuestion,
    *,
    collection_id: UUID,
    settings: Settings,
    llm: LLMClient,
    embeddings: EmbeddingsClient,
    connection: psycopg.Connection | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    extras: dict[str, Any] = {}
    try:
        if variant == "A":
            chunks = retrieve_naive(
                collection_id,
                question.question,
                settings=settings,
                embeddings=embeddings,
                connection=connection,
            )
            result = generate_from_evidence(
                collection_id=collection_id,
                question=question.question,
                chunks=chunks,
                settings=settings,
                llm=llm,
            )
        elif variant == "B":
            chunks = retrieve_hybrid(
                collection_id,
                question.question,
                settings=settings,
                embeddings=embeddings,
                connection=connection,
            )
            result = generate_from_evidence(
                collection_id=collection_id,
                question=question.question,
                chunks=chunks,
                settings=settings,
                llm=llm,
            )
        elif variant == "C":
            candidates = retrieve_hybrid_candidates(
                collection_id,
                question.question,
                settings=settings,
                embeddings=embeddings,
                limit=settings.eval_rerank_candidate_limit,
                connection=connection,
            )
            reranked = rerank_candidates(
                question.question,
                candidates,
                settings=settings,
                llm=llm,
            )
            extras = {
                "rerank_status": reranked["rerank_status"],
                "rerank_failed": reranked["rerank_failed"],
                "rerank_latency_ms": reranked["rerank_latency_ms"],
                "hybrid_chunk_ids": reranked["hybrid_chunk_ids"],
                "selected_chunk_ids": reranked["selected_chunk_ids"],
            }
            result = generate_from_evidence(
                collection_id=collection_id,
                question=question.question,
                chunks=reranked["chunks"],
                settings=settings,
                llm=llm,
            )
        elif variant == "D":
            ask_result = ask_collection(
                collection_id,
                question.question,
                settings=settings,
                llm=llm,
                embeddings=embeddings,
                connection=connection,
            )
            result = _from_ask_result(ask_result)
        elif variant == "E":
            ask_result = ask_without_verification(
                collection_id,
                question.question,
                settings=settings,
                llm=llm,
                embeddings=embeddings,
                connection=connection,
            )
            result = _from_ask_result(ask_result)
        else:
            raise ValueError(f"Unknown variant {variant}")
        status = "ok"
        error_code = None
    except LLMTimeoutError:
        result = _error_result(collection_id)
        status = "timeout"
        error_code = "llm_timeout"
    except RetrievalError:
        result = _error_result(collection_id)
        status = "retrieval_error"
        error_code = "retrieval_error"
    except LLMError:
        result = _error_result(collection_id)
        status = "provider_error"
        error_code = "provider_error"
    except Exception:
        result = _error_result(collection_id)
        status = "invalid_output"
        error_code = "execution_error"
    latency_ms = int((time.perf_counter() - started) * 1000)
    payload = {
        "question_id": question.id,
        "variant": variant,
        "status": status,
        "error_code": error_code,
        "latency_ms": latency_ms,
        "result": result,
    }
    payload.update(extras)
    return payload


def _from_ask_result(ask_result: Any) -> dict[str, Any]:
    retrieved = []
    if ask_result.trace is not None:
        for event in ask_result.trace.events:
            if event.node == "retrieve":
                retrieved = [
                    {"chunk_id": chunk_id} for chunk_id in event.evidence_chunk_ids
                ]
    return {
        "request_id": str(ask_result.request_id),
        "collection_id": str(ask_result.collection_id),
        "status": ask_result.status,
        "answer": ask_result.answer,
        "clarification_question": ask_result.clarification_question,
        "abstention_reason": ask_result.abstention_reason,
        "claims": [claim.model_dump(mode="json") for claim in ask_result.claims],
        "citations": [
            citation.model_dump(mode="json") for citation in ask_result.citations
        ],
        "retrieved": retrieved,
        "trace": (
            None
            if ask_result.trace is None
            else ask_result.trace.model_dump(mode="json")
        ),
    }


def _error_result(collection_id: UUID) -> dict[str, Any]:
    return {
        "request_id": None,
        "collection_id": str(collection_id),
        "status": "abstained",
        "answer": None,
        "clarification_question": None,
        "abstention_reason": "evaluation_error",
        "claims": [],
        "citations": [],
        "retrieved": [],
        "trace": None,
    }
