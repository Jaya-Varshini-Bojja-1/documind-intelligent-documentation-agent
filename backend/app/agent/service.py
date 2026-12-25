"""Ask service: validate input, run the graph, and return a public result."""

from __future__ import annotations

import logging
from uuid import UUID, uuid4

import psycopg

from app.agent.errors import AskExecutionError, AskQueryError
from app.agent.graph import build_ask_graph
from app.agent.runtime import AskRuntime, require_ask_configuration
from app.agent.schemas import AskResult
from app.agent.state import AskState
from app.config import Settings, get_settings
from app.ingest.embeddings import EmbeddingsClient
from app.llm.client import LLMClient
from app.repositories import get_collection

logger = logging.getLogger(__name__)


def normalize_question(question: str, max_characters: int) -> str:
    if not isinstance(question, str):
        raise AskQueryError("Question must be a string")
    normalized = question.strip()
    if not normalized:
        raise AskQueryError("Question must not be empty")
    if len(normalized) > max_characters:
        raise AskQueryError("Question exceeds the maximum length")
    return normalized


def ask_collection(
    collection_id: UUID,
    question: str,
    *,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    embeddings: EmbeddingsClient | None = None,
    connection: psycopg.Connection | None = None,
    retrieve=None,
) -> AskResult:
    resolved = settings if settings is not None else get_settings()
    normalized = normalize_question(question, resolved.ask_max_question_characters)
    get_collection(collection_id, connection=connection)
    require_ask_configuration(resolved)

    runtime = AskRuntime(
        settings=resolved,
        llm=llm if llm is not None else LLMClient.from_settings(resolved),
        embeddings=embeddings,
        connection=connection,
    )
    if retrieve is not None:
        runtime.retrieve = retrieve

    graph = build_ask_graph(runtime)
    initial: AskState = {
        "request_id": uuid4(),
        "collection_id": collection_id,
        "question": normalized,
        "analysis": None,
        "active_query": normalized,
        "prior_queries": [],
        "retrieval_attempts": 0,
        "repair_attempts": 0,
        "accumulated_evidence": [],
        "grade_ran": False,
        "grade_pack": None,
        "generation_pack": None,
        "grade": None,
        "decision": None,
        "draft": None,
        "verification": None,
        "verified_claims": [],
        "verified_limitations": [],
        "final": None,
        "trace": [],
        "error_code": None,
    }
    try:
        output = graph.invoke(
            initial,
            config={"recursion_limit": resolved.agent_graph_recursion_limit},
        )
    except Exception:
        logger.warning(
            "Ask graph execution failed",
            extra={"collection_id": str(collection_id)},
        )
        raise

    final = output.get("final") if isinstance(output, dict) else None
    if not isinstance(final, AskResult):
        raise AskExecutionError("Ask workflow did not produce a final result")
    logger.info(
        "Ask completed",
        extra={
            "collection_id": str(collection_id),
            "status": final.status,
            "retrieval_attempts": final.trace.retrieval_attempts,
        },
    )
    return final
