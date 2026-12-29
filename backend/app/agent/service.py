"""Ask service: validate input, run the graph, and return a public result."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg
from langgraph.graph.state import CompiledStateGraph

from app.agent.errors import AskExecutionError, AskQueryError
from app.agent.graph import build_ask_graph
from app.agent.runtime import AskRuntime, require_ask_configuration
from app.agent.schemas import AskResult
from app.agent.state import AskState, initial_state
from app.config import Settings, get_settings
from app.ingest.embeddings import EmbeddingsClient
from app.llm.client import LLMClient
from app.repositories import get_collection

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreparedAsk:
    """A validated Ask ready to run; creating it performs no LLM calls."""

    collection_id: UUID
    graph: CompiledStateGraph
    initial: AskState
    recursion_limit: int


def normalize_question(question: str, max_characters: int) -> str:
    if not isinstance(question, str):
        raise AskQueryError("Question must be a string")
    normalized = question.strip()
    if not normalized:
        raise AskQueryError("Question must not be empty")
    if len(normalized) > max_characters:
        raise AskQueryError("Question exceeds the maximum length")
    return normalized


def prepare_ask(
    collection_id: UUID,
    question: str,
    *,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    embeddings: EmbeddingsClient | None = None,
    connection: psycopg.Connection | None = None,
    retrieve: Any = None,
) -> PreparedAsk:
    """Validate the request and build the graph. Raises before any LLM call."""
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
    return PreparedAsk(
        collection_id=collection_id,
        graph=build_ask_graph(runtime),
        initial=initial_state(collection_id, normalized),
        recursion_limit=resolved.agent_graph_recursion_limit,
    )


def ask_collection(collection_id: UUID, question: str, **kwargs: Any) -> AskResult:
    prepared = prepare_ask(collection_id, question, **kwargs)
    try:
        output = prepared.graph.invoke(
            prepared.initial,
            config={"recursion_limit": prepared.recursion_limit},
        )
    except Exception:
        logger.warning(
            "Ask graph execution failed",
            extra={"collection_id": str(collection_id)},
        )
        raise
    return _final_result(output, collection_id)


def stream_ask(prepared: PreparedAsk) -> Iterator[dict[str, Any]]:
    """Yield one event per finished graph step, then the final result."""
    final: AskResult | None = None
    try:
        for update in prepared.graph.stream(
            prepared.initial,
            config={"recursion_limit": prepared.recursion_limit},
            stream_mode="updates",
        ):
            for node, changes in update.items():
                if node == "finalize" and isinstance(changes, dict):
                    final = changes.get("final")
                yield {"type": "step", "node": node}
    except Exception:
        logger.warning(
            "Ask graph execution failed",
            extra={"collection_id": str(prepared.collection_id)},
        )
        raise
    if not isinstance(final, AskResult):
        raise AskExecutionError("Ask workflow did not produce a final result")
    yield {"type": "result", "result": final.model_dump(mode="json")}


def _final_result(output: Any, collection_id: UUID) -> AskResult:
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
