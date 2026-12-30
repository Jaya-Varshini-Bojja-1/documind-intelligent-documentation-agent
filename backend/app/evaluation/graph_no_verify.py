"""Evaluation-only Ask graph that skips Verify and uses evaluation Finalize."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from langgraph.graph import END, START, StateGraph

from app.agent.nodes import (
    analyze_node,
    generate_node,
    grade_node,
    retrieval_decision_node,
    retrieve_node,
)
from app.agent.routing import route_after_analyze, route_after_decision
from app.agent.runtime import AskRuntime, require_ask_configuration
from app.agent.schemas import AskResult
from app.agent.service import normalize_question
from app.agent.state import AskState, initial_state
from app.config import Settings
from app.evaluation.finalize import finalize_no_verify_node
from app.ingest.embeddings import EmbeddingsClient
from app.llm.client import LLMClient
from app.repositories import get_collection


def build_no_verify_graph(runtime: AskRuntime) -> Any:
    graph = StateGraph(AskState)
    graph.add_node("analyze", lambda state: analyze_node(state, runtime))
    graph.add_node("retrieve", lambda state: retrieve_node(state, runtime))
    graph.add_node("grade", lambda state: grade_node(state, runtime))
    graph.add_node(
        "retrieval_decision",
        lambda state: retrieval_decision_node(state, runtime),
    )
    graph.add_node("generate", lambda state: generate_node(state, runtime))
    graph.add_node(
        "finalize",
        lambda state: finalize_no_verify_node(state, runtime),
    )
    graph.add_edge(START, "analyze")
    graph.add_conditional_edges(
        "analyze",
        lambda state: route_after_analyze(state["analysis"]),
        {"retrieve": "retrieve", "finalize": "finalize"},
    )
    graph.add_edge("retrieve", "grade")
    graph.add_edge("grade", "retrieval_decision")
    graph.add_conditional_edges(
        "retrieval_decision",
        lambda state: route_after_decision(state["decision"]),
        {"retrieve": "retrieve", "generate": "generate", "finalize": "finalize"},
    )
    graph.add_edge("generate", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def ask_without_verification(
    collection_id: UUID,
    question: str,
    *,
    settings: Settings,
    llm: LLMClient,
    embeddings: EmbeddingsClient | None = None,
    connection=None,
    retrieve=None,
) -> AskResult:
    normalized = normalize_question(question, settings.ask_max_question_characters)
    get_collection(collection_id, connection=connection)
    require_ask_configuration(settings)
    runtime = AskRuntime(
        settings=settings,
        llm=llm,
        embeddings=embeddings,
        connection=connection,
        retrieve=retrieve,
    )
    graph = build_no_verify_graph(runtime)
    initial = initial_state(collection_id, normalized)
    output = graph.invoke(
        initial,
        config={"recursion_limit": settings.agent_graph_recursion_limit},
    )
    final = output.get("final") if isinstance(output, dict) else None
    if not isinstance(final, AskResult):
        raise RuntimeError("Variant E did not produce a final result")
    return final
