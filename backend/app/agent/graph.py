"""Compile the bounded Ask StateGraph."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agent.nodes import (
    analyze_node,
    finalize_node,
    generate_node,
    grade_node,
    retrieval_decision_node,
    retrieve_node,
    verify_node,
)
from app.agent.routing import (
    route_after_analyze,
    route_after_decision,
    route_after_verify,
)
from app.agent.runtime import AskRuntime
from app.agent.state import AskState


def build_ask_graph(runtime: AskRuntime) -> Any:
    graph = StateGraph(AskState)
    graph.add_node("analyze", lambda state: analyze_node(state, runtime))
    graph.add_node("retrieve", lambda state: retrieve_node(state, runtime))
    graph.add_node("grade", lambda state: grade_node(state, runtime))
    graph.add_node(
        "retrieval_decision",
        lambda state: retrieval_decision_node(state, runtime),
    )
    graph.add_node(
        "generate",
        lambda state: _generate_with_repair_count(state, runtime),
    )
    graph.add_node("verify", lambda state: verify_node(state, runtime))
    graph.add_node("finalize", lambda state: finalize_node(state, runtime))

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
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges(
        "verify",
        lambda state: (
            "finalize"
            if state.get("draft") is None or state.get("verification") is None
            else route_after_verify(
                passed=bool(state["verification"].passed),
                repair_attempts=int(state.get("repair_attempts") or 0),
                max_repair_attempts=runtime.settings.agent_max_repair_attempts,
            )
        ),
        {"generate": "generate", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)
    return graph.compile()


def _generate_with_repair_count(state: AskState, runtime: AskRuntime) -> dict[str, Any]:
    updates = generate_node(state, runtime)
    verification = state.get("verification")
    if verification is not None and not verification.passed:
        updates["repair_attempts"] = int(state.get("repair_attempts") or 0) + 1
    return updates
