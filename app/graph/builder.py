"""
Сборка LangGraph графа.
Узлы получают зависимости из контейнера.
Граф компилируется один раз.
"""

from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, StateGraph

from app.dependencies import get_retriever
from app.graph.edges import route_after_grading, route_after_hallucination
from app.graph.nodes import (
    GenerateNode,
    GradeHallucinationNode,
    InitializeSessionNode,
    RetrieveNode,
    RewriteQueryNode,
    RouteQueryNode,
)
from app.graph.state import GraphState
from app.llm_factory import get_llm
from app.observability.logging import get_logger

log = get_logger(__name__)


@lru_cache(maxsize=1)
def build_graph():
    llm = get_llm()
    retriever = get_retriever()

    nodes = [
        InitializeSessionNode(llm),
        RouteQueryNode(llm),
        RewriteQueryNode(llm),
        RetrieveNode(retriever),
        GenerateNode(llm),
        GradeHallucinationNode(llm),
    ]

    workflow = StateGraph(GraphState)
    for node in nodes:
        workflow.add_node(node.name, node)

    workflow.set_entry_point("initialize_session")
    workflow.add_edge("initialize_session", "route_query")
    workflow.add_edge("route_query", "rewrite_query")
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("generate", "grade_hallucination")

    workflow.add_conditional_edges(
        "retrieve",
        route_after_grading,
        {"rewrite_query": "rewrite_query", "generate": "generate"},
    )
    workflow.add_conditional_edges(
        "grade_hallucination",
        route_after_hallucination,
        {"generate": "generate", "END": END},
    )

    graph = workflow.compile()
    log.info("graph.compiled")
    return graph
