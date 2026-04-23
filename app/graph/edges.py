"""
Условные рёбра LangGraph графа.
"""

from __future__ import annotations

from app.config import settings
from app.graph.state import GraphState
from app.observability.logging import get_logger

log = get_logger(__name__)


def route_after_grading(state: GraphState) -> str:
    graded = state.get("graded_docs", [])
    iterations = state.get("iterations", 0)

    if len(graded) < 2 and iterations < settings.max_rewrite_iterations:
        log.info("edge.route_after_grading", decision="rewrite", iterations=iterations)
        return "rewrite_query"

    log.info("edge.route_after_grading", decision="generate", relevant_docs=len(graded))
    return "generate"


def route_after_hallucination(state: GraphState) -> str:
    retries = state.get("hallucination_retries", 0)
    if state.get("hallucination_score") == "no" and retries < settings.max_hallucination_retries:
        log.info("edge.route_after_hallucination", decision="generate_retry", retries=retries)
        return "generate"
    log.info("edge.route_after_hallucination", decision="END", retries=retries)
    return "END"
