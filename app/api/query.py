"""
Query API эндпоинты.

POST /query        — синхронный запрос, ждём полного ответа
GET  /query/health — проверка графа
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from app.dependencies import RequestContext, get_request_context
from app.graph.state import GraphState
from app.observability.logging import get_logger
from app.schemas.tender import QueryRequest, QueryResponse, SourceReference

router = APIRouter()
log = get_logger(__name__)


@router.post("", response_model=QueryResponse)
async def query_sync(
    request: Request,
    req: QueryRequest,
    ctx: RequestContext = Depends(get_request_context),
):
    """Синхронный запрос — ждём полного ответа графа."""
    log.info("query.sync.start", trace_id=ctx.trace_id, query=req.query[:100])

    initial_state = GraphState(
        query=req.query,
        filters=req.filters,
        top_k=req.top_k,
        user_id=req.user_id,
        user_preferences=None,
        query_type="",
        rewritten_queries=[],
        retrieved_docs=[],
        graded_docs=[],
        generation="",
        sources=[],
        hallucination_score="",
        iterations=0,
        hallucination_retries=0,
        trace_id=ctx.trace_id,
    )

    try:
        final_state: GraphState = await request.app.state.graph.ainvoke(
            initial_state, config=ctx.langgraph_config
        )
    except Exception as e:
        log.error("query.sync.failed", trace_id=ctx.trace_id, error=str(e), exc_info=True)
        raise HTTPException(500, f"Ошибка при выполнении запроса: {e}") from e

    sources = [SourceReference(**s) for s in final_state.get("sources", [])]
    return QueryResponse(
        answer=final_state.get("generation", ""),
        sources=sources,
        trace_id=ctx.trace_id,
        query_type=final_state.get("query_type", ""),
        iterations=final_state.get("iterations", 0),
    )


@router.get("/health")
async def query_health(request: Request):
    """Проверяет что граф доступен."""
    try:
        graph = request.app.state.graph
        return {"status": "ok", "nodes": list(graph.nodes.keys())}
    except Exception as e:
        raise HTTPException(503, f"Graph error: {e}") from e
