import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.ingest import router as ingest_router
from app.api.query import router as query_router
from app.config import settings
from app.graph.builder import build_graph
from app.observability.langfuse import _init_langfuse
from app.observability.logging import setup_logging, trace_id_var


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    log = structlog.get_logger(__name__)
    log.info("app.starting", env=settings.app_env, llm_model=settings.llm_model)
    _init_langfuse()

    app.state.graph = build_graph()
    app.state.job_store = {}
    log.info("app.graph_ready")
    yield
    log.info("app.shutdown")


app = FastAPI(
    title="Tender RAG API",
    description="Agentic RAG для анализа тендеров РФ по разработке ПО",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def inject_trace_id(request: Request, call_next):
    """Генерирует trace_id для каждого запроса и прокидывает в contextvars."""
    tid = request.headers.get("X-Trace-Id") or str(uuid.uuid4())
    token = trace_id_var.set(tid)
    response = await call_next(request)
    response.headers["X-Trace-Id"] = tid
    trace_id_var.reset(token)
    return response


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    log = structlog.get_logger(__name__)
    log.error("unhandled_exception", path=request.url.path, error=str(exc), exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/health", tags=["system"])
async def health():
    return {"status": "ok", "env": settings.app_env}


app.include_router(ingest_router, prefix="/ingest", tags=["ingestion"])
app.include_router(query_router, prefix="/query", tags=["query"])
