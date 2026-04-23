"""
Singleton-контейнер зависимостей приложения.
Все сервисы создаются один раз при первом обращении (lazy init).
Граф, pipeline и retriever получают одни и те же экземпляры (DIP).
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from app.config import settings
from app.ingestion.indexer import TenderIndexer, make_qdrant_client
from app.ingestion.pipeline import IngestionPipeline, make_pipeline
from app.llm_factory import get_embeddings
from app.observability.langfuse import get_callback_handler
from app.observability.logging import get_logger, trace_id_var
from app.retrieval.reranker import get_reranker
from app.retrieval.retriever import HybridRetriever

log = get_logger(__name__)


@dataclass
class RequestContext:
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    langgraph_config: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.trace_id = trace_id_var.get() or str(uuid.uuid4())
        trace_id_var.set(self.trace_id)
        cb = get_callback_handler(trace_id=self.trace_id)
        self.langgraph_config = {"callbacks": [cb] if cb else [], "run_name": self.trace_id}


def get_request_context() -> RequestContext:
    return RequestContext()


@lru_cache(maxsize=1)
def get_indexer() -> TenderIndexer:
    return TenderIndexer(
        embeddings=get_embeddings(),
        client=make_qdrant_client(),
        collection=settings.qdrant_collection,
    )


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever(
        embeddings=get_embeddings(),
        client=make_qdrant_client(),
        reranker=get_reranker(),
        indexer=get_indexer(),
    )


@lru_cache(maxsize=1)
def get_ingestion_pipeline() -> IngestionPipeline:
    return make_pipeline(indexer=get_indexer())


async def run_ingest_file(
    job_store: dict,
    job_id: str,
    file_path: Path,
    tender_id: str | None,
    description: str | None,
) -> None:
    try:
        job_store[job_id]["status"] = "running"
        result = await asyncio.to_thread(
            get_ingestion_pipeline().ingest_file, file_path, tender_id, description
        )
        job_store[job_id].update({"status": "done", "result": result})
    except Exception as e:
        log.error("ingest.job_failed", job_id=job_id, error=str(e))
        job_store[job_id].update({"status": "error", "error": str(e)})
    finally:
        await asyncio.to_thread(file_path.unlink, True)


async def run_ingest_directory(job_store: dict, job_id: str, directory: Path) -> None:
    try:
        job_store[job_id]["status"] = "running"
        results = await asyncio.to_thread(get_ingestion_pipeline().ingest_directory, directory)
        job_store[job_id].update({"status": "done", "result": results})
    except Exception as e:
        log.error("ingest.batch_failed", job_id=job_id, error=str(e))
        job_store[job_id].update({"status": "error", "error": str(e)})
