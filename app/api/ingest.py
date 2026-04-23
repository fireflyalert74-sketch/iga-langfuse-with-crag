"""
Ingestion API.

POST   /ingest/file            — загрузить один файл (multipart/form-data)
POST   /ingest/batch           — запустить ingestion папки на сервере
GET    /ingest/status/{job_id} — статус фоновой задачи
GET    /ingest/stats           — статистика коллекции
POST   /ingest/reindex         — создать payload-индексы (идемпотентно)
DELETE /ingest/{tender_id}     — удалить тендер из индекса
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Request, UploadFile

from app.dependencies import get_indexer, run_ingest_directory, run_ingest_file
from app.observability.logging import get_logger
from app.schemas.tender import IngestResponse, IngestStatsResponse

router = APIRouter()
log = get_logger(__name__)


@router.post("/file", response_model=IngestResponse)
async def ingest_file_endpoint(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    tender_id: str | None = Form(default=None),
    description: str | None = Form(
        default=None,
        description="Текстовое описание тендера с сайта закупок (НМЦ, ОКПД2, заказчик, ...). "
        "Если передано — LLM структурирует метаданные из него, а tech_stack вытаскивает из файла.",
    ),
):
    suffix = Path(file.filename or "doc").suffix.lower()
    if suffix not in (".pdf", ".docx", ".doc"):
        raise HTTPException(400, f"Неподдерживаемый формат: {suffix}")

    content = await file.read()
    fd, tmp = tempfile.mkstemp(suffix=suffix)
    try:
        await asyncio.to_thread(os.write, fd, content)
    finally:
        os.close(fd)

    job_store = request.app.state.job_store
    job_id = str(uuid.uuid4())
    job_store[job_id] = {"status": "pending", "filename": file.filename}
    background_tasks.add_task(run_ingest_file, job_store, job_id, Path(tmp), tender_id, description)

    log.info("ingest.file_queued", job_id=job_id, filename=file.filename)
    return IngestResponse(
        job_id=job_id, status="pending", message=f"Файл {file.filename} поставлен в очередь"
    )


@router.post("/batch", response_model=IngestResponse)
async def ingest_batch_endpoint(
    request: Request,
    background_tasks: BackgroundTasks,
    directory: str = Form(..., description="Путь к папке на сервере"),
):
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        raise HTTPException(400, f"Папка не найдена: {directory}")

    job_store = request.app.state.job_store
    job_id = str(uuid.uuid4())
    job_store[job_id] = {"status": "pending", "directory": directory}
    background_tasks.add_task(run_ingest_directory, job_store, job_id, dir_path)

    log.info("ingest.batch_queued", job_id=job_id, directory=directory)
    return IngestResponse(
        job_id=job_id, status="pending", message=f"Batch ingestion из {directory} запущен"
    )


@router.get("/status/{job_id}")
async def get_job_status(request: Request, job_id: str):
    job_store = request.app.state.job_store
    if job_id not in job_store:
        raise HTTPException(404, f"Job {job_id} не найден")
    return job_store[job_id]


@router.get("/stats", response_model=IngestStatsResponse)
async def get_stats():
    try:
        stats = await asyncio.to_thread(get_indexer().get_stats)
        return IngestStatsResponse(**stats)
    except Exception as e:
        raise HTTPException(503, f"Qdrant недоступен: {e}") from e


@router.post("/reindex")
async def reindex_payload():
    try:
        await asyncio.to_thread(get_indexer().ensure_payload_indexes)
        return {"status": "ok", "message": "Payload indexes ensured"}
    except Exception as e:
        raise HTTPException(503, f"Qdrant недоступен: {e}") from e


@router.delete("/{tender_id}")
async def delete_tender_endpoint(tender_id: str):
    try:
        removed = await asyncio.to_thread(get_indexer().delete_tender, tender_id)
        log.info("ingest.tender_deleted", tender_id=tender_id, removed=removed)
        return {"tender_id": tender_id, "removed_parents": removed}
    except Exception as e:
        raise HTTPException(500, f"Ошибка удаления: {e}") from e
