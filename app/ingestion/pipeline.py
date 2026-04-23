from __future__ import annotations

from pathlib import Path

from app.ingestion.chunker import HierarchicalChunker
from app.ingestion.extractor import MetadataExtractor
from app.ingestion.indexer import TenderIndexer
from app.ingestion.loader import DocumentLoaderRegistry, default_loader_registry
from app.llm_factory import get_llm
from app.observability.logging import get_logger

log = get_logger(__name__)


class IngestionPipeline:
    def __init__(
        self,
        loader: DocumentLoaderRegistry,
        chunker: HierarchicalChunker,
        extractor: MetadataExtractor,
        indexer: TenderIndexer,
    ) -> None:
        self._loader = loader
        self._chunker = chunker
        self._extractor = extractor
        self._indexer = indexer

    def ingest_file(
        self,
        file_path: Path,
        tender_id: str | None = None,
        description: str | None = None,
    ) -> dict:
        log.info("pipeline.start", file=file_path.name, has_description=bool(description))

        raw_docs = self._loader.load_file(file_path, tender_id)
        if not raw_docs:
            return {"status": "error", "message": f"Не удалось загрузить {file_path.name}"}

        chunk_result = self._chunker.split(raw_docs)
        meta = self._extractor.extract(
            raw_docs,
            tender_id_hint=tender_id or "",
            description=description or None,
        )
        self._extractor.attach_to_chunks(chunk_result.children, meta)
        self._extractor.attach_to_chunks(chunk_result.parents, meta)
        indexed = self._indexer.index_chunks(chunk_result.children, chunk_result.parents)

        result = {
            "status": "ok",
            "tender_id": meta.tender_id,
            "file": file_path.name,
            "raw_pages": len(raw_docs),
            "parent_chunks": len(chunk_result.parents),
            "child_chunks": len(chunk_result.children),
            "indexed": indexed,
        }
        log.info("pipeline.done", **result)
        return result

    def ingest_directory(self, directory: Path) -> list[dict]:
        results = []
        for path in sorted(directory.rglob("*")):
            if path.suffix.lower() in (".pdf", ".docx", ".doc") and path.is_file():
                results.append(self.ingest_file(path))
        return results


def make_pipeline(indexer: TenderIndexer) -> IngestionPipeline:
    """Фабрика пайплайна — создаёт со всеми зависимостями по умолчанию."""

    return IngestionPipeline(
        loader=default_loader_registry,
        chunker=HierarchicalChunker(),
        extractor=MetadataExtractor(llm=get_llm()),
        indexer=indexer,
    )
