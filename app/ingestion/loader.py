"""
Загрузка документов. Каждый формат — отдельный класс.
DocumentLoaderRegistry выбирает нужный загрузчик по расширению.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path

import fitz
from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document

from app.observability.logging import get_logger

log = get_logger(__name__)

_DOC_TYPE_KEYWORDS: dict[str, list[str]] = {
    "technical_spec": ["тз", "техзадание", "technical", "spec", "tz"],
    "contract": ["контракт", "договор", "contract"],
}


def infer_doc_type(filename: str) -> str:
    name = filename.lower()
    for doc_type, keywords in _DOC_TYPE_KEYWORDS.items():
        if any(kw in name for kw in keywords):
            return doc_type
    return "tender_description"


def infer_tender_id(path: Path) -> str:
    for part in reversed(path.parts):
        match = re.search(r"\d{5,}", part)
        if match:
            return match.group()
    return path.stem


class BaseLoader(ABC):
    """Базовый интерфейс загрузчика."""

    @abstractmethod
    def load(self, file_path: Path, tender_id: str | None = None) -> list[Document]: ...

    def _base_metadata(self, file_path: Path, tender_id: str, page: int = 1) -> dict:
        return {
            "source": str(file_path),
            "filename": file_path.name,
            "tender_id": tender_id,
            "doc_type": infer_doc_type(file_path.name),
            "page": page,
        }


class PdfLoader(BaseLoader):
    def load(self, file_path: Path, tender_id: str | None = None) -> list[Document]:

        tid = tender_id or infer_tender_id(file_path)
        docs: list[Document] = []

        pdf = fitz.open(str(file_path))
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text().strip()
            if not text:
                continue
            docs.append(
                Document(
                    page_content=text,
                    metadata=self._base_metadata(file_path, tid, page_num)
                    | {"total_pages": len(pdf)},
                )
            )

        log.info("loader.pdf_loaded", file=file_path.name, pages=len(docs))
        return docs


class DocxLoader(BaseLoader):
    def load(self, file_path: Path, tender_id: str | None = None) -> list[Document]:

        tid = tender_id or infer_tender_id(file_path)
        docx = DocxDocument(str(file_path))

        blocks: list[str] = []
        for child in docx.element.body.iterchildren():
            tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
            if tag == "p":
                text = Paragraph(child, docx).text.strip()
                if text:
                    blocks.append(text)
            elif tag == "tbl":
                md = self._table_to_markdown(Table(child, docx))
                if md:
                    blocks.append(md)

        full_text = "\n\n".join(blocks)
        log.info(
            "loader.docx_loaded", file=file_path.name, chars=len(full_text), blocks=len(blocks)
        )

        return [
            Document(
                page_content=full_text,
                metadata=self._base_metadata(file_path, tid),
            )
        ]

    @staticmethod
    def _table_to_markdown(table) -> str:
        rows = []
        for i, row in enumerate(table.rows):
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            rows.append("| " + " | ".join(cells) + " |")
            if i == 0:
                rows.append("| " + " | ".join("---" for _ in cells) + " |")
        return "\n".join(rows)


class DocumentLoaderRegistry:
    """
    Реестр загрузчиков по расширению файла (добавить формат = зарегистрировать загрузчик).
    Зависимости инжектируются.
    """

    def __init__(self, loaders: dict[str, BaseLoader] | None = None) -> None:
        self._loaders: dict[str, BaseLoader] = loaders or {
            ".pdf": PdfLoader(),
            ".docx": DocxLoader(),
            ".doc": DocxLoader(),
        }

    def register(self, extension: str, loader: BaseLoader) -> None:
        self._loaders[extension.lower()] = loader

    def load_file(self, file_path: Path, tender_id: str | None = None) -> list[Document]:
        loader = self._loaders.get(file_path.suffix.lower())
        if not loader:
            log.warning("loader.unsupported_format", file=file_path.name, suffix=file_path.suffix)
            return []
        return loader.load(file_path, tender_id)


default_loader_registry = DocumentLoaderRegistry()
