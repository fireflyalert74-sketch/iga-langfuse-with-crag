"""
Иерархический (Parent-Child) чанкинг.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.observability.logging import get_logger

log = get_logger(__name__)


@dataclass
class ChunkResult:
    parents: list[Document] = field(default_factory=list)
    children: list[Document] = field(default_factory=list)


def _stable_id(text: str, prefix: str = "") -> str:
    return f"{prefix}{hashlib.md5(text.encode()).hexdigest()[:12]}"


class HierarchicalChunker:
    """
    Разбивает документы на parent (~1500 символов) и child (~300 символов) чанки.
    Child индексируется векторно; при генерации используется parent (больше контекста).
    """

    def __init__(
        self,
        parent_size: int = settings.chunk_size_parent,
        child_size: int = settings.chunk_size_child,
        overlap: int = settings.chunk_overlap,
    ) -> None:
        separators = ["\n\n", "\n", ". ", " ", ""]
        self._parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_size, chunk_overlap=overlap, separators=separators
        )
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_size, chunk_overlap=overlap, separators=separators
        )

    def split(self, docs: list[Document]) -> ChunkResult:
        result = ChunkResult()
        for doc in docs:
            base_meta = doc.metadata.copy()
            for p_idx, parent in enumerate(self._parent_splitter.split_documents([doc])):
                parent_id = _stable_id(parent.page_content, "p_")
                parent.metadata = {
                    **base_meta,
                    "chunk_id": parent_id,
                    "chunk_type": "parent",
                    "chunk_index": p_idx,
                }
                result.parents.append(parent)

                for c_idx, child in enumerate(self._child_splitter.split_documents([parent])):
                    child_id = _stable_id(child.page_content, "c_")
                    child.metadata = {
                        **base_meta,
                        "chunk_id": child_id,
                        "chunk_type": "child",
                        "chunk_index": c_idx,
                        "parent_id": parent_id,
                    }
                    result.children.append(child)

        log.info(
            "chunker.split_done",
            input_docs=len(docs),
            parents=len(result.parents),
            children=len(result.children),
        )
        return result
