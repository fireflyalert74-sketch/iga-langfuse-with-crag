"""
Индексация чанков в Qdrant.
TenderIndexer инкапсулирует клиент, parent_store и всю логику upsert/delete.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient
from qdrant_client import models as qmodels
from qdrant_client.models import (
    Distance,
    PayloadSchemaType,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from app.config import settings
from app.observability.logging import get_logger

log = get_logger(__name__)

_PAYLOAD_INDEXES: dict[str, PayloadSchemaType] = {
    "tender_id": PayloadSchemaType.KEYWORD,
    "doc_type": PayloadSchemaType.KEYWORD,
    "domain": PayloadSchemaType.KEYWORD,
    "federal_law": PayloadSchemaType.KEYWORD,
    "tech_stack": PayloadSchemaType.KEYWORD,
    "okpd2_codes": PayloadSchemaType.KEYWORD,
    "okved2_codes": PayloadSchemaType.KEYWORD,
    "sme_only": PayloadSchemaType.BOOL,
    "initial_price": PayloadSchemaType.INTEGER,
    "deadline_days": PayloadSchemaType.INTEGER,
}


# как выглядит SparseVector в памяти
# indices: [123, 888]
# values: [0.66, 0.33]
# вместо разреженного вектора [0, 0, 0, ..., 0.66, ..., 0, ..., 0.33, ..., 0]
def build_sparse_vector(text: str) -> SparseVector:
    tokens = text.lower().split()
    if not tokens:
        return SparseVector(indices=[0], values=[0.0])
    counts = Counter(tokens)
    total = sum(counts.values())
    return SparseVector(
        indices=[hash(t) % (2**20) for t in counts],
        values=[c / total for c in counts.values()],
    )


class TenderIndexer:
    """
    Отвечает за индексацию и удаление тендеров из Qdrant.
    Embeddings инжектируются.
    """

    def __init__(self, embeddings: Embeddings, client: QdrantClient, collection: str) -> None:
        self._embeddings = embeddings
        self._client = client
        self._collection = collection
        self._parent_store: dict[str, Document] = {}

    def ensure_collection(self, vector_size: int) -> None:
        """Проверка существования коллекции."""
        existing = {c.name for c in self._client.get_collections().collections}
        if self._collection not in existing:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config={"dense": VectorParams(size=vector_size, distance=Distance.COSINE)},
                sparse_vectors_config={
                    "sparse": SparseVectorParams(index=SparseIndexParams(on_disk=False))
                },
            )
            log.info("indexer.collection_created", collection=self._collection)
        self.ensure_payload_indexes()

    def ensure_payload_indexes(self) -> None:
        for field, schema_type in _PAYLOAD_INDEXES.items():
            try:
                self._client.create_payload_index(
                    collection_name=self._collection,
                    field_name=field,
                    field_schema=schema_type,
                )
            except Exception:
                pass
        log.info("indexer.payload_indexes_ensured", collection=self._collection)

    def index_chunks(self, children: list[Document], parents: list[Document]) -> int:
        for p in parents:
            self._parent_store[p.metadata["chunk_id"]] = p

        sample_vec = self._embeddings.embed_query(children[0].page_content)
        self.ensure_collection(len(sample_vec))

        total = 0
        batch_size = 64
        for i in range(0, len(children), batch_size):
            batch = children[i : i + batch_size]
            dense_vecs = self._embeddings.embed_documents([c.page_content for c in batch])
            points = [
                PointStruct(
                    id=abs(hash(doc.metadata["chunk_id"])) % (2**63),
                    vector={
                        "dense": dense,
                        "sparse": build_sparse_vector(doc.page_content),
                    },
                    payload={**doc.metadata, "chunk_text": doc.page_content},
                )
                for doc, dense in zip(batch, dense_vecs)
            ]
            self._client.upsert(collection_name=self._collection, points=points, wait=True)
            total += len(points)
            log.info("indexer.batch_upserted", batch=i // batch_size + 1, count=len(points))

        log.info("indexer.done", total_indexed=total)
        return total

    def get_parent(self, parent_id: str) -> Document | None:
        return self._parent_store.get(parent_id)

    def delete_tender(self, tender_id: str) -> int:
        self.ensure_payload_indexes()
        self._client.delete(
            collection_name=self._collection,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="tender_id",
                            match=qmodels.MatchValue(value=tender_id),
                        )
                    ]
                )
            ),
        )
        to_remove = [
            k for k, v in self._parent_store.items() if v.metadata.get("tender_id") == tender_id
        ]
        for k in to_remove:
            del self._parent_store[k]
        log.info("indexer.tender_deleted", tender_id=tender_id)
        return len(to_remove)

    def get_stats(self) -> dict:
        count = self._client.count(self._collection).count
        tender_ids: set[str] = set()
        offset = None
        while True:
            records, offset = self._client.scroll(
                collection_name=self._collection,
                limit=1000,
                offset=offset,
                with_payload=["tender_id"],
                with_vectors=False,
            )
            for r in records:
                if tid := (r.payload or {}).get("tender_id"):
                    tender_ids.add(tid)
            if offset is None:
                break
        return {
            "collection": self._collection,
            "total_chunks": count,
            "total_tenders": len(tender_ids),
        }


def make_qdrant_client() -> QdrantClient:
    kwargs: dict[str, Any] = {
        "url": settings.qdrant_url,
        "timeout": settings.qdrant_timeout,
    }
    if settings.qdrant_api_key:
        kwargs["api_key"] = settings.qdrant_api_key
    return QdrantClient(**kwargs)
