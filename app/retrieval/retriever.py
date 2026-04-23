"""
HybridRetriever: Dense + Sparse → RRF → Cross-Encoder Rerank → Parent expansion.
Зависимости инжектируются: embeddings, reranker, indexer.
"""

from __future__ import annotations

from collections import defaultdict

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient
from qdrant_client import models as qmodels
from qdrant_client.models import FieldCondition, Filter, MatchValue, Range, SparseVector

from app.config import settings
from app.ingestion.indexer import TenderIndexer, build_sparse_vector
from app.observability.logging import get_logger
from app.retrieval.reranker import BaseReranker
from app.schemas.tender import TenderFilters

log = get_logger(__name__)


class QdrantFilterBuilder:
    """Строит Qdrant Filter из TenderFilters."""

    def build(self, filters: TenderFilters | None) -> Filter | None:
        if not filters:
            return None
        conditions = []

        if filters.domain:
            conditions.append(FieldCondition(key="domain", match=MatchValue(value=filters.domain)))
        if filters.doc_type:
            conditions.append(
                FieldCondition(key="doc_type", match=MatchValue(value=filters.doc_type))
            )
        if filters.price_min is not None:
            conditions.append(
                FieldCondition(key="initial_price", range=Range(gte=filters.price_min))
            )
        if filters.price_max is not None:
            conditions.append(
                FieldCondition(key="initial_price", range=Range(lte=filters.price_max))
            )
        if filters.sme_only is not None:
            conditions.append(
                FieldCondition(key="sme_only", match=MatchValue(value=filters.sme_only))
            )
        if filters.federal_law:
            conditions.append(
                FieldCondition(key="federal_law", match=MatchValue(value=filters.federal_law))
            )
        if filters.tech_stack_includes:
            conditions.append(
                FieldCondition(
                    key="tech_stack", match=qmodels.MatchAny(any=filters.tech_stack_includes)
                )
            )
        if filters.okpd2_prefix:
            conditions.append(
                FieldCondition(
                    key="okpd2_codes", match=qmodels.MatchText(text=filters.okpd2_prefix)
                )
            )

        return Filter(must=conditions) if conditions else None


class HybridRetriever:
    """
    Гибридный ретривер.
    Инжектирует: embeddings, qdrant client, reranker, indexer.
    """

    def __init__(
        self,
        embeddings: Embeddings,
        client: QdrantClient,
        reranker: BaseReranker,
        indexer: TenderIndexer,
        collection: str = settings.qdrant_collection,
        top_k_dense: int = settings.retrieval_top_k_dense,
        top_k_sparse: int = settings.retrieval_top_k_sparse,
    ) -> None:
        self._embeddings = embeddings
        self._client = client
        self._reranker = reranker
        self._indexer = indexer
        self._collection = collection
        self._top_k_dense = top_k_dense
        self._top_k_sparse = top_k_sparse
        self._filter_builder = QdrantFilterBuilder()

    def retrieve(
        self,
        query: str,
        filters: TenderFilters | None = None,
        top_k: int = settings.retrieval_top_k_rerank,
    ) -> list[Document]:
        qdrant_filter = self._filter_builder.build(filters)

        dense_docs = self._dense_search(query, qdrant_filter)
        sparse_docs = self._sparse_search(query, qdrant_filter)

        log.info("retriever.search_done", dense_hits=len(dense_docs), sparse_hits=len(sparse_docs))

        candidates = self._rrf(dense_docs, sparse_docs)[: top_k * 3]
        reranked = self._reranker.rerank(query, candidates)[:top_k]
        return self._expand_to_parents(reranked)

    def _dense_search(self, query: str, qdrant_filter: Filter | None) -> list[Document]:
        vec = self._embeddings.embed_query(query)
        response = self._client.query_points(
            collection_name=self._collection,
            query=vec,
            using="dense",
            limit=self._top_k_dense,
            query_filter=qdrant_filter,
            with_payload=True,
        )
        return [self._point_to_doc(r, "dense_score") for r in response.points]

    def _sparse_search(self, query: str, qdrant_filter: Filter | None) -> list[Document]:
        sv = build_sparse_vector(query)
        response = self._client.query_points(
            collection_name=self._collection,
            query=SparseVector(indices=sv.indices, values=sv.values),
            using="sparse",
            limit=self._top_k_sparse,
            query_filter=qdrant_filter,
            with_payload=True,
        )
        return [self._point_to_doc(r, "sparse_score") for r in response.points]

    @staticmethod
    def _point_to_doc(point, score_key: str) -> Document:
        return Document(
            page_content=point.payload.get("chunk_text", ""),
            metadata={k: v for k, v in point.payload.items() if k != "chunk_text"}
            | {score_key: point.score},
        )

    @staticmethod
    def _rrf(*ranked_lists: list[Document], k: int = 60) -> list[Document]:
        scores: dict[str, float] = defaultdict(float)
        doc_map: dict[str, Document] = {}
        for ranked in ranked_lists:
            for rank, doc in enumerate(ranked, start=1):
                cid = doc.metadata.get("chunk_id", doc.page_content[:50])
                scores[cid] += 1.0 / (k + rank)
                doc_map[cid] = doc
        result = []
        for cid in sorted(scores, key=lambda x: scores[x], reverse=True):
            doc_map[cid].metadata["rrf_score"] = round(scores[cid], 6)
            result.append(doc_map[cid])
        return result

    def _expand_to_parents(self, docs: list[Document]) -> list[Document]:
        final: list[Document] = []
        seen: set[str] = set()
        retrieval_keys = ("rrf_score", "rerank_score", "dense_score", "sparse_score")

        for doc in docs:
            parent_id = doc.metadata.get("parent_id")
            if parent_id and parent_id not in seen:
                parent = self._indexer.get_parent(parent_id)
                if parent:
                    parent.metadata.update(
                        {k: v for k, v in doc.metadata.items() if k in retrieval_keys}
                    )
                    final.append(parent)
                    seen.add(parent_id)
                    continue
            cid = doc.metadata.get("chunk_id", "")
            if cid not in seen:
                final.append(doc)
                seen.add(cid)

        log.info("retriever.pipeline_done", final=len(final))
        return final
