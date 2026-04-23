"""
Cross-Encoder реранкеры.
BaseReranker — абстрактный интерфейс.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import lru_cache

import httpx
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from app.config import settings
from app.observability.logging import get_logger

log = get_logger(__name__)


class BaseReranker(ABC):
    @abstractmethod
    def rerank(self, query: str, docs: list[Document]) -> list[Document]:
        """Возвращает docs, отсортированные по убыванию релевантности."""
        ...


class LocalCrossEncoderReranker(BaseReranker):
    """sentence-transformers CrossEncoder на CPU."""

    def __init__(self, model_name: str) -> None:

        self._model = CrossEncoder(model_name)
        log.info("reranker.local_loaded", model=model_name)

    def rerank(self, query: str, docs: list[Document]) -> list[Document]:
        if not docs:
            return docs
        scores = self._model.predict([(query, d.page_content) for d in docs]).tolist()
        ranked = sorted(zip(scores, docs, strict=False), key=lambda x: x[0], reverse=True)
        for score, doc in ranked:
            doc.metadata["rerank_score"] = round(score, 4)
        return [doc for _, doc in ranked]


class OpenRouterReranker(BaseReranker):
    """Реранкинг через OpenRouter /rerank (Cohere-compatible)."""

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self._url = f"{base_url.rstrip('/')}/rerank"
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self._model = model
        log.info("reranker.openrouter_init", model=model)

    def rerank(self, query: str, docs: list[Document]) -> list[Document]:
        if not docs:
            return docs
        try:
            resp = httpx.post(
                self._url,
                headers=self._headers,
                json={
                    "model": self._model,
                    "query": query,
                    "documents": [d.page_content for d in docs],
                },
                timeout=30,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            scored = sorted(
                [(r["relevance_score"], docs[r["index"]]) for r in results],
                key=lambda x: x[0],
                reverse=True,
            )
            for score, doc in scored:
                doc.metadata["rerank_score"] = round(score, 4)
            return [doc for _, doc in scored]
        except Exception as e:
            log.warning("reranker.openrouter_failed", error=str(e))
            return docs


@lru_cache(maxsize=1)
def get_reranker() -> BaseReranker:
    if settings.reranker_mode == "local":
        return LocalCrossEncoderReranker(settings.reranker_model)
    if settings.reranker_mode == "openrouter":
        return OpenRouterReranker(
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            model=settings.reranker_model,
        )
    raise ValueError(f"Unknown reranker mode: {settings.reranker_mode}")
