"""
Фабрика LLM и Embeddings.
Всё через OpenRouter — единый API-ключ и base_url для LLM, embeddings и reranker.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import settings


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:

    return ChatOpenAI(
        model=settings.llm_model,
        openai_api_key=settings.openrouter_api_key,
        openai_api_base=settings.openrouter_base_url,
        temperature=0,
        max_tokens=4096,
        default_headers={
            "HTTP-Referer": "https://github.com/tender-rag",
            "X-Title": "Tender RAG",
        },
    )


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    if settings.embedding_provider == "openrouter":
        return OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_key=settings.openrouter_api_key,
            openai_api_base=settings.openrouter_base_url,
            check_embedding_ctx_length=False,
        )
    elif settings.embedding_provider == "local":
        return HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    else:
        raise ValueError(f"Unknown embedding provider: {settings.embedding_provider}")
