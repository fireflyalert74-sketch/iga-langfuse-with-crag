from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM (OpenRouter) ---
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str = "anthropic/claude-sonnet-4-5"  # любая модель из OpenRouter

    # --- Embeddings ---
    # Provider: "openrouter" | "local"
    embedding_provider: Literal["openrouter", "local"] = "openrouter"
    embedding_model: str = "openai/text-embedding-3-small"  # формат OpenRouter

    # --- Qdrant (всегда через API) ---
    qdrant_url: str = "https://localhost:6333"  # заменить на cloud URL
    qdrant_api_key: str = ""
    qdrant_collection: str = "tenders"
    qdrant_timeout: int = 60  # секунды

    # --- Cross-Encoder Reranker ---
    reranker_mode: Literal["local", "api", "openrouter"] = "local"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_api_url: str = ""  # только для mode=api (HF Inference API)
    reranker_api_key: str = ""  # только для mode=api

    # --- Langfuse ---
    langfuse_mode: Literal["cloud", "disabled"] = "cloud"
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_tracing_transport: str = ""

    # --- App ---
    app_env: Literal["development", "production"] = "development"
    log_level: str = "INFO"

    # --- Retrieval params ---
    retrieval_top_k_dense: int = 20
    retrieval_top_k_sparse: int = 20
    retrieval_top_k_rerank: int = 5
    chunk_size_parent: int = 1500
    chunk_size_child: int = 300
    chunk_overlap: int = 50

    # --- Graph loop limits ---
    max_rewrite_iterations: int = 3
    max_hallucination_retries: int = 2
    retrieval_min_rerank_score: float = 0.0  # порог отсечения по rerank_score; 0.0 = без отсечения


settings = Settings()
