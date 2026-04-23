from __future__ import annotations

from langchain_core.documents import Document
from typing_extensions import TypedDict

from app.schemas.tender import TenderFilters
from app.schemas.user import UserPreferences


class GraphState(TypedDict):
    # входные данные
    query: str
    filters: TenderFilters | None
    top_k: int
    user_id: str | None

    # сессионный контекст пользователя (живёт всю сессию)
    user_preferences: UserPreferences | None

    # промежуточные данные
    query_type: str  # factual | comparative | analytical
    rewritten_queries: list[str]
    retrieved_docs: list[Document]
    graded_docs: list[Document]

    # результат
    generation: str
    sources: list[dict]

    # оценки и управление петлями
    hallucination_score: str  # "yes" | "no"
    iterations: int
    hallucination_retries: int

    # observability
    trace_id: str
