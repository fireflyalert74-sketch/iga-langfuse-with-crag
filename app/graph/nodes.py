"""
Узлы LangGraph графа — классы.
BaseNode определяет интерфейс __call__.
Зависимости инжектируются через конструктор.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from app.config import settings
from app.graph.prompts import (
    GENERATOR_PROMPT,
    HALLUCINATION_GRADER_PROMPT,
    MAP_PROMPT,
    PREFERENCES_PROMPT,
    REDUCE_PROMPT,
    REWRITER_PROMPT,
    ROUTER_PROMPT,
)
from app.graph.state import GraphState
from app.observability.logging import get_logger, node_name_var
from app.retrieval.retriever import HybridRetriever
from app.schemas.user import UserPreferences

log = get_logger(__name__)


class BaseNode(ABC):
    name: str

    def __call__(self, state: GraphState) -> dict:
        node_name_var.set(self.name)
        return self.run(state)

    @abstractmethod
    def run(self, state: GraphState) -> dict: ...


class InitializeSessionNode(BaseNode):
    """
    Первый узел графа: извлекает UserPreferences из первого сообщения пользователя.
    Если предпочтения уже заполнены (сессия продолжается) — пропускает LLM-вызов.
    """

    name = "initialize_session"

    def __init__(self, llm: BaseChatModel) -> None:
        self._llm = llm.with_structured_output(UserPreferences)

    def run(self, state: GraphState) -> dict:
        existing = state.get("user_preferences")
        if existing and not existing.is_empty():
            log.info("node.initialize_session.skip", reason="preferences_already_set")
            return {}

        try:
            prefs: UserPreferences = self._llm.invoke(
                PREFERENCES_PROMPT.format_messages(message=state["query"])
            )
        except Exception as e:
            log.warning("node.initialize_session.failed", error=str(e))
            prefs = UserPreferences()

        log.info("node.initialize_session.done", prefs=prefs.model_dump(exclude_none=True))
        return {"user_preferences": prefs}


class RouteQueryNode(BaseNode):
    name = "route_query"

    def __init__(self, llm: BaseChatModel) -> None:
        self._chain = ROUTER_PROMPT | llm | StrOutputParser()

    def run(self, state: GraphState) -> dict:
        log.info("node.route_query", query=state["query"])
        query_type = self._chain.invoke({"query": state["query"]}).strip().lower()
        if query_type not in ("factual", "comparative", "analytical"):
            query_type = "factual"
        log.info("node.route_query.result", query_type=query_type)
        return {"query_type": query_type, "iterations": 0}


class RewriteQueryNode(BaseNode):
    name = "rewrite_query"

    def __init__(self, llm: BaseChatModel) -> None:
        self._chain = REWRITER_PROMPT | llm | StrOutputParser()

    def run(self, state: GraphState) -> dict:
        log.info("node.rewrite_query", iteration=state.get("iterations", 0))
        raw = self._chain.invoke({"query": state["query"], "n": 3})
        lines = [re.sub(r"^\d+[\.\)]\s*", "", l).strip() for l in raw.strip().splitlines()]
        rewritten = [l for l in lines if l][:3]
        all_queries = [state["query"], *rewritten]
        log.info("node.rewrite_query.done", queries=all_queries)
        return {"rewritten_queries": all_queries}


class RetrieveNode(BaseNode):
    name = "retrieve"

    def __init__(self, retriever: HybridRetriever) -> None:
        self._retriever = retriever

    def run(self, state: GraphState) -> dict:
        queries = state.get("rewritten_queries") or [state["query"]]
        filters = state.get("filters")
        top_k = state.get("top_k", 5)
        log.info("node.retrieve", num_queries=len(queries))

        seen: set[str] = set()
        all_docs: list[Document] = []
        for q in queries:
            for doc in self._retriever.retrieve(q, filters=filters, top_k=top_k):
                cid = doc.metadata.get("chunk_id", doc.page_content[:50])
                if cid not in seen:
                    seen.add(cid)
                    all_docs.append(doc)

        threshold = settings.retrieval_min_rerank_score
        graded = [
            doc
            for doc in all_docs
            if doc.metadata.get("rerank_score", doc.metadata.get("rrf_score", 0.0)) >= threshold
        ]

        log.info("node.retrieve.done", total=len(all_docs), graded=len(graded), threshold=threshold)
        return {
            "retrieved_docs": all_docs,
            "graded_docs": graded,
            "iterations": state.get("iterations", 0) + 1,
        }


class GenerateNode(BaseNode):
    name = "generate"

    def __init__(self, llm: BaseChatModel) -> None:
        self._llm = llm
        self._chain = GENERATOR_PROMPT | llm | StrOutputParser()
        self._map_chain = MAP_PROMPT | llm | StrOutputParser()
        self._reduce_chain = REDUCE_PROMPT | llm | StrOutputParser()

    def run(self, state: GraphState) -> dict:
        query = state["query"]
        docs = state.get("graded_docs") or state.get("retrieved_docs", [])
        query_type = state.get("query_type", "factual")
        log.info("node.generate", query_type=query_type, num_docs=len(docs))

        prefs = state.get("user_preferences")
        prefs_context = prefs.to_prompt_context() if prefs else ""

        if query_type == "comparative" and len(docs) > 1:
            generation = self._map_reduce(query, docs)
        else:
            context = "\n\n---\n\n".join(
                f"[{d.metadata.get('tender_id', '?')} / {d.metadata.get('doc_type', '?')}]\n{d.page_content}"
                for d in docs
            )
            if prefs_context:
                context = prefs_context + "\n\n" + context
            generation = self._chain.invoke({"query": query, "context": context})

        seen_tids: dict[str, dict] = {}
        for d in docs:
            tid = d.metadata.get("tender_id", "")
            score = d.metadata.get("rerank_score", d.metadata.get("rrf_score", 0.0))
            if tid not in seen_tids or score > seen_tids[tid]["score"]:
                seen_tids[tid] = {
                    "tender_id": tid,
                    "doc_type": d.metadata.get("doc_type", ""),
                    "chunk_text": d.page_content[:300],
                    "score": score,
                    "page": d.metadata.get("page"),
                }
        sources = list(seen_tids.values())
        log.info("node.generate.done", answer_len=len(generation))
        return {"generation": generation, "sources": sources}

    def _map_reduce(self, query: str, docs: list[Document]) -> str:
        summaries = [
            f"Тендер {d.metadata.get('tender_id', '?')}:\n"
            + self._map_chain.invoke(
                {
                    "query": query,
                    "tender_id": d.metadata.get("tender_id", "?"),
                    "document": d.page_content[:1500],
                }
            )
            for d in docs
        ]
        return self._reduce_chain.invoke({"query": query, "summaries": "\n\n".join(summaries)})


class GradeHallucinationNode(BaseNode):
    name = "grade_hallucination"

    def __init__(self, llm: BaseChatModel) -> None:
        self._chain = HALLUCINATION_GRADER_PROMPT | llm | StrOutputParser()

    def run(self, state: GraphState) -> dict:
        docs = state.get("graded_docs") or state.get("retrieved_docs", [])
        doc_text = "\n\n".join(d.page_content[:500] for d in docs[:5])
        score = (
            self._chain.invoke({"documents": doc_text, "generation": state["generation"]})
            .strip()
            .lower()
        )
        hallucination_score = "yes" if score == "yes" else "no"
        retries = state.get("hallucination_retries", 0) + 1
        log.info("node.grade_hallucination", score=hallucination_score, retries=retries)
        return {
            "hallucination_score": hallucination_score,
            "hallucination_retries": retries,
        }
