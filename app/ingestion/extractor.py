"""
Структурированное извлечение метаданных тендера через LLM.

Два режима:
  - extract(docs)              : LLM читает первые страницы документа (старый путь)
  - extract(docs, description) : структурные поля берутся из description,
                                 tech_stack вытаскивается из текста файла

Это позволяет передавать краткое описание с сайта закупок (где есть НМЦ, ОКПД2, закон)
и не гонять LLM по всему объёму PDF ради полей, которые там часто не повторяются.
"""

from __future__ import annotations

import json

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from app.observability.logging import get_logger
from app.schemas.tender import TenderMeta

log = get_logger(__name__)

# промпт 1: структурные поля из описания тендера
_DESCRIPTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Ты — эксперт по тендерам РФ (44-ФЗ и 223-ФЗ).
Извлеки структурированные данные из краткого описания закупки.
Если поле не найдено — верни null / пустой список / false.
Возвращай ТОЛЬКО валидный JSON без пояснений.""",
        ),
        (
            "human",
            """Описание закупки:

{description}

Верни JSON строго по этой схеме:
{{
  "tender_id": "реестровый номер извещения (только цифры) или 'unknown'",
  "purchase_name": "наименование закупки",
  "customer": "полное наименование заказчика",
  "federal_law": "44-ФЗ или 223-ФЗ или null",
  "purchase_method": "способ осуществления закупки (аукцион / конкурс / запрос котировок / ...)",
  "initial_price": начальная (максимальная) цена договора целым числом рублей или null,
  "deadline_days": срок выполнения работ в днях целым числом или null,
  "submission_deadline": "дата окончания подачи заявок в формате YYYY-MM-DD или null",
  "okpd2_codes": ["список кодов ОКПД2, напр. 62.01.29.000"],
  "okved2_codes": ["список кодов ОКВЭД2, напр. 62.01"],
  "tech_stack": [],
  "sme_only": true если закупка только для субъектов МСП иначе false,
  "domain": "одно из: web | mobile | integration | analytics | infrastructure | security | support | other",
  "doc_type": "одно из: tender_description | technical_spec | contract"
}}""",
        ),
    ]
)

# промпт 2: tech_stack из текста документа
_TECH_STACK_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Ты — технический аналитик. Извлеки из текста тендерной документации
список конкретных технологий, программных продуктов и платформ.
Верни только JSON-массив строк без пояснений. Если технологий нет — верни [].
Примеры: ["Python", "PostgreSQL", "1С:Предприятие 8", "Kubernetes", "REST API"]""",
        ),
        ("human", "{text}"),
    ]
)

#  промпт 3: всё из документа
_FULL_DOC_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Ты — эксперт по анализу тендеров на разработку ПО в России (44-ФЗ и 223-ФЗ).
Извлеки структурированные данные из текста тендерной документации с zakupki.gov.ru.
Если поле не найдено — верни null / пустой список / false.
Возвращай ТОЛЬКО валидный JSON без пояснений.""",
        ),
        (
            "human",
            """Документ:

{text}

Верни JSON строго по этой схеме:
{{
  "tender_id": "реестровый номер извещения (только цифры) или 'unknown'",
  "purchase_name": "наименование закупки",
  "customer": "полное наименование заказчика",
  "federal_law": "44-ФЗ или 223-ФЗ или null",
  "purchase_method": "способ осуществления закупки (аукцион / конкурс / запрос котировок / ...)",
  "initial_price": начальная (максимальная) цена договора целым числом рублей или null,
  "deadline_days": срок выполнения работ в днях целым числом или null,
  "submission_deadline": "дата окончания подачи заявок в формате YYYY-MM-DD или null",
  "okpd2_codes": ["список кодов ОКПД2, напр. 62.01.29.000"],
  "okved2_codes": ["список кодов ОКВЭД2, напр. 62.01"],
  "tech_stack": ["список конкретных технологий и ПО, упомянутых в документе"],
  "sme_only": true если закупка только для субъектов МСП иначе false,
  "domain": "одно из: web | mobile | integration | analytics | infrastructure | security | support | other",
  "doc_type": "одно из: tender_description | technical_spec | contract"
}}""",
        ),
    ]
)


class MetadataExtractor:
    """
    Извлекает TenderMeta из документа.

    Если передано description — структурные поля (НМЦ, ОКПД2, закон, ...) читаются из него,
    LLM отдельным вызовом вытаскивает tech_stack из текста файла.
    Без description — один вызов по первым страницам документа.
    """

    def __init__(self, llm: BaseChatModel) -> None:
        self._meta_from_desc = _DESCRIPTION_PROMPT | llm.with_structured_output(TenderMeta)
        self._tech_chain = _TECH_STACK_PROMPT | llm
        self._full_doc_chain = _FULL_DOC_PROMPT | llm.with_structured_output(TenderMeta)

    def extract(
        self,
        docs: list[Document],
        tender_id_hint: str = "",
        description: str | None = None,
    ) -> TenderMeta:
        try:
            if description:
                meta = self._extract_from_description(description, docs)
            else:
                meta = self._extract_from_doc(docs)

            if meta.tender_id in ("unknown", "", None) and tender_id_hint:
                meta.tender_id = tender_id_hint

            log.info(
                "extractor.meta_extracted",
                tender_id=meta.tender_id,
                domain=meta.domain,
                federal_law=meta.federal_law,
                initial_price=meta.initial_price,
                tech_stack_count=len(meta.tech_stack),
            )
            return meta

        except Exception as e:
            log.warning("extractor.failed", error=str(e), tender_id=tender_id_hint)
            return TenderMeta(tender_id=tender_id_hint or "unknown")

    def _extract_from_description(self, description: str, docs: list[Document]) -> TenderMeta:
        """Структура из description, tech_stack из файла."""
        meta: TenderMeta = self._meta_from_desc.invoke({"description": description})

        file_text = "\n\n".join(d.page_content for d in docs)[:6000]
        try:
            raw = self._tech_chain.invoke({"text": file_text})
            content = raw.content if hasattr(raw, "content") else str(raw)

            start, end = content.find("["), content.rfind("]")
            if start != -1 and end != -1:
                tech_stack = json.loads(content[start : end + 1])
                if isinstance(tech_stack, list):
                    meta.tech_stack = [str(t) for t in tech_stack if t]
        except Exception as e:
            log.warning("extractor.tech_stack_failed", error=str(e))

        return meta

    def _extract_from_doc(self, docs: list[Document]) -> TenderMeta:
        """Всё из первых страниц документа (fallback)."""
        preview = "\n\n".join(d.page_content for d in docs[:3])[:4000]
        return self._full_doc_chain.invoke({"text": preview})

    @staticmethod
    def attach_to_chunks(chunks: list[Document], meta: TenderMeta) -> list[Document]:
        meta_dict = meta.model_dump()
        for chunk in chunks:
            chunk.metadata.update(meta_dict)
        return chunks
