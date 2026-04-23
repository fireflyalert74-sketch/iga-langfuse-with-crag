from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class TenderMeta(BaseModel):
    """
    Метаданные тендера по 223-ФЗ / 44-ФЗ, извлекаемые LLM из документа.
    Поля отражают реальную структуру закупок на zakupki.gov.ru / torgi.gov.ru.
    """

    # Идентификация
    tender_id: str = Field(description="Реестровый номер извещения (напр. 32615903675)")
    purchase_name: str | None = Field(default="", description="Наименование закупки")
    customer: str | None = Field(default="", description="Полное наименование заказчика")
    federal_law: Literal["44-ФЗ", "223-ФЗ"] | None = Field(
        default=None, description="Закон-основание: 44-ФЗ или 223-ФЗ"
    )
    purchase_method: str = Field(
        default="",
        description="Способ осуществления закупки (аукцион, конкурс, запрос котировок, ...)",
    )

    # Финансы
    initial_price: int | None = Field(
        default=None, description="Начальная (максимальная) цена договора (НМЦ), руб"
    )

    # Сроки
    deadline_days: int | None = Field(default=None, description="Срок выполнения работ, дней")
    submission_deadline: str | None = Field(
        default=None, description="Дата окончания подачи заявок (ISO 8601)"
    )

    # Классификация закупки
    okpd2_codes: list[str] = Field(
        default_factory=list, description="Коды ОКПД2 (напр. ['62.01.29.000', '58.29.21.000'])"
    )
    okved2_codes: list[str] = Field(
        default_factory=list, description="Коды ОКВЭД2 (напр. ['62.01', '62.02'])"
    )

    # Технические требования
    tech_stack: list[str] = Field(default_factory=list, description="Упомянутые технологии и ПО")
    sme_only: bool = Field(
        default=False, description="Закупка только для субъектов МСП (малый и средний бизнес)"
    )

    # Классификация для поиска
    domain: str = Field(
        default="other",
        description="Предметная область ПО: web | mobile | integration | analytics | infrastructure | security | support | other",
    )
    doc_type: str = Field(
        default="tender_description",
        description="Тип документа: tender_description | technical_spec | contract",
    )


_VALID_DOMAINS = {
    "web",
    "mobile",
    "integration",
    "analytics",
    "infrastructure",
    "security",
    "support",
    "other",
}
_VALID_DOC_TYPES = {"tender_description", "technical_spec", "contract"}


class TenderFilters(BaseModel):
    """
    Фильтры для поиска тендеров через metadata payload Qdrant.

    domain   — предметная область ПО (см. TenderMeta.domain)
    doc_type — тип документа (tender_description | technical_spec | contract)
    """

    price_min: int | None = Field(default=None, description="НМЦ от (руб)")
    price_max: int | None = Field(default=None, description="НМЦ до (руб)")
    sme_only: bool | None = None
    federal_law: Literal["44-ФЗ", "223-ФЗ"] | None = None
    domain: str | None = Field(
        default=None,
        description="web | mobile | integration | analytics | infrastructure | security | support | other",
    )
    doc_type: str | None = Field(
        default=None,
        description="tender_description | technical_spec | contract",
    )
    okpd2_prefix: str | None = Field(
        default=None, description="Префикс ОКПД2 для фильтрации (напр. '62')"
    )
    tech_stack_includes: list[str] | None = None

    @field_validator("domain", mode="before")
    @classmethod
    def validate_domain(cls, v):
        if v in (None, "", "string"):
            return None
        if v not in _VALID_DOMAINS:
            raise ValueError(f"domain must be one of {_VALID_DOMAINS}, got '{v}'")
        return v

    @field_validator("doc_type", mode="before")
    @classmethod
    def validate_doc_type(cls, v):
        if v in (None, "", "string"):
            return None
        if v not in _VALID_DOC_TYPES:
            raise ValueError(f"doc_type must be one of {_VALID_DOC_TYPES}, got '{v}'")
        return v

    @field_validator("tech_stack_includes", "okpd2_prefix", mode="before")
    @classmethod
    def reject_empty(cls, v):
        if not v:
            return None
        return v


class SourceReference(BaseModel):
    tender_id: str
    doc_type: str
    chunk_text: str
    score: float
    page: int | None = None


class QueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    filters: TenderFilters | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    user_id: str | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceReference]
    trace_id: str
    query_type: str
    iterations: int


class IngestResponse(BaseModel):
    job_id: str
    status: str
    message: str


class IngestStatsResponse(BaseModel):
    collection: str
    total_chunks: int
    total_tenders: int
