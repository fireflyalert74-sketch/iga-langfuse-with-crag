from __future__ import annotations

from pydantic import BaseModel, Field


class UserPreferences(BaseModel):
    """
    Структурированные предпочтения пользователя, извлекаемые LLM из первого сообщения.
    Живут в GraphState всю сессию и используются для обогащения запросов и генерации.
    """

    regions: list[str] = Field(
        default_factory=list,
        description="Интересующие регионы РФ (напр. ['Москва', 'Санкт-Петербург'])",
    )
    okpd2_codes: list[str] = Field(
        default_factory=list,
        description="Коды или префиксы ОКПД2 (напр. ['62.01', '62.02'])",
    )
    nmck_min: float | None = Field(
        default=None, description="Минимальная НМЦ интересующих тендеров, руб"
    )
    nmck_max: float | None = Field(
        default=None, description="Максимальная НМЦ интересующих тендеров, руб"
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="Ключевые слова / технологии / домены интереса",
    )
    federal_law: str | None = Field(
        default=None, description="Предпочитаемый закон: '44-ФЗ' или '223-ФЗ'"
    )
    sme_only: bool | None = Field(default=None, description="Интересуют только закупки для МСП")

    def is_empty(self) -> bool:
        return not any(
            [
                self.regions,
                self.okpd2_codes,
                self.nmck_min,
                self.nmck_max,
                self.keywords,
                self.federal_law,
                self.sme_only,
            ]
        )

    def to_prompt_context(self) -> str:
        """Форматирует предпочтения в строку для добавления в промпт генерации."""
        if self.is_empty():
            return ""
        lines = ["Предпочтения пользователя:"]
        if self.regions:
            lines.append(f"  Регионы: {', '.join(self.regions)}")
        if self.okpd2_codes:
            lines.append(f"  ОКПД2: {', '.join(self.okpd2_codes)}")
        if self.nmck_min or self.nmck_max:
            lo = f"от {self.nmck_min:,.0f} руб" if self.nmck_min else ""
            hi = f"до {self.nmck_max:,.0f} руб" if self.nmck_max else ""
            lines.append(f"  НМЦ: {' '.join(filter(None, [lo, hi]))}")
        if self.keywords:
            lines.append(f"  Ключевые слова: {', '.join(self.keywords)}")
        if self.federal_law:
            lines.append(f"  Закон: {self.federal_law}")
        if self.sme_only:
            lines.append("  Только закупки для МСП")
        return "\n".join(lines)
