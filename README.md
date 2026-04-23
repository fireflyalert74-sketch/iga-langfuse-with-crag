# Tender RAG

Corrective RAG-система для анализа тендеров РФ по разработке ПО.

Построена на **LangGraph** + **FastAPI**. Поддерживает гибридный поиск (dense + sparse), иерархический чанкинг и corrective граф с LLM-оценщиком галлюцинаций.

---

## Стек

| Слой | Технология |
|---|---|
| API-сервер | FastAPI + uvicorn |
| Оркестрация | LangGraph |
| LLM + Embeddings | OpenRouter |
| Reranker | sentence-transformers (local) / OpenRouter `/rerank` |
| Vector DB | Qdrant Cloud |
| Observability | Langfuse Cloud + structlog |

---

## Быстрый старт

### 1. Виртуальное окружение

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -e ".[dev]"
```

### 2. Конфигурация

```bash
cp .env.example .env
```

Минимально необходимые переменные:

```env
OPENROUTER_API_KEY=sk-or-...
QDRANT_URL=https://<cluster-id>.<region>.gcp.cloud.qdrant.io:6333
QDRANT_API_KEY=...
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
```

### 3. Запуск

```bash
python run.py
```

Swagger UI: http://localhost:8000/docs

---

## Конфигурация (.env)

### LLM

| Переменная | Дефолт | Описание |
|---|---|---|
| `OPENROUTER_API_KEY` | — | API-ключ OpenRouter |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | Base URL |
| `LLM_MODEL` | `anthropic/claude-sonnet-4-5` | Любая модель из openrouter.ai/models |

### Embeddings

| Переменная | Дефолт | Описание |
|---|---|---|
| `EMBEDDING_PROVIDER` | `openrouter` | `openrouter` или `local` |
| `EMBEDDING_MODEL` | `openai/text-embedding-3-small` | Модель в формате OpenRouter |

При `local` — HuggingFace model name, например `intfloat/multilingual-e5-large`.

### Reranker

| Переменная | Дефолт | Описание |
|---|---|---|
| `RERANKER_MODE` | `local` | `local` / `openrouter` |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | HF model name для `local`; `cohere/rerank-v3.5` для `openrouter` |

### Qdrant

| Переменная | Дефолт | Описание |
|---|---|---|
| `QDRANT_URL` | — | URL облачного кластера |
| `QDRANT_API_KEY` | — | API-ключ кластера |
| `QDRANT_COLLECTION` | `tenders` | Имя коллекции |
| `QDRANT_TIMEOUT` | `60` | Таймаут запросов, сек |

### Langfuse

| Переменная | Дефолт | Описание |
|---|---|---|
| `LANGFUSE_MODE` | `cloud` | `cloud` или `disabled` |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Хост |
| `LANGFUSE_PUBLIC_KEY` | — | Публичный ключ проекта |
| `LANGFUSE_SECRET_KEY` | — | Секретный ключ проекта |

### Параметры поиска и графа

| Переменная | Дефолт | Описание |
|---|---|---|
| `RETRIEVAL_TOP_K_DENSE` | `20` | Кандидатов из dense-поиска |
| `RETRIEVAL_TOP_K_SPARSE` | `20` | Кандидатов из sparse-поиска |
| `RETRIEVAL_TOP_K_RERANK` | `5` | Финальных документов после reranking |
| `CHUNK_SIZE_PARENT` | `1500` | Размер parent-чанка, символы |
| `CHUNK_SIZE_CHILD` | `300` | Размер child-чанка, символы |
| `CHUNK_OVERLAP` | `50` | Перекрытие между чанками |
| `MAX_REWRITE_ITERATIONS` | `3` | Макс. итераций переформулировки запроса |
| `MAX_HALLUCINATION_RETRIES` | `2` | Макс. попыток перегенерации при галлюцинациях |

---

## Архитектура

### Структура проекта

```
app/
├── main.py              # FastAPI app, middleware, lifespan
├── config.py            # pydantic-settings (все константы и лимиты)
├── dependencies.py      # DI-контейнер: синглтоны сервисов, RequestContext, фоновые задачи
├── llm_factory.py       # фабрика LLM и Embeddings
├── api/
│   ├── ingest.py        # /ingest/*
│   └── query.py         # /query/*
├── ingestion/
│   ├── loader.py        # PDF (PyMuPDF) + DOCX с таблицами
│   ├── chunker.py       # Parent-Child иерархический чанкинг
│   ├── extractor.py     # LLM structured extraction → TenderMeta
│   ├── indexer.py       # Qdrant upsert, payload-индексы, parent_store
│   └── pipeline.py      # loader → chunker → extractor → indexer
├── retrieval/
│   ├── retriever.py     # Dense + Sparse → RRF → Rerank → Parent expansion
│   └── reranker.py      # local CrossEncoder / OpenRouter
├── graph/
│   ├── state.py         # GraphState TypedDict
│   ├── prompts.py       # все промпты
│   ├── nodes.py         # узлы графа
│   ├── edges.py         # условные переходы
│   └── builder.py       # компиляция LangGraph (lru_cache singleton)
├── schemas/
│   ├── tender.py        # TenderMeta, TenderFilters, QueryRequest/Response
│   └── user.py          # UserPreferences
└── observability/
    ├── logging.py       # structlog + contextvars (trace_id, node_name)
    └── langfuse.py      # CallbackHandler, trace URL
```

### LangGraph — граф

```
START
  │
  ▼
initialize_session   ← LLM structured output → UserPreferences из первого сообщения
  │
  ▼
route_query          ← классифицирует запрос: factual / comparative / analytical
  │
  ▼
rewrite_query ◄──────────────────────────┐
  │                                      │
  ▼                                      │ мало релевантных (< 2)
retrieve                                 │ + iterations < MAX_REWRITE_ITERATIONS
  │                                      │
  ▼                                      │
grade_documents ─────────────────────────┘
  │
  │ достаточно документов или лимит итераций
  ▼
generate ◄───────────────────────────────┐
  │                                      │ галлюцинация
  ▼                                      │ + retries < MAX_HALLUCINATION_RETRIES
grade_hallucination ─────────────────────┘
  │
  │ ок или лимит попыток
  ▼
 END
```

| Узел | Описание |
|---|---|
| `initialize_session` | LLM → `UserPreferences`; пропускает если уже заполнено |
| `route_query` | классифицирует тип запроса |
| `rewrite_query` | генерирует 3 переформулировки для расширения покрытия |
| `retrieve` | гибридный поиск по всем переформулировкам, дедупликация |
| `grade_documents` | LLM оценивает каждый документ: релевантен / нет |
| `generate` | генерация ответа; Map-Reduce для comparative; UserPreferences в контексте |
| `grade_hallucination` | проверяет: факты подкреплены документами? |

### Retrieval pipeline

```
query + TenderFilters
  │
  ├─► Dense search  (top_k=20) ─┐
  └─► Sparse search (top_k=20) ─┴─► RRF → top_k×3 → Cross-Encoder rerank → top_k=5
                                                              │
                                                              ▼
                                                 child chunk → parent chunk
```

- **Dense**: cosine similarity через OpenRouter embeddings
- **Sparse**: TF-веса токенов через Qdrant sparse vectors
- **RRF**: Reciprocal Rank Fusion, не требует нормализации скоров
- **Parent-Child**: child (300 симв.) индексируется в Qdrant, в LLM передаётся parent (~1500 симв.)
- **Payload pre-filter**: Qdrant применяет `TenderFilters` до векторного поиска

### Ingestion pipeline

```
PDF / DOCX + (опциональное описание с zakupki.gov.ru)
    │
    ▼
loader      ← PDF постранично (PyMuPDF); DOCX с таблицами → Markdown
    │
    ▼
chunker     ← Parent-Child split; MD5-стабильные chunk_id; parent_id ссылка
    │
    ▼
extractor   ← LLM with_structured_output(TenderMeta)
    │         если есть description: структура из текста, tech_stack из файла
    │         иначе: всё из первых 4000 символов файла
    ▼
indexer     ← Qdrant upsert (dense + sparse vectors + payload); parent → _parent_store
```

---

## Схемы данных

### TenderMeta — что извлекает LLM при ingestion

| Поле | Тип | Описание |
|---|---|---|
| `tender_id` | str | Реестровый номер (`0387200003026000013`) |
| `purchase_name` | str | Наименование закупки |
| `customer` | str | Наименование заказчика |
| `federal_law` | `"44-ФЗ"` / `"223-ФЗ"` / null | Закон-основание |
| `purchase_method` | str | Способ закупки |
| `initial_price` | int / null | НМЦ, руб |
| `deadline_days` | int / null | Срок выполнения, дней |
| `submission_deadline` | str / null | Дата окончания приёма заявок (ISO 8601) |
| `okpd2_codes` | list[str] | Коды ОКПД2 |
| `okved2_codes` | list[str] | Коды ОКВЭД2 |
| `domain` | str | Предметная область: `web` / `mobile` / `integration` / `analytics` / `infrastructure` / `security` / `support` / `other` |
| `doc_type` | str | Тип документа: `tender_description` / `technical_spec` / `contract` |
| `tech_stack` | list[str] | Технологии и ПО |
| `sme_only` | bool | Только для субъектов МСП |

### TenderFilters — фильтры при запросе

| Поле | Qdrant условие | Описание |
|---|---|---|
| `price_min` | `initial_price >= value` | НМЦ от, руб |
| `price_max` | `initial_price <= value` | НМЦ до, руб |
| `sme_only` | `sme_only == value` | Только МСП |
| `federal_law` | `federal_law == value` | `"44-ФЗ"` / `"223-ФЗ"` |
| `domain` | `domain == value` | Предметная область |
| `doc_type` | `doc_type == value` | Тип документа |
| `okpd2_prefix` | `okpd2_codes contains text` | Префикс ОКПД2, напр. `"62"` |
| `tech_stack_includes` | `tech_stack in [...]` | ANY совпадение из списка |

### UserPreferences — сессионный контекст

Извлекаются из первого сообщения узлом `initialize_session`, живут в `GraphState` всю сессию.

| Поле | Тип | Пример |
|---|---|---|
| `regions` | list[str] | `["Москва", "СПб"]` |
| `okpd2_codes` | list[str] | `["62.01"]` |
| `nmck_min` | float / null | `5000000` |
| `nmck_max` | float / null | `50000000` |
| `keywords` | list[str] | `["Python", "СМЭВ"]` |
| `federal_law` | str / null | `"44-ФЗ"` |
| `sme_only` | bool / null | `true` |

---

## API

### `POST /ingest/file`

```bash
curl -X POST http://localhost:8000/ingest/file \
  -F "file=@tender.pdf" \
  -F "tender_id=0387200003026000013" \
  -F "description=Закупка №0387200003026000013. НМЦ: 15 000 000 руб. ОКПД2: 62.01.29.000."
```

Ответ: `{"job_id": "uuid", "status": "pending", "message": "..."}`

### `GET /ingest/status/{job_id}`

Статус задачи: `pending` → `running` → `done` / `error`.

### `POST /ingest/batch`

```bash
curl -X POST http://localhost:8000/ingest/batch -F "directory=/app/data/raw"
```

### `GET /ingest/stats` / `POST /ingest/reindex` / `DELETE /ingest/{tender_id}`

Статистика коллекции, пересоздание payload-индексов, удаление тендера.

---

### `POST /query`

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Какие требования к API в тендерах на 1С?",
    "filters": {"doc_type": "technical_spec", "tech_stack_includes": ["1С"]},
    "top_k": 5
  }'
```

Ответ:
```json
{
  "answer": "...",
  "sources": [{"tender_id": "...", "doc_type": "technical_spec", "chunk_text": "...", "score": 0.92}],
  "trace_id_id": "uuid",
  "query_type": "factual",
  "iterations": 1
}
```

---

## Расширение

**Добавить узел в граф:** написать класс-наследник `BaseNode` в [app/graph/nodes.py](app/graph/nodes.py), зарегистрировать в [app/graph/builder.py](app/graph/builder.py).

**Сменить LLM:** `LLM_MODEL=google/gemini-2.0-flash-001` в `.env`.

**Добавить тип документа:** ключевые слова в `_infer_doc_type` в [app/ingestion/loader.py](app/ingestion/loader.py), новое значение в `_VALID_DOC_TYPES` в [app/schemas/tender.py](app/schemas/tender.py).
