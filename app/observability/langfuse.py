from __future__ import annotations

from functools import lru_cache

from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

from app.config import settings
from app.observability.logging import get_logger

log = get_logger(__name__)


@lru_cache(maxsize=1)
def _init_langfuse() -> bool:
    """Инициализирует глобальный Langfuse клиент один раз."""
    if settings.langfuse_mode == "disabled":
        return False
    try:
        Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        log.info("langfuse.connected", host=settings.langfuse_host)
        return True
    except Exception as e:
        log.warning("langfuse.init_failed", error=str(e))
        return False


def get_callback_handler(
    trace_id: str | None = None,
) -> CallbackHandler | None:
    try:
        handler = CallbackHandler()
        log.info("langfuse.callback_created", trace_id=trace_id)
        return handler
    except Exception as e:
        log.warning("langfuse.callback_failed", error=str(e))
        return None
