import logging
import sys
from contextvars import ContextVar

import structlog

from app.config import settings

trace_id_var: ContextVar[str] = ContextVar("trace_id", default="")
node_name_var: ContextVar[str] = ContextVar("node_name", default="")


def add_context_vars(logger, method, event_dict):
    """Structlog processor: добавляет trace/node из контекста."""
    if tid := trace_id_var.get():
        event_dict["trace_id"] = tid
    if node := node_name_var.get():
        event_dict["node"] = node
    return event_dict


def setup_logging() -> None:
    is_dev = settings.app_env == "development"

    shared_processors = [
        structlog.contextvars.merge_contextvars,
        add_context_vars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    if is_dev:
        renderer = structlog.dev.ConsoleRenderer()
    else:
        renderer = structlog.processors.JSONRenderer()

    structlog.configure(
        processors=[*shared_processors, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
        foreign_pre_chain=shared_processors,
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(settings.log_level.upper())

    for noisy in ("httpx", "httpcore", "urllib3", "multipart"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str):
    return structlog.get_logger(name)
