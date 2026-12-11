"""Correlation-ID based structured tracing for the RAG pipeline.

Only operational metadata is logged. API keys, database passwords, and full
credential-bearing URLs must never be passed to :func:`trace_log`.
"""
from __future__ import annotations

import json
import logging
import uuid
from typing import Any

TRACE_LOGGER = logging.getLogger("egypt_news.rag_trace")

if not TRACE_LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    TRACE_LOGGER.addHandler(_handler)
    TRACE_LOGGER.setLevel(logging.INFO)
    TRACE_LOGGER.propagate = False


def new_trace_id() -> str:
    """Return a short correlation ID suitable for one question lifecycle."""
    return uuid.uuid4().hex[:12]


def trace_log(trace_id: str | None, stage: str, **fields: Any) -> None:
    """Emit one structured pipeline stage without exposing secrets.

    Values are JSON-serialized with ``default=str`` so datetimes and UUIDs are
    safe. Long strings are truncated to keep traces readable.
    """
    safe_fields: dict[str, Any] = {}
    for key, value in fields.items():
        if isinstance(value, str) and len(value) > 400:
            value = value[:400] + "..."
        safe_fields[key] = value
    try:
        payload = json.dumps(safe_fields, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        payload = json.dumps({key: str(value) for key, value in safe_fields.items()}, ensure_ascii=False)
    TRACE_LOGGER.info("trace_id=%s stage=%s %s", trace_id or "-", stage, payload)


__all__ = ["TRACE_LOGGER", "new_trace_id", "trace_log"]
