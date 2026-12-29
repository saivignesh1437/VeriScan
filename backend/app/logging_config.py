"""Structured logging with automatic secret redaction."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict

_SECRET_PATTERNS = [
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(tvly-[0-9A-Za-z\-_]{16,})"),
    re.compile(r"(Bearer\s+[0-9A-Za-z\-_\.]{16,})", re.IGNORECASE),
    re.compile(r"((?:api[_-]?key|token|secret|password)\s*[=:]\s*['\"]?)([^\s'\",;}]{8,})", re.IGNORECASE),
]


def redact_secrets(text: str) -> str:
    """Redact potential API keys, bearer tokens, and secrets from log text."""
    if not text:
        return text
    sanitized = text
    for idx, pattern in enumerate(_SECRET_PATTERNS):
        if idx == 3:
            sanitized = pattern.sub(r"\1[REDACTED]", sanitized)
        else:
            sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized


class SecretRedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            record.args = tuple(
                redact_secrets(a) if isinstance(a, str) else a for a in record.args
            )
        return True


class StructuredFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": redact_secrets(record.getMessage()),
        }
        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            payload["data"] = record.extra_data
        if record.exc_info:
            payload["exc"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    if any(isinstance(h, logging.StreamHandler) and getattr(h, "_veriscan", False) for h in root.handlers):
        return
    handler = logging.StreamHandler()
    handler._veriscan = True  # type: ignore[attr-defined]
    handler.setFormatter(StructuredFormatter())
    handler.addFilter(SecretRedactingFilter())
    root.handlers.clear()
    root.addHandler(handler)
    # Quiet noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("qdrant_client").setLevel(logging.WARNING)
