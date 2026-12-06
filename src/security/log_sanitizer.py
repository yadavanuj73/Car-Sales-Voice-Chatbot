"""Structured logging configuration with automatic secret and credential redaction."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

from config.settings import Settings, get_settings, redact_secrets

_RESERVED_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


class SecretRedactingFilter(logging.Filter):
    """Redacts configured API keys, secrets, and Bearer tokens from all log records."""

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__()
        self.settings = settings

    def filter(self, record: logging.LogRecord) -> bool:
        settings = self.settings or get_settings()
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg, settings)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(str(v), settings) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(str(a), settings) if isinstance(a, str) else a
                    for a in record.args
                )
        for key, value in list(record.__dict__.items()):
            if key not in _RESERVED_RECORD_ATTRS and isinstance(value, str):
                setattr(record, key, redact_secrets(value, settings))
        return True


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line UTC JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED_RECORD_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(settings: Settings | None = None) -> logging.Logger:
    """Configure root/voicebot logger with JSON output, secret redaction, and optional Loki."""
    cfg = settings or get_settings()
    level = getattr(logging, cfg.log_level.upper(), logging.INFO)

    root_logger = logging.getLogger("voicebot")
    root_logger.setLevel(level)
    root_logger.propagate = False

    # Avoid duplicating handlers if called multiple times.
    root_logger.handlers.clear()

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(StructuredJsonFormatter())
    stream_handler.addFilter(SecretRedactingFilter(cfg))
    root_logger.addHandler(stream_handler)

    if cfg.loki_url.strip():
        try:
            import logging_loki

            loki_handler = logging_loki.LokiHandler(
                url=cfg.loki_url.strip(),
                tags={"application": cfg.loki_tags_app, "scenario": cfg.active_scenario},
                version="1",
            )
            loki_handler.setLevel(level)
            loki_handler.addFilter(SecretRedactingFilter(cfg))
            root_logger.addHandler(loki_handler)
        except Exception as exc:  # pragma: no cover - optional external sink
            root_logger.warning("Failed to attach LokiHandler; falling back to local structured logs: %s", exc)

    return root_logger
