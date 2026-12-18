"""Structured JSONL logging with automatic secret and PIN redaction."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re
from typing import Any

_SENSITIVE_KEYS = frozenset(
    {"pin", "api_key", "apikey", "token", "secret", "password", "passwd", "authorization"}
)
_TOKEN_RE = re.compile(r"(?i)(bearer\s+[a-z0-9._\-]+|sk-[a-z0-9_\-]{8,}|ghp_[a-z0-9]+)")
_PIN_INLINE_RE = re.compile(r"(?i)\b(pin\s*[:=]\s*)\S+")


def redact_text(text: str) -> str:
    """Mask inline tokens, API keys, and PIN assignments in log text."""
    masked = _TOKEN_RE.sub("[REDACTED]", text)
    return _PIN_INLINE_RE.sub(r"\1[REDACTED]", masked)


def redact_value(value: Any, key_hint: str = "") -> Any:
    """Recursively redact sensitive fields in dicts/lists/strings."""
    if key_hint.lower() in _SENSITIVE_KEYS:
        return "[REDACTED]"
    if isinstance(value, dict):
        return {k: redact_value(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


class JsonlFormatter(logging.Formatter):
    """Formats log records as single-line JSON with optional redaction."""

    def __init__(self, redact: bool = True) -> None:
        super().__init__()
        self.redact = redact

    def format(self, record: logging.LogRecord) -> str:
        msg = record.getMessage()
        extra_data = getattr(record, "extra_data", None)
        if self.redact:
            msg = redact_text(msg)
            if extra_data is not None:
                extra_data = redact_value(extra_data)

        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": msg,
        }
        if extra_data is not None:
            payload["data"] = extra_data
        if record.exc_info:
            payload["error"] = redact_text(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def get_logger(
    logs_dir: Path,
    level: str = "INFO",
    redact: bool = True,
    name: str = "chomu",
    max_bytes: int = 5_242_880,
    backup_count: int = 3,
) -> logging.Logger:
    """Create or reconfigure a rotating file-backed structured logger."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "chomu.jsonl"

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    # Close/clear old handlers so repeated calls with different dirs in tests stay clean
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(JsonlFormatter(redact=redact))
    logger.addHandler(file_handler)
    return logger
