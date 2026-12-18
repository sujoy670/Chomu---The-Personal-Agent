"""Tests for structured JSONL logging and secret/PIN redaction."""

from __future__ import annotations

import json
from pathlib import Path

from chomu.telemetry import get_logger


def test_logger_redacts_secrets_and_pins(tmp_path: Path) -> None:
    logger = get_logger(logs_dir=tmp_path, level="INFO", redact=True, name="chomu.test")
    logger.info(
        "auth_check pin=1234 Bearer secret_tok_99 sk-abcdef123456",
        extra={
            "extra_data": {
                "pin": "9876",
                "api_key": "sk-secret-key-xyz",
                "action": "check",
            }
        },
    )

    lines = (tmp_path / "chomu.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert "1234" not in entry["event"]
    assert "secret_tok_99" not in entry["event"]
    assert "sk-abcdef123456" not in entry["event"]
    assert entry["data"]["pin"] == "[REDACTED]"
    assert entry["data"]["api_key"] == "[REDACTED]"
    assert entry["data"]["action"] == "check"
