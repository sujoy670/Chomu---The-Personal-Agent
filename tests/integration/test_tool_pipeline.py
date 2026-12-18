"""Integration tests for full PermissionGate -> ToolRunner -> SystemTools workflow."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from chomu.brain import AgentMode
from chomu.config import load_config
from chomu.errors import AuthenticationError, PermissionDeniedError
from chomu.security import create_pin_manager
from chomu.tools import create_tool_runner, parse_tool_intent


def test_full_tool_runner_enforces_voice_auth_pin_and_audit(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    shutil.copytree(repo_root / "config", tmp_path / "config")
    cfg = load_config(project_root=tmp_path)

    pin_mgr = create_pin_manager(cfg)
    pin_mgr.setup_pin("9021")
    runner = create_tool_runner(cfg)

    # 1. LLM attempting unallowlisted shell action is blocked immediately
    bad_intent = parse_tool_intent('[[TOOL:{"action":"shell.exec","args":{"cmd":"whoami"}}]]')
    assert bad_intent is not None
    with pytest.raises(PermissionDeniedError):
        runner.request(bad_intent)

    # 2. Low-risk system.status fails closed if speaker auth failed
    status_intent = parse_tool_intent("system status")
    assert status_intent is not None
    with pytest.raises(AuthenticationError):
        runner.run_interactive(
            status_intent,
            owner_voice_verified=False,
            prompt_confirmation=lambda _: "yes",
        )

    # 3. Low-risk succeeds with voice auth + explicit yes (no PIN needed)
    status_res = runner.run_interactive(
        status_intent,
        owner_voice_verified=True,
        prompt_confirmation=lambda _: "হ্যাঁ",
    )
    assert status_res.result["ram_total_gb"] > 0

    # 4. Sensitive file.write_note fails without PIN, succeeds with PIN + CUSTOM_MODE
    write_intent = parse_tool_intent("write note diary.txt: hello world")
    assert write_intent is not None
    with pytest.raises(AuthenticationError):
        runner.run_interactive(
            write_intent,
            owner_voice_verified=True,
            prompt_confirmation=lambda _: "yes",
            prompt_pin=lambda _: None,
            mode=AgentMode.CUSTOM_MODE,
        )

    ok_write = runner.run_interactive(
        write_intent,
        owner_voice_verified=True,
        prompt_confirmation=lambda _: "yes",
        prompt_pin=lambda _: "9021",
        mode=AgentMode.CUSTOM_MODE,
    )
    assert (cfg.data_path / "notes" / "diary.txt").read_text(encoding="utf-8") == "hello world"
    assert "বেবি" in ok_write.confirmation_message or "baby" in ok_write.confirmation_message.lower()

    audit_path = cfg.data_path / "audit" / "actions.jsonl"
    entries = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert any(e["status"] == "executed" and e["action_id"] == "file.write_note" for e in entries)
    assert "9021" not in audit_path.read_text(encoding="utf-8")
