"""Unit tests for SystemTools allowlist enforcement, sandboxing, and intent parsing."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from chomu.config import load_config
from chomu.errors import PermissionDeniedError
from chomu.tools import SystemTools, parse_tool_intent


def _make_cfg(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    shutil.copytree(repo_root / "config", tmp_path / "config")
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    return load_config(project_root=tmp_path)


def test_parse_tool_intent_commands_and_llm_tags() -> None:
    assert parse_tool_intent("open firefox").action_id == "app.open"
    assert parse_tool_intent("system status").action_id == "system.status"
    assert parse_tool_intent("write note todo.txt: buy coffee").action_id == "file.write_note"
    assert parse_tool_intent("trash note todo.txt").action_id == "file.trash_single"

    tagged = parse_tool_intent('Sure! [[TOOL:{"action":"file.read_info","args":{"path":"README.md"}}]]')
    assert tagged is not None
    assert tagged.action_id == "file.read_info"
    assert tagged.args == {"path": "README.md"}
    assert parse_tool_intent("just chatting normally") is None


def test_system_status_and_file_read_info(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    tools = SystemTools(cfg)

    status = tools.execute("system.status", {})
    assert status["ram_total_gb"] > 0
    assert status["disk_free_gb"] > 0

    info = tools.execute("file.read_info", {"path": "README.md"})
    assert info["exists"] is True
    assert info["type"] == "file"

    with pytest.raises(PermissionDeniedError):
        tools.execute("file.read_info", {"path": "/etc/shadow"})


def test_app_open_uses_shell_false_and_blocks_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_cfg(tmp_path)
    tools = SystemTools(cfg, platform_name="linux")

    launched_calls: list[tuple] = []

    class DummyProc:
        pid = 4242

    monkeypatch.setattr("chomu.tools.system_tools.shutil.which", lambda name: "/usr/bin/firefox" if name == "firefox" else None)
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda cmd, **kwargs: launched_calls.append((cmd, kwargs)) or DummyProc(),
    )

    res = tools.execute("app.open", {"app_name": "firefox"})
    assert res["pid"] == 4242
    assert launched_calls[0][0] == ["/usr/bin/firefox"]
    assert launched_calls[0][1]["shell"] is False

    with pytest.raises(PermissionDeniedError):
        tools.execute("app.open", {"app_name": "bash"})


def test_note_sandbox_write_trash_and_delete(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    tools = SystemTools(cfg)

    w = tools.execute("file.write_note", {"path": "idea.txt", "content": "build chomu"})
    assert Path(w["written"]).exists()

    t = tools.execute("file.trash_single", {"path": "idea.txt"})
    assert Path(t["moved_to"]).exists()
    assert not (cfg.data_path / "notes" / "idea.txt").exists()

    tools.execute("file.write_note", {"path": "temp.txt", "content": "remove me"})
    d = tools.execute("file.delete_single", {"path": "temp.txt"})
    assert not Path(d["deleted"]).exists()
