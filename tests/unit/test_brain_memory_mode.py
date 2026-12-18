"""Unit tests for opt-in SQLite memory, RAM short-term history, and dual-mode routing."""

from __future__ import annotations

from pathlib import Path
import shutil

import pytest

from chomu.brain import AgentMode, MemoryManager, ModeRouter, extract_explicit_save_request
from chomu.errors import MemoryError


def test_memory_never_saves_without_explicit_consent(tmp_path: Path) -> None:
    db = tmp_path / "memory.sqlite3"
    mem = MemoryManager(db_path=db, short_term_max_turns=2)
    mem.add_turn("user", "hello")
    mem.add_turn("assistant", "hi there")

    assert len(mem.get_recent_messages()) == 2
    assert db.exists() is False

    with pytest.raises(MemoryError):
        mem.remember("User lives in Dhaka", explicit_user_consent=False)
    assert db.exists() is False


def test_memory_saves_only_explicit_fact_and_rejects_secrets(tmp_path: Path) -> None:
    db = tmp_path / "memory.sqlite3"
    mem = MemoryManager(db_path=db)

    assert extract_explicit_save_request("Remember that my favorite tea is masala chai") == "my favorite tea is masala chai"
    assert extract_explicit_save_request("মনে রেখো আমার জন্মদিন ১২ মে") == "আমার জন্মদিন ১২ মে"
    assert extract_explicit_save_request("Open my browser please") is None

    saved = mem.remember("my favorite tea is masala chai", explicit_user_consent=True)
    recalled = mem.recall("favorite tea")
    assert len(recalled) == 1
    assert recalled[0].id == saved.id

    with pytest.raises(MemoryError):
        mem.remember("my api key is sk-secret-12345678", explicit_user_consent=True)

    assert mem.forget(saved.id) is True
    assert mem.list_facts() == []


def test_mode_router_switches_and_returns_smoothly(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    prompts_dir = tmp_path / "prompts"
    shutil.copytree(repo_root / "config" / "prompts", prompts_dir)

    router = ModeRouter(prompts_dir=prompts_dir)
    d1 = router.route("Hey Chomu, what time is it?")
    assert d1.mode == AgentMode.NORMAL
    assert d1.tts_style == "normal"

    d2 = router.route("Come closer baby, talk sweet to me")
    assert d2.mode == AgentMode.CUSTOM_MODE
    assert d2.tts_style == "soft"
    assert d2.switched is True

    # Smooth return to normal on task/casual speech without awkward refusal
    d3 = router.route("Okay check my folder status now")
    assert d3.mode == AgentMode.NORMAL
    assert d3.tts_style == "normal"
    assert d3.switched is True
