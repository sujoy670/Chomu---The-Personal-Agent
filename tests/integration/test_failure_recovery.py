"""Failure-recovery integration tests covering Section 6 & 8 of engineering spec."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from chomu.audio import CapturedUtterance, ListenerState, WakeWordHit
from chomu.brain import CloudLLMBackend, MemoryManager, TranscriptionResult
from chomu.config import load_config
from chomu.daemon import ChomuDaemon
from chomu.errors import CloudPermissionError, MemoryError, STTError, TTSError
from chomu.telemetry import get_logger


def _make_daemon(tmp_path: Path) -> ChomuDaemon:
    repo_root = Path(__file__).resolve().parents[2]
    shutil.copytree(repo_root / "config", tmp_path / "config")
    cfg_file = tmp_path / "config" / "default.yaml"
    cfg_file.write_text(
        cfg_file.read_text(encoding="utf-8").replace('engine: "openwakeword"', 'engine: "energy_stub"'),
        encoding="utf-8",
    )
    cfg = load_config(project_root=tmp_path)
    logger = get_logger(logs_dir=cfg.logs_path, level="INFO", redact=True, name="chomu.rec.test")
    return ChomuDaemon(cfg, logger=logger)


def _dummy_utt() -> CapturedUtterance:
    return CapturedUtterance(
        audio=np.full(16000, 1200, dtype=np.int16),
        sample_rate=16000,
        wake_hit=WakeWordHit(keyword="chomu_stub", score=0.9, timestamp=1.0, authenticated=False),
        authenticated=False,
    )


def test_daemon_disables_protected_tools_when_speaker_auth_crashes(tmp_path: Path) -> None:
    daemon = _make_daemon(tmp_path)
    spoken: list[str] = []
    daemon._speak_safe = lambda text, style="normal": spoken.append(text)  # type: ignore[method-assign]
    daemon.verifier.verify = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("embedding crash"))  # type: ignore[method-assign]
    daemon.stt.transcribe = lambda *a, **kw: TranscriptionResult("system status", "en", 0.9, 1.0)  # type: ignore[method-assign]

    daemon._handle_utterance(_dummy_utt())
    assert daemon.protected_tools_disabled is True
    assert any("cancelled" in msg.lower() for msg in spoken)


def test_daemon_recovers_from_stt_tts_and_unexpected_errors(tmp_path: Path) -> None:
    daemon = _make_daemon(tmp_path)

    # 1. STT failure does not crash daemon
    daemon.stt.transcribe = lambda *a, **kw: (_ for _ in ()).throw(STTError("stt failed"))  # type: ignore[method-assign]
    daemon.tts.synthesize = lambda *a, **kw: (_ for _ in ()).throw(TTSError("tts failed"))  # type: ignore[method-assign]
    daemon._handle_utterance(_dummy_utt())

    # 2. Unexpected crash inside turn disables protected tools without crashing process
    daemon.stt.transcribe = lambda *a, **kw: (_ for _ in ()).throw(ValueError("unexpected bug"))  # type: ignore[method-assign]
    daemon._handle_utterance(_dummy_utt())
    assert daemon.protected_tools_disabled is True


def test_daemon_voice_mute_updates_session_indicator(tmp_path: Path) -> None:
    daemon = _make_daemon(tmp_path)
    daemon._speak_safe = lambda *a, **kw: None  # type: ignore[method-assign]
    daemon.stt.transcribe = lambda *a, **kw: TranscriptionResult("mute mic", "en", 0.95, 1.0)  # type: ignore[method-assign]

    daemon._handle_utterance(_dummy_utt())
    assert daemon.listener.is_muted is True
    assert daemon.listener.state == ListenerState.MUTED

    state_file = tmp_path / "data" / "runtime" / "session_state.json"
    assert state_file.exists()
    assert json.loads(state_file.read_text(encoding="utf-8"))["state"] == "muted"


def test_database_failure_raises_structured_memory_error(tmp_path: Path) -> None:
    bad_db = tmp_path / "not_a_db_dir"
    bad_db.mkdir()
    mem = MemoryManager(db_path=bad_db)
    with pytest.raises(MemoryError):
        mem.remember("save this", explicit_user_consent=True)


def test_cloud_llm_pii_guard_requires_explicit_permission() -> None:
    cloud = CloudLLMBackend(api_url="http://127.0.0.1:9", model="gpt-4o-mini", api_key="sk-local")
    with pytest.raises(CloudPermissionError):
        cloud.chat([{"role": "user", "content": "Email me at joy@example.com"}], allow_sensitive_cloud=False)


def test_daemon_routes_llm_tool_tag_through_permission_gate(tmp_path: Path) -> None:
    from chomu.brain import AgentMode, AgentReply

    daemon = _make_daemon(tmp_path)
    spoken: list[str] = []
    daemon._speak_safe = lambda text, style="normal": spoken.append(text)  # type: ignore[method-assign]
    daemon.verifier.verify = lambda *a, **kw: type("A", (), {"authenticated": False})()  # type: ignore[method-assign]
    daemon.stt.transcribe = lambda *a, **kw: TranscriptionResult("check my laptop ram", "en", 0.9, 1.0)  # type: ignore[method-assign]
    daemon.agent.handle_turn = lambda txt: AgentReply(  # type: ignore[method-assign]
        text='[[TOOL:{"action":"system.status","args":{}}]]',
        mode=AgentMode.NORMAL,
        tts_style="normal",
        backend="ollama",
        model="test",
    )

    daemon._handle_utterance(_dummy_utt())
    # Must NOT speak raw JSON tag; must block via PermissionGate/auth
    assert not any("[[TOOL:" in msg for msg in spoken)
    assert any("cancelled" in msg.lower() for msg in spoken)


def test_cli_mute_unmute_status_and_memory_listing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from chomu.main import main

    repo_root = Path(__file__).resolve().parents[2]
    shutil.copytree(repo_root / "config", tmp_path / "config")
    monkeypatch.setenv("CHOMU_ROOT", str(tmp_path))

    assert main(["--mute"]) == 0
    assert (tmp_path / "data" / "runtime" / "mute.flag").exists()
    assert main(["--status"]) == 0
    assert "muted=True" in capsys.readouterr().out
    assert main(["--unmute"]) == 0
    assert not (tmp_path / "data" / "runtime" / "mute.flag").exists()

    # Memory list command works cleanly via ChomuAgent
    daemon = _make_daemon(tmp_path / "daemon_mem")
    daemon.agent.handle_turn("Remember that coffee has no sugar")
    rep = daemon.agent.handle_turn("What do you remember?")
    assert "coffee has no sugar" in rep.text
