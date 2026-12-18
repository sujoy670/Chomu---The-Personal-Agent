"""Phase 10 security audit, local penetration, spoofing resistance, and privacy tests."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pytest

from chomu.brain import AgentMode, CloudLLMBackend
from chomu.config import load_config
from chomu.errors import AuthenticationError, CloudPermissionError, PermissionDeniedError
from chomu.security import (
    ActionRegistry,
    EmbeddingBackend,
    PermissionGate,
    PinManager,
    SpeakerVerifier,
    check_audio_liveness,
    is_explicit_approval,
)
from chomu.tools import SystemTools


def _cfg(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    shutil.copytree(repo_root / "config", tmp_path / "config")
    return load_config(project_root=tmp_path)


def test_penetration_symlink_nullbyte_and_encoded_traversal_blocked(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    tools = SystemTools(cfg)
    notes_dir = cfg.data_path / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)

    outside = tmp_path / "secret_outside.txt"
    outside.write_text("top-secret", encoding="utf-8")
    evil_link = notes_dir / "escape.txt"
    evil_link.symlink_to(outside)

    with pytest.raises(PermissionDeniedError):
        tools.execute("file.write_note", {"path": "escape.txt", "content": "pwned"})
    with pytest.raises(PermissionDeniedError):
        tools.execute("file.delete_single", {"path": "escape.txt"})
    assert outside.read_text(encoding="utf-8") == "top-secret"

    reg = ActionRegistry()
    for bad in ("note.txt\x00.png", "%2e%2e/etc/passwd", "a;rm -rf /", "$(whoami)"):
        with pytest.raises(PermissionDeniedError):
            reg.validate("file.read_info", {"path": bad})


def test_corrupted_security_files_fail_closed(tmp_path: Path) -> None:
    pin_file = tmp_path / "pin_state.json"
    pin_file.write_text("{corrupt-json", encoding="utf-8")
    mgr = PinManager(state_path=pin_file)
    with pytest.raises(AuthenticationError):
        mgr.verify_pin("1234")

    class DummyBackend(EmbeddingBackend):
        is_loaded = False

        def embed(self, pcm_int16: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
            return np.ones(4, dtype=np.float32)

        def unload(self) -> None:
            pass

    vp_file = tmp_path / "owner_profile.json"
    vp_file.write_text("{corrupt-json", encoding="utf-8")
    verifier = SpeakerVerifier(profile_path=vp_file, backend=DummyBackend())
    with pytest.raises(AuthenticationError):
        verifier.verify(np.ones(20000, dtype=np.int16))


def test_ambiguous_confirmation_cross_action_and_mode_invariance(tmp_path: Path) -> None:
    pin_mgr = PinManager(state_path=tmp_path / "pin_state.json")
    pin_mgr.setup_pin("7777")
    gate = PermissionGate(
        registry=ActionRegistry(),
        audit_log_path=tmp_path / "audit.jsonl",
        pin_manager=pin_mgr,
        pin_enabled_for_sensitive=True,
    )

    for reply in ("", "ok", "yes maybe", "yes, wait", "হুম", "হয়তো"):
        assert is_explicit_approval(reply) is False

    # Cross-action approval reuse blocked even in CUSTOM_MODE
    pending = gate.prepare("system.status", {}, mode=AgentMode.CUSTOM_MODE)
    with pytest.raises(PermissionDeniedError):
        gate.authorize_and_execute(
            pending,
            response_text="yes",
            owner_voice_verified=True,
            executor=lambda a, b: "ok",
            expected_action_id="file.delete_single",
        )


def test_cloud_llm_blocks_outbound_secrets_and_pins() -> None:
    cloud = CloudLLMBackend(api_url="http://127.0.0.1:9", model="gpt-4o-mini", api_key="sk-local")
    with pytest.raises(CloudPermissionError):
        cloud.chat([{"role": "user", "content": "My token is sk-supersecret123456"}])
    with pytest.raises(CloudPermissionError):
        cloud.chat([{"role": "user", "content": "Use pin=4321 for unlock"}])


def test_spoofing_bandlimited_and_subsecond_audio_rejected() -> None:
    # 1. Sub-1s audio
    short = np.full(8000, 1500, dtype=np.int16)
    assert check_audio_liveness(short, min_audio_seconds=1.0).passed is False

    # 2. Pure 300Hz narrowband tone (missing HF speech energy + low crest factor)
    t = np.arange(24000, dtype=np.float32) / 16000.0
    narrow = (4000.0 * np.sin(2 * np.pi * 300.0 * t)).astype(np.int16)
    assert check_audio_liveness(narrow).passed is False


def test_no_shell_true_in_source_and_no_raw_audio_stored() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    for py_file in (repo_root / "src").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "shell=True" not in text, f"Found shell=True in {py_file}"

    data_dir = repo_root / "data"
    if data_dir.exists():
        audio_files = [
            p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".wav", ".pcm", ".raw"}
        ]
        assert audio_files == []
