"""Unit and security tests for PinManager, ActionRegistry, and PermissionGate."""

from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

from chomu.brain import AgentMode
from chomu.errors import AuthenticationError, PermissionDeniedError, PinLockoutError
from chomu.security import ActionRegistry, ActionRisk, PermissionGate, PinManager, is_explicit_approval
from chomu.telemetry import get_logger


def test_pin_hashing_never_plaintext_and_lockout_enforced(tmp_path: Path) -> None:
    state_file = tmp_path / "security" / "pin_state.json"
    logger = get_logger(logs_dir=tmp_path / "logs", level="INFO", redact=True, name="chomu.pin.test")
    mgr = PinManager(state_path=state_file, min_length=4, max_attempts=3, lockout_seconds=60, logger=logger)

    mgr.setup_pin("8492")
    raw_state = state_file.read_text(encoding="utf-8")
    assert "8492" not in raw_state

    # Setup again without reset authorization must fail
    with pytest.raises(AuthenticationError):
        mgr.setup_pin("1111")

    assert mgr.verify_pin("8492") is True
    assert mgr.verify_pin("0000") is False
    assert mgr.verify_pin("0000") is False
    with pytest.raises(PinLockoutError):
        mgr.verify_pin("0000")

    # Even the right PIN cannot bypass active lockout
    with pytest.raises(PinLockoutError):
        mgr.verify_pin("8492")

    log_text = (tmp_path / "logs" / "chomu.jsonl").read_text(encoding="utf-8")
    assert "8492" not in log_text
    assert "0000" not in log_text


def test_pin_reset_requires_authorization(tmp_path: Path) -> None:
    mgr = PinManager(state_path=tmp_path / "pin_state.json")
    mgr.setup_pin("1234")

    with pytest.raises(AuthenticationError):
        mgr.reset_pin("5678", current_pin="9999", owner_voice_verified=False)

    mgr.reset_pin("5678", owner_voice_verified=True)
    assert mgr.verify_pin("5678") is True


def test_registry_blocks_arbitrary_shell_and_recursive_delete() -> None:
    reg = ActionRegistry()
    with pytest.raises(PermissionDeniedError):
        reg.validate("shell.exec", {"cmd": "rm -rf /"})
    with pytest.raises(PermissionDeniedError):
        reg.validate("app.open", {"app_name": "firefox; rm -rf /"})
    with pytest.raises(PermissionDeniedError):
        reg.validate("file.read_info", {"path": "../../etc/shadow"})
    with pytest.raises(PermissionDeniedError):
        reg.validate("file.delete_single", {"path": "notes.txt", "recursive": True})

    spec, args = reg.validate("file.delete_single", {"path": "notes/temp.txt"})
    assert spec.risk == ActionRisk.DESTRUCTIVE
    assert args == {"path": "notes/temp.txt", "recursive": False}


def test_permission_gate_enforces_auth_pin_ambiguous_timeout_and_one_shot(tmp_path: Path) -> None:
    pin_mgr = PinManager(state_path=tmp_path / "pin_state.json")
    pin_mgr.setup_pin("4321")
    audit_file = tmp_path / "audit" / "actions.jsonl"
    gate = PermissionGate(
        registry=ActionRegistry(),
        audit_log_path=audit_file,
        pin_manager=pin_mgr,
        pin_enabled_for_sensitive=True,
        confirmation_timeout_seconds=10,
    )
    executed: list[tuple[str, dict]] = []

    def _run(action_id: str, args: dict) -> str:
        executed.append((action_id, args))
        return "done"

    # 1. Ambiguous responses rejected even in CUSTOM_MODE
    assert is_explicit_approval("maybe later") is False
    assert is_explicit_approval("হয়তো") is False
    p1 = gate.prepare("app.open", {"app_name": "firefox"}, mode=AgentMode.CUSTOM_MODE)
    assert "বেবি" in p1.prompt_text
    with pytest.raises(PermissionDeniedError):
        gate.authorize_and_execute(p1, response_text="maybe", owner_voice_verified=True, executor=_run)

    # 2. Failed speaker auth cancels pending action (fail-closed)
    p2 = gate.prepare("app.open", {"app_name": "firefox"})
    with pytest.raises(AuthenticationError):
        gate.authorize_and_execute(p2, response_text="yes", owner_voice_verified=False, executor=_run)
    # Consumed nonce cannot be replayed
    with pytest.raises(PermissionDeniedError):
        gate.authorize_and_execute(p2, response_text="yes", owner_voice_verified=True, executor=_run)

    # 3. Destructive action requires PIN even after voice approval + explicit yes
    p3 = gate.prepare("file.delete_single", {"path": "scratch.txt"})
    assert p3.safer_alternative is not None
    with pytest.raises(AuthenticationError):
        gate.authorize_and_execute(p3, response_text="হ্যাঁ", owner_voice_verified=True, pin=None, executor=_run)

    # 4. Valid voice + explicit yes + valid PIN executes once and logs audit without PIN
    p4 = gate.prepare("file.delete_single", {"path": "scratch.txt"})
    res = gate.authorize_and_execute(
        p4,
        response_text="হ্যাঁ",
        owner_voice_verified=True,
        pin="4321",
        executor=_run,
    )
    assert res == "done"
    assert len(executed) == 1

    # 5. Timeout cancels pending action
    gate.confirmation_timeout_seconds = 0
    p5 = gate.prepare("system.status", {})
    time.sleep(0.02)
    with pytest.raises(PermissionDeniedError):
        gate.authorize_and_execute(p5, response_text="yes", owner_voice_verified=True, executor=_run)

    audit_lines = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()]
    assert len(audit_lines) >= 5
    assert "4321" not in audit_file.read_text(encoding="utf-8")
