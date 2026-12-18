"""Fail-closed Permission Gate binding owner voice auth, explicit confirmation, PIN, and audit logging."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import secrets
import time
from typing import Any, Callable

from chomu.brain.mode_router import AgentMode
from chomu.config import ChomuConfig
from chomu.errors import AuthenticationError, PermissionDeniedError
from chomu.security.pin_auth import PinManager, create_pin_manager
from chomu.security.registry import ActionRegistry, ActionRisk, ActionSpec
from chomu.telemetry import redact_value

_EXPLICIT_YES_RE = re.compile(
    r"(?i)^\s*(?:yes|yeah|yep|confirm|approved?|do\s+it|proceed|"
    r"হ্যাঁ|হ্যা|হাঁ|করো|করে\s+দাও|জি|হুম\s+করো)\s*[.!?]*\s*$"
)
_EXPLICIT_NO_RE = re.compile(
    r"(?i)^\s*(?:no|nope|cancel|stop|abort|deny|don'?t|না|থামো|বাদ\s+দাও)\s*[.!?]*\s*$"
)


def is_explicit_approval(response_text: str) -> bool:
    """Return True ONLY for unambiguous affirmative confirmation (never for 'maybe'/silence)."""
    cleaned = response_text.strip()
    if not cleaned or _EXPLICIT_NO_RE.match(cleaned):
        return False
    return bool(_EXPLICIT_YES_RE.match(cleaned))


@dataclass
class PendingAction:
    """Single-use permission token bound to one validated action and target."""

    nonce: str
    action_id: str
    args: dict[str, Any]
    target_resource: str
    risk: ActionRisk
    summary: str
    prompt_text: str
    safer_alternative: str | None
    expires_at_monotonic: float
    consumed: bool = False


class PermissionGate:
    """Enforces owner authentication, explicit confirmation, timeout, PIN, and audit logging."""

    def __init__(
        self,
        registry: ActionRegistry,
        audit_log_path: Path,
        pin_manager: PinManager | None = None,
        pin_enabled_for_sensitive: bool = True,
        confirmation_timeout_seconds: int = 20,
        logger: logging.Logger | None = None,
    ) -> None:
        self.registry = registry
        self.audit_log_path = audit_log_path
        self.pin_manager = pin_manager
        self.pin_enabled_for_sensitive = pin_enabled_for_sensitive
        self.confirmation_timeout_seconds = confirmation_timeout_seconds
        self._logger = logger

    def _write_audit(self, status: str, pending: PendingAction, detail: str = "") -> None:
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "action_id": pending.action_id,
            "risk": pending.risk.value,
            "target": pending.target_resource,
            "args": redact_value(pending.args),
            "nonce": pending.nonce,
            "detail": detail,
        }
        with self.audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @staticmethod
    def _format_target(args: dict[str, Any]) -> str:
        for key in ("path", "app_name"):
            if key in args:
                return str(args[key])
        return "system"

    @staticmethod
    def _build_prompt(spec: ActionSpec, target: str, mode: AgentMode) -> str:
        base = f"Action: {spec.action_id} | Target: {target} | Risk: {spec.risk.value}."
        if spec.safer_alternative:
            base += f" Safer option: {spec.safer_alternative}"
        if mode == AgentMode.CUSTOM_MODE:
            return f"{base} আমি কি করে দিব বেবি… বল তো…?"
        return f"{base} আমি কি এটা করে দিব?"

    def prepare(
        self,
        action_id: str,
        args: dict[str, Any],
        mode: AgentMode = AgentMode.NORMAL,
    ) -> PendingAction:
        """Validate action against allowlist and create a time-bounded single-use request."""
        spec, cleaned_args = self.registry.validate(action_id, args)
        target = self._format_target(cleaned_args)
        pending = PendingAction(
            nonce=secrets.token_urlsafe(12),
            action_id=spec.action_id,
            args=cleaned_args,
            target_resource=target,
            risk=spec.risk,
            summary=spec.summary,
            prompt_text=self._build_prompt(spec, target, mode),
            safer_alternative=spec.safer_alternative,
            expires_at_monotonic=time.monotonic() + self.confirmation_timeout_seconds,
        )
        if self._logger:
            self._logger.info(
                "permission_requested",
                extra={"extra_data": {"action": spec.action_id, "risk": spec.risk.value, "target": target}},
            )
        return pending

    def authorize_and_execute(
        self,
        pending: PendingAction,
        *,
        response_text: str,
        owner_voice_verified: bool,
        pin: str | None = None,
        executor: Callable[[str, dict[str, Any]], Any],
        expected_action_id: str | None = None,
    ) -> Any:
        """Verify auth, confirmation, timeout, and PIN (for sensitive/destructive), then run once."""
        if pending.consumed:
            self._write_audit("rejected_replay", pending, "pending_action_already_consumed")
            raise PermissionDeniedError("Pending approval token has already been used or cancelled.")

        if expected_action_id and pending.action_id != expected_action_id:
            pending.consumed = True
            self._write_audit("rejected_mismatch", pending, f"expected={expected_action_id}")
            raise PermissionDeniedError("Approval is bound to a different pending action.")

        if time.monotonic() > pending.expires_at_monotonic:
            pending.consumed = True
            self._write_audit("expired", pending, "confirmation_timeout")
            raise PermissionDeniedError("Confirmation timed out; pending action cancelled.")

        # Security invariant: fail-closed on speaker auth regardless of personality mode.
        if not owner_voice_verified:
            pending.consumed = True
            self._write_audit("rejected_unauthenticated", pending, "speaker_auth_failed")
            raise AuthenticationError("Owner voice authentication failed; pending action cancelled.")

        if not is_explicit_approval(response_text):
            pending.consumed = True
            self._write_audit("rejected_user", pending, "denied_or_ambiguous")
            raise PermissionDeniedError("Action denied or response was ambiguous.")

        requires_pin = self.pin_enabled_for_sensitive and pending.risk in {
            ActionRisk.SENSITIVE,
            ActionRisk.DESTRUCTIVE,
        }
        if requires_pin:
            if self.pin_manager is None:
                pending.consumed = True
                self._write_audit("rejected_pin_unavailable", pending, "pin_manager_missing")
                raise AuthenticationError("PIN verification is required but not initialized.")
            if not pin:
                pending.consumed = True
                self._write_audit("rejected_pin_missing", pending, "missing_pin")
                raise AuthenticationError("PIN is required for sensitive or destructive actions.")
            try:
                ok = self.pin_manager.verify_pin(pin)
            except AuthenticationError as exc:
                pending.consumed = True
                self._write_audit("rejected_pin_error", pending, str(exc))
                raise
            if not ok:
                pending.consumed = True
                self._write_audit("rejected_pin_invalid", pending, "invalid_pin")
                raise AuthenticationError("Invalid PIN; pending action cancelled.")

        # Consume nonce before executing so execution cannot be replayed.
        pending.consumed = True
        try:
            result = executor(pending.action_id, dict(pending.args))
            self._write_audit("executed", pending, "ok")
            return result
        except Exception as exc:
            self._write_audit("execution_failed", pending, str(exc))
            raise


def create_permission_gate(
    cfg: ChomuConfig,
    logger: logging.Logger | None = None,
) -> PermissionGate:
    """Construct PermissionGate wired with ActionRegistry, PinManager, and audit log."""
    pin_mgr = create_pin_manager(cfg, logger=logger) if cfg.security.pin.enabled_for_sensitive else None
    return PermissionGate(
        registry=ActionRegistry(),
        audit_log_path=cfg.data_path / "audit" / "actions.jsonl",
        pin_manager=pin_mgr,
        pin_enabled_for_sensitive=cfg.security.pin.enabled_for_sensitive,
        confirmation_timeout_seconds=cfg.security.confirmation_timeout_seconds,
        logger=logger,
    )
