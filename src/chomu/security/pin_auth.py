"""Hashed PIN verification with rate limiting, lockout, and secure enrollment/reset."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import time

from chomu.config import ChomuConfig
from chomu.errors import AuthenticationError, PinLockoutError


def _hash_pin(pin: str, salt: bytes) -> str:
    digest = hashlib.scrypt(pin.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return digest.hex()


class PinManager:
    """Independent hashed PIN manager for sensitive and destructive operations."""

    def __init__(
        self,
        state_path: Path,
        min_length: int = 4,
        max_attempts: int = 3,
        lockout_seconds: int = 300,
        logger: logging.Logger | None = None,
    ) -> None:
        self.state_path = state_path
        self.min_length = min_length
        self.max_attempts = max_attempts
        self.lockout_seconds = lockout_seconds
        self._logger = logger

    def is_configured(self) -> bool:
        return self.state_path.exists()

    def _read_state(self) -> dict:
        if not self.state_path.exists():
            raise AuthenticationError("PIN is not configured. Run setup_pin first.")
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise AuthenticationError(f"Corrupted PIN state file: {exc}") from exc

    def _write_state(self, state: dict) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self.state_path)

    def _validate_pin_format(self, pin: str) -> str:
        cleaned = pin.strip()
        if len(cleaned) < self.min_length:
            raise AuthenticationError(f"PIN must be at least {self.min_length} characters.")
        return cleaned

    def setup_pin(self, new_pin: str) -> None:
        """Initial PIN setup; fails if a PIN is already enrolled."""
        if self.is_configured():
            raise AuthenticationError("PIN is already configured; use reset_pin with authorization.")
        cleaned = self._validate_pin_format(new_pin)
        salt = os.urandom(16)
        self._write_state(
            {
                "salt_hex": salt.hex(),
                "hash_hex": _hash_pin(cleaned, salt),
                "failed_attempts": 0,
                "locked_until": 0.0,
            }
        )
        if self._logger:
            self._logger.info("pin_configured")

    def reset_pin(
        self,
        new_pin: str,
        *,
        current_pin: str | None = None,
        owner_voice_verified: bool = False,
    ) -> None:
        """Reset PIN only after verifying the current PIN or owner voiceprint."""
        if not self.is_configured():
            self.setup_pin(new_pin)
            return

        authorized = owner_voice_verified
        if not authorized and current_pin is not None:
            authorized = self.verify_pin(current_pin)
        if not authorized:
            raise AuthenticationError("Owner voice verification or current PIN is required to reset PIN.")

        cleaned = self._validate_pin_format(new_pin)
        salt = os.urandom(16)
        self._write_state(
            {
                "salt_hex": salt.hex(),
                "hash_hex": _hash_pin(cleaned, salt),
                "failed_attempts": 0,
                "locked_until": 0.0,
            }
        )
        if self._logger:
            self._logger.info("pin_reset")

    def verify_pin(self, pin: str) -> bool:
        """Verify PIN in constant time with persistent rate limiting and lockout."""
        state = self._read_state()
        now = time.time()
        locked_until = float(state.get("locked_until", 0.0))
        if locked_until > now:
            remaining = int(round(locked_until - now))
            raise PinLockoutError(f"PIN locked out due to failed attempts. Retry in {remaining}s.")

        salt = bytes.fromhex(state["salt_hex"])
        expected_hex = state["hash_hex"]
        candidate_hex = _hash_pin(pin.strip(), salt)

        if hmac.compare_digest(candidate_hex, expected_hex):
            state["failed_attempts"] = 0
            state["locked_until"] = 0.0
            self._write_state(state)
            if self._logger:
                self._logger.info("pin_verified")
            return True

        failed = int(state.get("failed_attempts", 0)) + 1
        state["failed_attempts"] = failed
        if failed >= self.max_attempts:
            state["locked_until"] = now + self.lockout_seconds
            self._write_state(state)
            if self._logger:
                self._logger.warning("pin_locked_out", extra={"extra_data": {"attempts": failed}})
            raise PinLockoutError(
                f"Too many failed PIN attempts ({failed}); locked for {self.lockout_seconds}s."
            )

        self._write_state(state)
        if self._logger:
            self._logger.warning("pin_failed", extra={"extra_data": {"attempts": failed}})
        return False


def create_pin_manager(cfg: ChomuConfig, logger: logging.Logger | None = None) -> PinManager:
    """Create configured PinManager stored under data/security/pin_state.json."""
    pin_cfg = cfg.security.pin
    return PinManager(
        state_path=cfg.data_path / "security" / "pin_state.json",
        min_length=pin_cfg.min_length,
        max_attempts=pin_cfg.max_attempts,
        lockout_seconds=pin_cfg.lockout_seconds,
        logger=logger,
    )
