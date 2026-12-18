"""Predefined allowlisted action registry and strict argument validators."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import re
from typing import Any, Callable

from chomu.errors import PermissionDeniedError

_UNSAFE_SHELL_RE = re.compile(r"[;&|`$><\n\r]|\$\(|/\*|\*")


class ActionRisk(str, Enum):
    LOW = "low"
    SENSITIVE = "sensitive"
    DESTRUCTIVE = "destructive"


@dataclass(frozen=True)
class ActionSpec:
    action_id: str
    risk: ActionRisk
    summary: str
    validator: Callable[[dict[str, Any]], dict[str, Any]]
    safer_alternative: str | None = None


def _require_clean_str(args: dict[str, Any], key: str, max_len: int = 128) -> str:
    val = args.get(key)
    if not isinstance(val, str) or not val.strip():
        raise PermissionDeniedError(f"Missing or invalid string argument '{key}'.")
    cleaned = val.strip()
    if len(cleaned) > max_len or _UNSAFE_SHELL_RE.search(cleaned):
        raise PermissionDeniedError(f"Unsafe characters or length in argument '{key}'.")
    return cleaned


def _validate_open_app(args: dict[str, Any]) -> dict[str, Any]:
    app_name = _require_clean_str(args, "app_name", max_len=64)
    if "/" in app_name or "\\" in app_name or " " in app_name:
        raise PermissionDeniedError("app_name must be a single allowlisted application identifier.")
    return {"app_name": app_name.lower()}


def _validate_read_path(args: dict[str, Any]) -> dict[str, Any]:
    raw_path = _require_clean_str(args, "path", max_len=260)
    if ".." in Path(raw_path).parts:
        raise PermissionDeniedError("Path traversal ('..') is forbidden.")
    return {"path": raw_path}


def _validate_single_file_delete(args: dict[str, Any]) -> dict[str, Any]:
    raw_path = _require_clean_str(args, "path", max_len=260)
    target = Path(raw_path)
    if ".." in target.parts or str(target) in {"/", "~", "."}:
        raise PermissionDeniedError("Unrestricted or root filesystem deletion is forbidden.")
    if bool(args.get("recursive", False)):
        raise PermissionDeniedError("Recursive deletion is strictly forbidden.")
    return {"path": raw_path, "recursive": False}


def _validate_system_status(args: dict[str, Any]) -> dict[str, Any]:
    return {}


class ActionRegistry:
    """Allowlisted system operations; arbitrary shell commands are never permitted."""

    def __init__(self, specs: dict[str, ActionSpec] | None = None) -> None:
        self._specs: dict[str, ActionSpec] = specs or {
            "system.status": ActionSpec(
                action_id="system.status",
                risk=ActionRisk.LOW,
                summary="Read local CPU, RAM, and disk status",
                validator=_validate_system_status,
            ),
            "app.open": ActionSpec(
                action_id="app.open",
                risk=ActionRisk.LOW,
                summary="Launch an allowlisted desktop application",
                validator=_validate_open_app,
            ),
            "file.read_info": ActionSpec(
                action_id="file.read_info",
                risk=ActionRisk.LOW,
                summary="Inspect metadata of a specific file or folder",
                validator=_validate_read_path,
            ),
            "file.write_note": ActionSpec(
                action_id="file.write_note",
                risk=ActionRisk.SENSITIVE,
                summary="Write text into a specific target file",
                validator=_validate_read_path,
            ),
            "file.delete_single": ActionSpec(
                action_id="file.delete_single",
                risk=ActionRisk.DESTRUCTIVE,
                summary="Delete a single target file (non-recursive)",
                validator=_validate_single_file_delete,
                safer_alternative="Move the file to Trash/Recycle Bin instead of permanent deletion.",
            ),
        }

    def get(self, action_id: str) -> ActionSpec:
        if action_id not in self._specs:
            raise PermissionDeniedError(f"Action '{action_id}' is not in the allowlisted registry.")
        return self._specs[action_id]

    def validate(self, action_id: str, args: dict[str, Any]) -> tuple[ActionSpec, dict[str, Any]]:
        spec = self.get(action_id)
        cleaned = spec.validator(dict(args))
        return spec, cleaned

    def list_actions(self) -> list[ActionSpec]:
        return list(self._specs.values())
