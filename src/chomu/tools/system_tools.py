"""Allowlisted, non-shell system tool executors (invoked ONLY via PermissionGate)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import psutil

from chomu.config import ChomuConfig
from chomu.errors import PermissionDeniedError, ToolExecutionError

_LINUX_APPS: dict[str, tuple[str, ...]] = {
    "firefox": ("firefox",),
    "brave": ("brave-browser", "brave"),
    "chromium": ("chromium", "chromium-browser"),
    "terminal": ("x-terminal-emulator", "gnome-terminal", "xfce4-terminal", "qterminal", "xterm"),
    "files": ("xdg-open", "."),
    "code": ("code",),
    "calc": ("gnome-calculator", "galculator", "kcalc"),
    "editor": ("xdg-open",),
}

_WINDOWS_APPS: dict[str, tuple[str, ...]] = {
    "firefox": ("firefox.exe",),
    "brave": ("brave.exe",),
    "chromium": ("chrome.exe", "msedge.exe"),
    "terminal": ("wt.exe", "cmd.exe"),
    "files": ("explorer.exe",),
    "code": ("code.cmd", "code.exe"),
    "calc": ("calc.exe",),
    "notepad": ("notepad.exe",),
    "editor": ("notepad.exe",),
}

_BLOCKED_PREFIXES = (
    "/etc",
    "/boot",
    "/proc",
    "/sys",
    "/dev",
    "/root",
    "c:\\windows",
    "c:/windows",
)


def _ensure_safe_read_target(raw_path: str, project_root: Path) -> Path:
    candidate = Path(raw_path)
    resolved = candidate.resolve() if candidate.is_absolute() else (project_root / candidate).resolve()
    lower = str(resolved).lower()
    if any(lower == p or lower.startswith(p + "/") or lower.startswith(p + "\\") for p in _BLOCKED_PREFIXES):
        raise PermissionDeniedError(f"Access to restricted system path is blocked: {resolved}")
    return resolved


def _resolve_sandbox_note(raw_path: str, notes_dir: Path) -> Path:
    notes_root = notes_dir.resolve()
    notes_root.mkdir(parents=True, exist_ok=True)
    target = (notes_root / raw_path).resolve()
    if target != notes_root and notes_root not in target.parents:
        raise PermissionDeniedError("Path escapes the Chomu notes sandbox.")
    if target == notes_root:
        raise PermissionDeniedError("Target must be a file inside the notes directory.")
    return target


class SystemTools:
    """Stateless allowlisted OS actions executed only after PermissionGate approval."""

    def __init__(self, cfg: ChomuConfig, platform_name: str | None = None) -> None:
        self.cfg = cfg
        self.platform_name = (platform_name or ("windows" if sys.platform.startswith("win") else "linux")).lower()
        self.notes_dir = cfg.data_path / "notes"
        self.trash_dir = cfg.data_path / "trash"

    def execute(self, action_id: str, args: dict[str, Any]) -> dict[str, Any]:
        handlers = {
            "system.status": self._system_status,
            "app.open": self._app_open,
            "file.read_info": self._file_read_info,
            "file.write_note": self._file_write_note,
            "file.trash_single": self._file_trash_single,
            "file.delete_single": self._file_delete_single,
        }
        handler = handlers.get(action_id)
        if handler is None:
            raise PermissionDeniedError(f"Unsupported tool action: {action_id}")
        return handler(args)

    def _system_status(self, args: dict[str, Any]) -> dict[str, Any]:
        vm = psutil.virtual_memory()
        disk = psutil.disk_usage(str(self.cfg.project_root))
        return {
            "cpu_percent": psutil.cpu_percent(interval=0.1),
            "ram_used_gb": round(vm.used / (1024**3), 2),
            "ram_available_gb": round(vm.available / (1024**3), 2),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "disk_free_gb": round(disk.free / (1024**3), 2),
        }

    def _app_open(self, args: dict[str, Any]) -> dict[str, Any]:
        app_name = str(args["app_name"]).lower()
        mapping = _WINDOWS_APPS if self.platform_name == "windows" else _LINUX_APPS
        candidates = mapping.get(app_name)
        if not candidates:
            raise PermissionDeniedError(f"Application '{app_name}' is not in the allowlist for {self.platform_name}.")

        if app_name == "files" and self.platform_name != "windows":
            cmd = ["xdg-open", str(self.cfg.project_root)]
            binary = shutil.which("xdg-open")
        else:
            binary = next((shutil.which(c) for c in candidates if shutil.which(c)), None)
            cmd = [binary] if binary else []

        if not binary or not cmd:
            raise ToolExecutionError(f"Executable for '{app_name}' not found on PATH.")

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                shell=False,
            )
            return {"launched": app_name, "binary": binary, "pid": proc.pid}
        except OSError as exc:
            raise ToolExecutionError(f"Failed to launch '{app_name}': {exc}") from exc

    def _file_read_info(self, args: dict[str, Any]) -> dict[str, Any]:
        target = _ensure_safe_read_target(str(args["path"]), self.cfg.project_root)
        if not target.exists():
            return {"path": str(target), "exists": False}
        stat = target.stat()
        kind = "directory" if target.is_dir() else "file"
        return {
            "path": str(target),
            "exists": True,
            "type": kind,
            "size_bytes": stat.st_size,
            "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        }

    def _file_write_note(self, args: dict[str, Any]) -> dict[str, Any]:
        target = _resolve_sandbox_note(str(args["path"]), self.notes_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(args["content"]), encoding="utf-8")
        return {"written": str(target), "bytes": target.stat().st_size}

    def _file_trash_single(self, args: dict[str, Any]) -> dict[str, Any]:
        target = _resolve_sandbox_note(str(args["path"]), self.notes_dir)
        if not target.exists() or target.is_dir():
            raise ToolExecutionError(f"Note file not found or is a directory: {target}")
        self.trash_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = self.trash_dir / f"{stamp}_{target.name}"
        shutil.move(str(target), str(dest))
        return {"trashed_from": str(target), "moved_to": str(dest)}

    def _file_delete_single(self, args: dict[str, Any]) -> dict[str, Any]:
        target = _resolve_sandbox_note(str(args["path"]), self.notes_dir)
        if not target.exists():
            raise ToolExecutionError(f"File not found: {target}")
        if target.is_dir() or target.is_symlink():
            raise PermissionDeniedError("Refusing to delete directories or symlinks.")
        target.unlink()
        return {"deleted": str(target)}
