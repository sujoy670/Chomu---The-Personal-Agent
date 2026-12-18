"""Windows Task Scheduler auto-start service manager for Chomu."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

from chomu.errors import PlatformError
from chomu.platform.service_base import ServiceManager, ServiceStatus


def render_windows_launcher(project_root: Path, python_exe: Path) -> str:
    """Create hidden VBScript launcher so background daemon opens no console window."""
    py_dir = python_exe.parent
    pythonw = py_dir / "pythonw.exe"
    target_py = str(pythonw if pythonw.exists() else python_exe)
    root = str(project_root)
    return (
        'Set shell = CreateObject("WScript.Shell")\n'
        f'shell.CurrentDirectory = "{root}"\n'
        f'Set env = shell.Environment("PROCESS")\n'
        f'env("CHOMU_ROOT") = "{root}"\n'
        f'shell.Run """{target_py}"" -m chomu.main --daemon", 0, False\n'
    )


class WindowsTaskSchedulerService(ServiceManager):
    """Manages Windows ONLOGON Task Scheduler job for Chomu."""

    TASK_NAME = "ChomuPersonalAgent"

    def __init__(self, project_root: Path, python_exe: Path) -> None:
        self.project_root = Path(os.path.abspath(project_root))
        self.python_exe = Path(os.path.abspath(python_exe))
        self.launcher_path = self.project_root / "scripts" / "launch_chomu_hidden.vbs"

    def _schtasks(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        if not shutil.which("schtasks"):
            raise PlatformError("schtasks.exe is not available.")
        proc = subprocess.run(
            ["schtasks", *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if check and proc.returncode != 0:
            msg = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
            raise PlatformError(f"schtasks {' '.join(args)} failed: {msg}")
        return proc

    def install(self) -> str:
        self.launcher_path.parent.mkdir(parents=True, exist_ok=True)
        self.launcher_path.write_text(
            render_windows_launcher(self.project_root, self.python_exe),
            encoding="utf-8",
        )
        tr = f'wscript.exe "{self.launcher_path}"'
        self._schtasks("/Create", "/TN", self.TASK_NAME, "/SC", "ONLOGON", "/RL", "LIMITED", "/F", "/TR", tr)
        return f"Installed Windows Task Scheduler job '{self.TASK_NAME}'"

    def uninstall(self) -> str:
        if shutil.which("schtasks"):
            self._schtasks("/End", "/TN", self.TASK_NAME, check=False)
            self._schtasks("/Delete", "/TN", self.TASK_NAME, "/F", check=False)
        self.launcher_path.unlink(missing_ok=True)
        return f"Uninstalled Windows Task Scheduler job '{self.TASK_NAME}'"

    def start(self) -> str:
        self._schtasks("/Run", "/TN", self.TASK_NAME)
        return f"Started Windows Task '{self.TASK_NAME}'"

    def stop(self) -> str:
        self._schtasks("/End", "/TN", self.TASK_NAME, check=False)
        return f"Stopped Windows Task '{self.TASK_NAME}'"

    def status(self) -> ServiceStatus:
        if not shutil.which("schtasks"):
            return ServiceStatus(installed=False, active=False, backend="windows-schtasks", detail="schtasks missing")
        proc = self._schtasks("/Query", "/TN", self.TASK_NAME, "/FO", "LIST", check=False)
        if proc.returncode != 0:
            return ServiceStatus(installed=False, active=False, backend="windows-schtasks", detail="not installed")
        active = "Running" in proc.stdout
        return ServiceStatus(
            installed=True,
            active=active,
            backend="windows-schtasks",
            detail="running" if active else "ready",
        )
