"""Linux systemd user-service manager for Chomu."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

from chomu.errors import PlatformError
from chomu.platform.service_base import ServiceManager, ServiceStatus


def render_systemd_unit(project_root: Path, python_exe: Path) -> str:
    """Render portable systemd --user unit preserving venv symlink and spaces."""
    root = os.path.abspath(project_root)
    # Keep symlink path (.venv/bin/python) intact so virtualenv site-packages load.
    py = os.path.abspath(python_exe)
    return (
        "[Unit]\n"
        "Description=Chomu Personal AI Agent\n"
        "After=default.target pipewire.service pulseaudio.service sound.target\n"
        "StartLimitIntervalSec=120\n"
        "StartLimitBurst=5\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"WorkingDirectory={root}\n"
        f'Environment="CHOMU_ROOT={root}"\n'
        f'ExecStart="{py}" -m chomu.main --daemon\n'
        "NoNewPrivileges=yes\n"
        "Restart=on-failure\n"
        "RestartSec=5\n"
        "KillSignal=SIGTERM\n"
        "TimeoutStopSec=15\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


class LinuxSystemdService(ServiceManager):
    """Manages ~/.config/systemd/user/chomu.service via systemctl --user."""

    SERVICE_NAME = "chomu.service"

    def __init__(
        self,
        project_root: Path,
        python_exe: Path,
        unit_dir: Path | None = None,
    ) -> None:
        self.project_root = Path(os.path.abspath(project_root))
        self.python_exe = Path(os.path.abspath(python_exe))
        self.unit_dir = unit_dir or (Path.home() / ".config" / "systemd" / "user")
        self.unit_path = self.unit_dir / self.SERVICE_NAME

    def _systemctl(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        if not shutil.which("systemctl"):
            raise PlatformError("systemctl is not available on this Linux system.")
        proc = subprocess.run(
            ["systemctl", "--user", *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if check and proc.returncode != 0:
            msg = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
            raise PlatformError(f"systemctl --user {' '.join(args)} failed: {msg}")
        return proc

    def install(self) -> str:
        self.unit_dir.mkdir(parents=True, exist_ok=True)
        self.unit_path.write_text(render_systemd_unit(self.project_root, self.python_exe), encoding="utf-8")
        self._systemctl("daemon-reload")
        self._systemctl("enable", self.SERVICE_NAME)
        return f"Installed and enabled {self.unit_path}"

    def uninstall(self) -> str:
        if shutil.which("systemctl"):
            self._systemctl("stop", self.SERVICE_NAME, check=False)
            self._systemctl("disable", self.SERVICE_NAME, check=False)
        removed = False
        if self.unit_path.exists():
            self.unit_path.unlink()
            removed = True
        if shutil.which("systemctl"):
            self._systemctl("daemon-reload", check=False)
        return f"Uninstalled {self.SERVICE_NAME}" if removed else f"{self.SERVICE_NAME} was not installed"

    def start(self) -> str:
        if not self.unit_path.exists():
            raise PlatformError(f"{self.SERVICE_NAME} is not installed. Run install first.")
        self._systemctl("start", self.SERVICE_NAME)
        return f"Started {self.SERVICE_NAME}"

    def stop(self) -> str:
        self._systemctl("stop", self.SERVICE_NAME, check=False)
        return f"Stopped {self.SERVICE_NAME}"

    def status(self) -> ServiceStatus:
        installed = self.unit_path.exists()
        if not shutil.which("systemctl"):
            return ServiceStatus(installed=installed, active=False, backend="systemd-user", detail="systemctl missing")
        proc = self._systemctl("is-active", self.SERVICE_NAME, check=False)
        state_text = proc.stdout.strip() or proc.stderr.strip() or "inactive"
        return ServiceStatus(
            installed=installed,
            active=(proc.returncode == 0 and state_text == "active"),
            backend="systemd-user",
            detail=state_text,
        )
