"""Cross-platform factory."""

from __future__ import annotations

from pathlib import Path
import sys

from chomu.errors import PlatformError
from chomu.platform.base import PlatformAdapter, SystemReport
from chomu.platform.linux import LinuxAdapter
from chomu.platform.linux_service import LinuxSystemdService
from chomu.platform.service_base import ServiceManager, ServiceStatus
from chomu.platform.windows import WindowsAdapter
from chomu.platform.windows_service import WindowsTaskSchedulerService


def detect_platform(system_name: str | None = None) -> PlatformAdapter:
    """Return the appropriate OS adapter for Linux or Windows."""
    target = (system_name or sys.platform).lower()
    if target.startswith("linux"):
        return LinuxAdapter()
    if target.startswith("win"):
        return WindowsAdapter()
    raise PlatformError(f"Unsupported operating system: {target}")


def get_service_manager(
    project_root: Path,
    python_exe: Path | None = None,
    system_name: str | None = None,
) -> ServiceManager:
    """Return the OS-appropriate background auto-start service manager."""
    py = python_exe or Path(sys.executable)
    target = (system_name or sys.platform).lower()
    if target.startswith("linux"):
        return LinuxSystemdService(project_root=project_root, python_exe=py)
    if target.startswith("win"):
        return WindowsTaskSchedulerService(project_root=project_root, python_exe=py)
    raise PlatformError(f"Unsupported operating system for service management: {target}")


__all__ = [
    "LinuxAdapter",
    "LinuxSystemdService",
    "PlatformAdapter",
    "ServiceManager",
    "ServiceStatus",
    "SystemReport",
    "WindowsAdapter",
    "WindowsTaskSchedulerService",
    "detect_platform",
    "get_service_manager",
]
