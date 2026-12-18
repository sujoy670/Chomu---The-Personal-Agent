"""Cross-platform factory."""

from __future__ import annotations

import sys

from chomu.errors import PlatformError
from chomu.platform.base import PlatformAdapter, SystemReport
from chomu.platform.linux import LinuxAdapter
from chomu.platform.windows import WindowsAdapter


def detect_platform(system_name: str | None = None) -> PlatformAdapter:
    """Return the appropriate OS adapter for Linux or Windows."""
    target = (system_name or sys.platform).lower()
    if target.startswith("linux"):
        return LinuxAdapter()
    if target.startswith("win"):
        return WindowsAdapter()
    raise PlatformError(f"Unsupported operating system: {target}")


__all__ = ["PlatformAdapter", "SystemReport", "LinuxAdapter", "WindowsAdapter", "detect_platform"]
