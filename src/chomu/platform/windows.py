"""Windows 10/11 platform adapter."""

from __future__ import annotations

import platform
import shutil
import subprocess

from chomu.platform.base import PlatformAdapter


class WindowsAdapter(PlatformAdapter):
    """Windows-specific diagnostics and audio/dependency probes."""

    @property
    def name(self) -> str:
        return "windows"

    def detect_distro(self) -> tuple[str, bool]:
        return f"Windows {platform.release()} ({platform.version()})", False

    def required_system_binaries(self) -> tuple[str, ...]:
        return ("ffmpeg", "ollama", "schtasks")

    def check_audio_devices(self) -> tuple[str, bool, bool, list[str]]:
        warnings: list[str] = []
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if not ps:
            warnings.append("PowerShell unavailable; cannot probe Windows audio endpoints.")
            return "wasapi", False, False, warnings

        cmd = [
            ps,
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_SoundDevice | Select-Object -ExpandProperty Status",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
            ok = proc.returncode == 0 and "OK" in proc.stdout
            if not ok:
                warnings.append("No active Win32_SoundDevice with status OK detected.")
            return "wasapi", ok, ok, warnings
        except (OSError, subprocess.TimeoutExpired):
            warnings.append("Timed out probing Windows sound devices.")
            return "wasapi", False, False, warnings
