"""Tests for Linux and Windows platform adapters."""

from __future__ import annotations

import pytest

from chomu.errors import PlatformError
from chomu.platform import LinuxAdapter, WindowsAdapter, detect_platform
from chomu.platform.linux import _parse_wpctl_audio


def test_detect_platform_factory() -> None:
    assert isinstance(detect_platform("linux"), LinuxAdapter)
    assert isinstance(detect_platform("win32"), WindowsAdapter)
    with pytest.raises(PlatformError):
        detect_platform("darwin")


def test_current_linux_report_collects_hardware_and_deps() -> None:
    adapter = detect_platform("linux")
    report = adapter.collect_system_report()

    assert report.os_name == "linux"
    assert report.cpu_logical_cores >= 1
    assert report.ram_total_gb > 0
    assert report.audio_input_available is True
    assert report.audio_output_available is True
    assert "ffmpeg" in report.dependencies
    assert "ollama" in report.dependencies
    assert "systemctl" in report.dependencies


def test_parse_wpctl_audio_extracts_sinks_and_sources() -> None:
    sample = """
Audio
 ├─ Sinks:
 │  *   55. Built-in Speaker [vol: 1.00]
 ├─ Sources:
 │  *   57. Digital Microphone [vol: 0.20]
Video
"""
    mic_ok, spk_ok = _parse_wpctl_audio(sample)
    assert mic_ok is True
    assert spk_ok is True


def test_windows_adapter_handles_missing_powershell(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = WindowsAdapter()
    monkeypatch.setattr("chomu.platform.windows.shutil.which", lambda _: None)
    backend, mic_ok, spk_ok, warnings = adapter.check_audio_devices()

    assert backend == "wasapi"
    assert mic_ok is False
    assert spk_ok is False
    assert warnings
