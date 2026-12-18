"""Cross-platform OS adapter interface and shared diagnostics types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import platform
import shutil

import psutil


@dataclass(frozen=True)
class SystemReport:
    os_name: str
    os_release: str
    distro: str
    is_kali: bool
    python_version: str
    cpu_logical_cores: int
    ram_total_gb: float
    ram_available_gb: float
    audio_backend: str
    audio_input_available: bool
    audio_output_available: bool
    dependencies: dict[str, bool] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class PlatformAdapter(ABC):
    """OS-specific operations isolated behind a portable interface."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Normalized platform identifier ('linux' or 'windows')."""

    @abstractmethod
    def detect_distro(self) -> tuple[str, bool]:
        """Return (human-readable distro/version, is_kali)."""

    @abstractmethod
    def check_audio_devices(self) -> tuple[str, bool, bool, list[str]]:
        """Return (backend_name, input_available, output_available, warnings)."""

    @abstractmethod
    def required_system_binaries(self) -> tuple[str, ...]:
        """Return OS-level binaries checked during diagnostics."""

    def ensure_runtime_dirs(self, dirs: tuple[Path, ...]) -> None:
        """Create project-local runtime directories safely."""
        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)

    def check_dependencies(self) -> dict[str, bool]:
        """Check availability of OS binaries on PATH."""
        return {cmd: shutil.which(cmd) is not None for cmd in self.required_system_binaries()}

    def collect_system_report(self) -> SystemReport:
        """Collect hardware, OS, audio, and dependency status safely."""
        vm = psutil.virtual_memory()
        distro, is_kali = self.detect_distro()
        backend, mic_ok, spk_ok, audio_warnings = self.check_audio_devices()
        deps = self.check_dependencies()
        warnings = list(audio_warnings)

        if not deps.get("ffmpeg", True):
            warnings.append("ffmpeg not found on PATH; audio format conversion may fail.")
        if not deps.get("ollama", True):
            warnings.append("ollama not found on PATH; local LLM requires Ollama or local GGUF runtime.")

        return SystemReport(
            os_name=self.name,
            os_release=platform.release(),
            distro=distro,
            is_kali=is_kali,
            python_version=platform.python_version(),
            cpu_logical_cores=psutil.cpu_count(logical=True) or 1,
            ram_total_gb=round(vm.total / (1024**3), 2),
            ram_available_gb=round(vm.available / (1024**3), 2),
            audio_backend=backend,
            audio_input_available=mic_ok,
            audio_output_available=spk_ok,
            dependencies=deps,
            warnings=warnings,
        )
