"""Linux (Kali & standard distributions) platform adapter."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

from chomu.platform.base import PlatformAdapter


def _run_probe(cmd: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3, check=False)
        return proc.returncode, proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return 1, ""


def _parse_wpctl_audio(status_output: str) -> tuple[bool, bool]:
    """Detect whether wpctl status lists at least one audio sink and source."""
    in_audio = False
    section = ""
    has_sink = False
    has_source = False
    for raw_line in status_output.splitlines():
        stripped = raw_line.strip()
        if stripped == "Audio":
            in_audio = True
            continue
        if in_audio and stripped in ("Video", "Settings"):
            break
        if not in_audio:
            continue
        if "Sinks:" in raw_line:
            section = "sinks"
            continue
        if "Sources:" in raw_line:
            section = "sources"
            continue
        if any(label in raw_line for label in ("Devices:", "Filters:", "Streams:")):
            section = ""
            continue
        # Device lines contain a numeric node id followed by '.'
        cleaned = stripped.lstrip("│├─└* ").strip()
        if cleaned and cleaned[0].isdigit() and "." in cleaned:
            if section == "sinks":
                has_sink = True
            elif section == "sources":
                has_source = True
    return has_source, has_sink


class LinuxAdapter(PlatformAdapter):
    """Linux-specific diagnostics and audio/dependency probes."""

    @property
    def name(self) -> str:
        return "linux"

    def detect_distro(self) -> tuple[str, bool]:
        os_release = Path("/etc/os-release")
        if not os_release.exists():
            return "Linux (unknown)", False
        content = os_release.read_text(encoding="utf-8", errors="replace")
        pretty = "Linux"
        for line in content.splitlines():
            if line.startswith("PRETTY_NAME="):
                pretty = line.split("=", 1)[1].strip().strip('"')
                break
        is_kali = "kali" in content.lower()
        return pretty, is_kali

    def required_system_binaries(self) -> tuple[str, ...]:
        return ("ffmpeg", "ollama", "systemctl")

    def check_audio_devices(self) -> tuple[str, bool, bool, list[str]]:
        warnings: list[str] = []
        if shutil.which("wpctl"):
            rc, out = _run_probe(["wpctl", "status"])
            if rc == 0 and out:
                mic_ok, spk_ok = _parse_wpctl_audio(out)
                if not mic_ok:
                    warnings.append("No active PipeWire microphone source found via wpctl.")
                if not spk_ok:
                    warnings.append("No active PipeWire speaker sink found via wpctl.")
                return "pipewire", mic_ok, spk_ok, warnings

        if shutil.which("pactl"):
            rc_in, out_in = _run_probe(["pactl", "list", "short", "sources"])
            rc_out, out_out = _run_probe(["pactl", "list", "short", "sinks"])
            if rc_in == 0 and rc_out == 0:
                backend = "pipewire-pulse" if shutil.which("pipewire") else "pulseaudio"
                # Exclude PipeWire/Pulse monitor sources when checking real mics
                real_sources = [
                    line for line in out_in.splitlines() if line.strip() and ".monitor" not in line
                ]
                mic_ok = len(real_sources) > 0
                spk_ok = len([line for line in out_out.splitlines() if line.strip()]) > 0
                if not mic_ok:
                    warnings.append("No active microphone source found via pactl.")
                if not spk_ok:
                    warnings.append("No active speaker sink found via pactl.")
                return backend, mic_ok, spk_ok, warnings

        if shutil.which("arecord"):
            rc, out = _run_probe(["arecord", "-l"])
            mic_ok = rc == 0 and "card " in out.lower()
            rc_p, out_p = _run_probe(["aplay", "-l"])
            spk_ok = rc_p == 0 and "card " in out_p.lower()
            if not mic_ok:
                warnings.append("No ALSA capture card detected via arecord -l.")
            return "alsa", mic_ok, spk_ok, warnings

        warnings.append("No wpctl, pactl, or arecord found; cannot verify Linux audio hardware.")
        return "pipewire" if shutil.which("pipewire") else "unknown", False, False, warnings
