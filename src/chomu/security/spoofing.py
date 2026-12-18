"""Heuristic replay and audio-spoofing checks (probabilistic defense-in-depth)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpoofCheckResult:
    passed: bool
    reason: str
    metrics: dict[str, float]


def check_audio_liveness(
    pcm_int16: np.ndarray,
    sample_rate: int = 16000,
    min_audio_seconds: float = 1.0,
) -> SpoofCheckResult:
    """Run lightweight signal checks to flag obvious replay/synthetic anomalies.

    Note: Acoustic heuristics are probabilistic and cannot guarantee detection of
    every replay or advanced neural voice-cloning attack.
    """
    if pcm_int16.size == 0 or sample_rate <= 0:
        return SpoofCheckResult(passed=False, reason="empty_audio", metrics={})

    duration = float(pcm_int16.size) / float(sample_rate)
    if duration < min_audio_seconds:
        return SpoofCheckResult(
            passed=False,
            reason="audio_too_short",
            metrics={"duration_s": round(duration, 3)},
        )

    samples = pcm_int16.astype(np.float32)
    rms = float(np.sqrt(np.mean(samples**2)))
    peak = float(np.max(np.abs(samples)))
    clipping_ratio = float(np.mean(np.abs(samples) >= 32700.0))
    crest_factor = peak / max(rms, 1e-6)

    # Check high-frequency energy (>3.5 kHz) when sample rate covers it; tiny phone speakers attenuate heavily.
    hf_ratio = 1.0
    if sample_rate >= 8000 and samples.size >= 512:
        spectrum = np.abs(np.fft.rfft(samples)) ** 2
        freqs = np.fft.rfftfreq(samples.size, d=1.0 / sample_rate)
        total_power = float(np.sum(spectrum)) + 1e-9
        hf_power = float(np.sum(spectrum[freqs >= 3500.0]))
        hf_ratio = hf_power / total_power

    metrics = {
        "duration_s": round(duration, 3),
        "rms": round(rms, 2),
        "clipping_ratio": round(clipping_ratio, 4),
        "crest_factor": round(crest_factor, 3),
        "hf_ratio": round(hf_ratio, 5),
    }

    if rms < 180.0:
        return SpoofCheckResult(passed=False, reason="low_energy_or_silence", metrics=metrics)
    if clipping_ratio >= 0.12:
        return SpoofCheckResult(passed=False, reason="clipped_speaker_replay", metrics=metrics)
    if crest_factor < 2.2:
        return SpoofCheckResult(passed=False, reason="flat_synthetic_waveform", metrics=metrics)
    if hf_ratio < 0.0002:
        return SpoofCheckResult(passed=False, reason="bandlimited_replay_suspected", metrics=metrics)

    return SpoofCheckResult(passed=True, reason="ok", metrics=metrics)
