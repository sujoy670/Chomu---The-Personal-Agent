"""Unit tests for speaker verification, enrollment authorization, calibration, and spoofing checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from chomu.errors import AuthenticationError
from chomu.security import EmbeddingBackend, SpeakerVerifier, check_audio_liveness


class FakeEmbeddingBackend(EmbeddingBackend):
    """Deterministic unit-test backend mapping mean signal sign/magnitude to orthogonal vectors."""

    def __init__(self) -> None:
        self.loaded = False

    @property
    def is_loaded(self) -> bool:
        return self.loaded

    def embed(self, pcm_int16: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        self.loaded = True
        tag = int(pcm_int16[0]) % 3
        if tag == 0:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)  # Genuine owner
        if tag == 1:
            return np.array([0.67, 0.742, 0.0], dtype=np.float32)  # Uncertain (~0.67 cosine)
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)  # Impostor (0.0 cosine)

    def unload(self) -> None:
        self.loaded = False


def _speech_like_clip(tag: int, seconds: float = 1.2, sample_rate: int = 16000) -> np.ndarray:
    """Create a speech-like broadband waveform that passes basic liveness metrics."""
    n = int(seconds * sample_rate)
    t = np.arange(n, dtype=np.float32) / sample_rate
    # Modulated multi-harmonic + broadband signal so crest factor & HF ratio resemble real speech
    wave = (
        2500.0 * np.sin(2 * np.pi * 220 * t)
        + 1200.0 * np.sin(2 * np.pi * 1200 * t)
        + 900.0 * np.sin(2 * np.pi * 4200 * t)
    ) * (0.3 + 0.7 * np.sin(2 * np.pi * 3.0 * t) ** 2)
    pcm = np.clip(wave, -28000, 28000).astype(np.int16)
    # Encode deterministic test tag in sample[0] preserving non-clipping magnitude
    pcm[0] = np.int16(300 + tag)
    return pcm


def test_spoofing_checks_reject_silence_clipped_and_synthetic_flat_audio() -> None:
    silence = np.zeros(16000, dtype=np.int16)
    assert check_audio_liveness(silence).passed is False

    clipped = np.full(16000, 32767, dtype=np.int16)
    assert check_audio_liveness(clipped).passed is False

    flat_tone = np.full(16000, 1500, dtype=np.int16)
    assert check_audio_liveness(flat_tone).passed is False

    genuine = _speech_like_clip(tag=0)
    assert check_audio_liveness(genuine).passed is True


def test_speaker_verifier_fail_closed_calibration_and_replacement_auth(tmp_path: Path) -> None:
    profile_path = tmp_path / "voiceprint" / "owner_profile.json"
    verifier = SpeakerVerifier(
        profile_path=profile_path,
        backend=FakeEmbeddingBackend(),
        default_threshold=0.65,
        uncertain_margin=0.05,
        min_enrollment_samples=3,
    )

    # Fail-closed when un-enrolled
    assert verifier.verify(_speech_like_clip(0)).authenticated is False

    # Enroll with 3 owner samples
    samples = [_speech_like_clip(0) for _ in range(3)]
    verifier.enroll(samples)
    assert profile_path.exists()

    # Overwriting or resetting without owner authorization must fail
    with pytest.raises(AuthenticationError):
        verifier.enroll(samples, replace_authorized=False)
    with pytest.raises(AuthenticationError):
        verifier.reset_profile(owner_authorized=False)

    # Calibrate threshold using genuine + impostor samples
    calibrated = verifier.calibrate_threshold(
        genuine_samples=[_speech_like_clip(0)],
        impostor_samples=[_speech_like_clip(2)],
    )
    assert 0.55 <= calibrated.threshold <= 0.85

    # Genuine owner passes
    ok_res = verifier.verify(_speech_like_clip(0))
    assert ok_res.authenticated is True

    # Impostor rejected
    imp_res = verifier.verify(_speech_like_clip(2))
    assert imp_res.authenticated is False
    assert imp_res.reason == "unknown_speaker_rejected"

    # Uncertain score (in [threshold, threshold + uncertain_margin)) rejected fail-closed
    verifier._save_profile(
        type(calibrated)(
            centroid=calibrated.centroid,
            threshold=0.65,
            sample_count=3,
            created_at=calibrated.created_at,
        )
    )
    unc_res = verifier.verify(_speech_like_clip(1))
    assert unc_res.authenticated is False
    assert unc_res.uncertain is True
    assert unc_res.reason == "uncertain_speaker_rejected"
