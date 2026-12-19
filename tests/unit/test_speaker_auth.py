"""Unit tests for speaker verification, enrollment authorization, calibration, and spoofing checks."""

from __future__ import annotations

from pathlib import Path
import stat

import numpy as np
import pytest

from chomu.audio import AudioStream, SileroOnnxVAD, VADDetector, capture_speech_clip, extract_speech_frames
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


class _ScriptedStream(AudioStream):
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self._idx = 0
        self.closed = False

    def open(self) -> None:
        self.closed = False

    def read_frame(self) -> np.ndarray:
        if self._idx >= len(self._frames):
            return np.zeros(1280, dtype=np.int16)
        frame = self._frames[self._idx]
        self._idx += 1
        return frame

    def close(self) -> None:
        self.closed = True


class _TagVAD(VADDetector):
    """Deterministic VAD treating frames whose sample[0] == 777 or amplitude >= 1200 as speech."""

    def is_speech(self, pcm_int16: np.ndarray) -> tuple[bool, float]:
        if pcm_int16.size == 0:
            return False, 0.0
        # Ambient noise test frames use sample[1] == -1 to distinguish from speech
        if pcm_int16.size > 1 and int(pcm_int16[1]) == -999:
            return False, 0.1
        rms = float(np.sqrt(np.mean(pcm_int16.astype(np.float32) ** 2)))
        return (rms >= 900.0, 0.9 if rms >= 900.0 else 0.05)


def test_capture_speech_clip_discards_startup_transient_and_isolates_valid_speech() -> None:
    # First 3 frames (240ms) contain loud startup spike; must be discarded completely.
    startup_spike = np.full(1280, 15000, dtype=np.int16)
    startup_spike[0] = np.int16(12345)
    speech_full = _speech_like_clip(tag=0, seconds=1.6)
    speech_frames = [speech_full[i : i + 1280] for i in range(0, 16 * 1280, 1280)]
    noise_frame = np.full(1280, 1400, dtype=np.int16)
    noise_frame[1] = np.int16(-999)

    ready_events: list[str] = []
    stream = _ScriptedStream([startup_spike, startup_spike, startup_spike, noise_frame, *speech_frames])
    clip = capture_speech_clip(
        stream=stream,
        vad=_TagVAD(),
        startup_discard_ms=240,
        min_speech_seconds=1.2,
        target_speech_seconds=1.28,
        max_listen_seconds=4.0,
        on_ready=lambda: ready_events.append("ready"),
    )
    assert ready_events == ["ready"]
    assert stream.closed is True
    assert clip.size >= int(1.2 * 16000)
    # Startup spike marker and ambient noise marker must NOT be in captured speech.
    assert not np.any(clip == 12345)
    assert not np.any(clip == -999)


def test_capture_speech_clip_rejects_silence_ambient_noise_short_speech_and_clipping() -> None:
    vad = _TagVAD()

    # 1. Silence rejection
    with pytest.raises(AuthenticationError, match="Insufficient valid speech"):
        capture_speech_clip(_ScriptedStream([np.zeros(1280, dtype=np.int16)] * 20), vad=vad, max_listen_seconds=1.8)

    # 2. Ambient noise rejection (even with high RMS, VAD marks as non-speech) and safe diagnostic metrics
    ambient = np.full(1280, 1500, dtype=np.int16)
    ambient[1] = np.int16(-999)
    with pytest.raises(AuthenticationError) as exc_info:
        capture_speech_clip(_ScriptedStream([ambient.copy() for _ in range(20)]), vad=vad, max_listen_seconds=1.8)
    msg = str(exc_info.value)
    assert "Insufficient valid speech" in msg
    assert "frames=0/" in msg
    assert "max_rms=" in msg
    assert "max_vad=" in msg

    # 3. Short speech (< 1.2s = 15 frames; only 6 frames of speech)
    speech_full = _speech_like_clip(tag=0, seconds=1.2)
    short_frames = [speech_full[i : i + 1280] for i in range(0, 6 * 1280, 1280)]
    with pytest.raises(AuthenticationError, match="Insufficient valid speech"):
        capture_speech_clip(
            _ScriptedStream([np.zeros(1280, dtype=np.int16)] * 3 + short_frames),
            vad=vad,
            min_speech_seconds=1.2,
            max_listen_seconds=2.5,
        )

    # 4. Clipped audio rejection (use distinct copies so buffer wiping doesn't mutate future mock frames)
    with pytest.raises(AuthenticationError, match="clipped_speaker_replay"):
        capture_speech_clip(
            _ScriptedStream(
                [np.zeros(1280, dtype=np.int16) for _ in range(3)]
                + [np.full(1280, 32767, dtype=np.int16) for _ in range(16)]
            ),
            vad=vad,
            min_speech_seconds=1.2,
            target_speech_seconds=1.28,
            max_listen_seconds=3.0,
        )


def test_silero_vad_rejects_stationary_ambient_noise_if_model_present() -> None:
    silero_path = Path(__file__).resolve().parents[2] / "models" / "wakeword" / "silero_vad.onnx"
    if not silero_path.exists():
        pytest.skip("silero_vad.onnx not downloaded")
    vad = SileroOnnxVAD(silero_path, threshold=0.45)
    # Realistic 1/f room/fan ambient noise at RMS ~1200 must NOT be accepted as 1.2s valid speech
    rng = np.random.default_rng(7)
    white = rng.normal(0, 1.0, size=16000 * 2).astype(np.float32)
    freqs = np.fft.rfftfreq(white.size, d=1.0 / 16000)
    hum = np.fft.irfft(np.fft.rfft(white) / np.maximum(freqs, 20.0)).astype(np.float32)
    noise = np.clip(hum / (np.std(hum) + 1e-6) * 1200.0, -32767, 32767).astype(np.int16)
    with pytest.raises(AuthenticationError, match="Insufficient valid speech"):
        extract_speech_frames(noise, vad, sample_rate=16000, min_speech_seconds=1.2)


def test_enrollment_consistency_preserves_existing_profile_and_replaces_atomically(tmp_path: Path) -> None:
    profile_path = tmp_path / "voiceprint" / "owner_profile.json"
    verifier = SpeakerVerifier(
        profile_path=profile_path,
        backend=FakeEmbeddingBackend(),
        min_enrollment_samples=3,
        min_enrollment_consistency=0.50,
    )

    # Consistent enrollment succeeds and sets 0o600 permissions
    consistent = [_speech_like_clip(0, seconds=1.3) for _ in range(3)]
    verifier.enroll(consistent)
    original_bytes = profile_path.read_bytes()
    assert stat.S_IMODE(profile_path.stat().st_mode) == 0o600

    # Inconsistent samples (2 genuine + 1 orthogonal impostor) fail BEFORE overwriting existing profile
    inconsistent = [_speech_like_clip(0, seconds=1.3), _speech_like_clip(0, seconds=1.3), _speech_like_clip(2, seconds=1.3)]
    with pytest.raises(AuthenticationError, match="inconsistent"):
        verifier.enroll(inconsistent, replace_authorized=True)
    assert profile_path.read_bytes() == original_bytes
    assert stat.S_IMODE(profile_path.stat().st_mode) == 0o600

    # Valid replacement succeeds atomically with no leftover .tmp
    verifier.enroll(consistent, replace_authorized=True)
    assert not profile_path.with_suffix(".tmp").exists()
    assert stat.S_IMODE(profile_path.stat().st_mode) == 0o600

    # Verify with VAD rejects short/silent audio fail-closed
    vad_verifier = SpeakerVerifier(
        profile_path=profile_path,
        backend=FakeEmbeddingBackend(),
        vad=_TagVAD(),
    )
    res_silent = vad_verifier.verify(np.zeros(16000 * 2, dtype=np.int16))
    assert res_silent.authenticated is False
    assert res_silent.reason == "insufficient_speech"
