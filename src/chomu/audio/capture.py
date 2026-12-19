"""Privacy-first RAM-only microphone capture stream."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np

from chomu.audio.vad import VADDetector
from chomu.errors import AudioDeviceError, AuthenticationError


def wipe_audio_buffer(buffer: np.ndarray | None) -> None:
    """Zero out temporary in-memory audio buffers after processing."""
    if buffer is not None and buffer.size > 0 and buffer.flags.writeable:
        buffer.fill(0)


def extract_speech_frames(
    pcm_int16: np.ndarray,
    vad: VADDetector,
    sample_rate: int = 16000,
    frame_samples: int = 1280,
    min_speech_seconds: float = 1.2,
) -> np.ndarray:
    """Keep only VAD-confirmed speech frames; fail closed if speech < min_speech_seconds."""
    if pcm_int16.size == 0:
        raise AuthenticationError("Empty audio buffer; no speech detected.")

    vad.reset()
    speech_chunks: list[np.ndarray] = []
    min_samples = int(min_speech_seconds * sample_rate)

    try:
        for start in range(0, pcm_int16.size, frame_samples):
            chunk = pcm_int16[start : start + frame_samples]
            if chunk.size < 480:
                continue
            is_speech, _ = vad.is_speech(chunk)
            if is_speech:
                speech_chunks.append(chunk.copy())

        speech = np.concatenate(speech_chunks) if speech_chunks else np.empty(0, dtype=np.int16)
        if speech.size < min_samples:
            wipe_audio_buffer(speech)
            got_s = round(speech.size / max(sample_rate, 1), 2)
            raise AuthenticationError(
                f"Insufficient valid speech detected ({got_s}s < {min_speech_seconds:.1f}s)."
            )
        return speech
    finally:
        for buf in speech_chunks:
            wipe_audio_buffer(buf)
        speech_chunks.clear()


def capture_speech_clip(
    stream: AudioStream,
    vad: VADDetector,
    sample_rate: int = 16000,
    frame_samples: int = 1280,
    startup_discard_ms: int = 240,
    min_speech_seconds: float = 1.2,
    target_speech_seconds: float = 2.5,
    max_listen_seconds: float = 6.0,
    on_ready: Callable[[], None] | None = None,
) -> np.ndarray:
    """Capture VAD-confirmed speech from mic after discarding startup transient."""
    frame_ms = max(1, int(round((frame_samples / sample_rate) * 1000)))
    discard_frames = max(0, startup_discard_ms // frame_ms)
    min_speech_frames = max(1, int(np.ceil((min_speech_seconds * 1000.0) / frame_ms)))
    target_speech_frames = max(min_speech_frames, int(np.ceil((target_speech_seconds * 1000.0) / frame_ms)))
    max_total_frames = max(target_speech_frames, int(np.ceil((max_listen_seconds * 1000.0) / frame_ms)))
    trailing_silence_limit = max(2, 640 // frame_ms)

    speech_frames: list[np.ndarray] = []
    trailing_silence = 0
    total_frames = 0
    max_rms = 0.0
    max_vad = 0.0
    stream.open()
    try:
        # Discard PortAudio/PipeWire startup ramp & click frames before VAD.
        for _ in range(discard_frames):
            wipe_audio_buffer(stream.read_frame())

        vad.reset()
        if on_ready is not None:
            on_ready()
        for _ in range(max_total_frames):
            frame = stream.read_frame()
            total_frames += 1
            frame_rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2))) if frame.size else 0.0
            is_speech, vad_score = vad.is_speech(frame)
            max_rms = max(max_rms, frame_rms)
            max_vad = max(max_vad, float(vad_score))
            if is_speech:
                speech_frames.append(frame.copy())
                trailing_silence = 0
                if len(speech_frames) >= target_speech_frames:
                    wipe_audio_buffer(frame)
                    break
            else:
                trailing_silence += 1
                if len(speech_frames) >= min_speech_frames and trailing_silence >= trailing_silence_limit:
                    wipe_audio_buffer(frame)
                    break
            wipe_audio_buffer(frame)

        if len(speech_frames) < min_speech_frames:
            got_s = round((len(speech_frames) * frame_samples) / max(sample_rate, 1), 2)
            raise AuthenticationError(
                f"Insufficient valid speech detected ({got_s}s < {min_speech_seconds:.1f}s; "
                f"frames={len(speech_frames)}/{total_frames}, max_rms={max_rms:.1f}, max_vad={max_vad:.3f}); "
                "speak clearly and retry."
            )

        from chomu.security.spoofing import check_audio_liveness

        clip = np.concatenate(speech_frames)
        liveness = check_audio_liveness(clip, sample_rate=sample_rate, min_audio_seconds=min_speech_seconds)
        if not liveness.passed:
            wipe_audio_buffer(clip)
            raise AuthenticationError(f"Audio sample failed quality/liveness check: {liveness.reason}")
        return clip
    finally:
        for buf in speech_frames:
            wipe_audio_buffer(buf)
        speech_frames.clear()
        stream.close()


class AudioStream(ABC):
    """Abstract 16kHz mono int16 frame source."""

    @abstractmethod
    def open(self) -> None:
        """Open the audio input stream."""

    @abstractmethod
    def read_frame(self) -> np.ndarray:
        """Read one mono int16 audio frame."""

    @abstractmethod
    def close(self) -> None:
        """Close the audio input stream cleanly."""


class SoundDeviceStream(AudioStream):
    """Cross-platform sounddevice InputStream (PipeWire/Pulse/ALSA/WASAPI)."""

    def __init__(self, sample_rate: int = 16000, frame_samples: int = 1280) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self._stream = None

    def open(self) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise AudioDeviceError(f"sounddevice unavailable: {exc}") from exc

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self.frame_samples,
            )
            self._stream.start()
        except Exception as exc:
            self._stream = None
            raise AudioDeviceError(f"Cannot open microphone input stream: {exc}") from exc

    def read_frame(self) -> np.ndarray:
        if self._stream is None:
            raise AudioDeviceError("Audio input stream is not open.")
        try:
            data, overflowed = self._stream.read(self.frame_samples)
            if overflowed:
                # Non-fatal warning condition; keep frame usable without crashing.
                pass
            return np.asarray(data, dtype=np.int16).reshape(-1)
        except Exception as exc:
            raise AudioDeviceError(f"Microphone read failed: {exc}") from exc

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
