"""Privacy-first RAM-only microphone capture stream."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from chomu.errors import AudioDeviceError


def wipe_audio_buffer(buffer: np.ndarray | None) -> None:
    """Zero out temporary in-memory audio buffers after processing."""
    if buffer is not None and buffer.size > 0 and buffer.flags.writeable:
        buffer.fill(0)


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
