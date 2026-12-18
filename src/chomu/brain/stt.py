"""Lazy-loaded offline Speech-to-Text (faster-whisper, RAM-only audio)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import gc
import logging
from pathlib import Path
import time

import numpy as np

from chomu.config import ChomuConfig
from chomu.errors import STTError


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str
    language_probability: float
    duration_seconds: float


class STTEngine(ABC):
    """Modular STT interface supporting lazy loading and explicit unloading."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the underlying STT model is currently resident in RAM."""

    @abstractmethod
    def transcribe(
        self,
        pcm_int16: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe an in-memory mono int16 audio array."""

    @abstractmethod
    def unload(self) -> None:
        """Unload model weights from memory."""


def _to_16khz_float32(pcm_int16: np.ndarray, sample_rate: int) -> np.ndarray:
    """Convert mono int16 PCM to 16kHz float32 [-1.0, 1.0] entirely in memory."""
    audio = pcm_int16.astype(np.float32) / 32768.0
    if sample_rate == 16000 or audio.size == 0:
        return audio
    target_len = max(1, int(round(audio.size * (16000.0 / sample_rate))))
    x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


class FasterWhisperSTT(STTEngine):
    """CPU-optimized lazy-loaded faster-whisper engine."""

    def __init__(
        self,
        model_size: str,
        models_dir: Path,
        compute_type: str = "int8",
        cpu_threads: int = 4,
        beam_size: int = 1,
        default_language: str | None = None,
        initial_prompt: str | None = None,
        unload_idle_seconds: int = 60,
        logger: logging.Logger | None = None,
    ) -> None:
        self.model_size = model_size
        self.models_dir = models_dir
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.beam_size = beam_size
        self.default_language = default_language
        self.initial_prompt = initial_prompt
        self.unload_idle_seconds = unload_idle_seconds
        self._logger = logger
        self._model = None
        self._last_used = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise STTError(f"faster-whisper is not installed: {exc}") from exc

        self.models_dir.mkdir(parents=True, exist_ok=True)
        try:
            if self._logger:
                self._logger.info(
                    "stt_model_loading",
                    extra={"extra_data": {"model": self.model_size, "compute_type": self.compute_type}},
                )
            self._model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                download_root=str(self.models_dir),
            )
            self._last_used = time.monotonic()
        except Exception as exc:
            self._model = None
            raise STTError(f"Failed to load Whisper model '{self.model_size}': {exc}") from exc

    def transcribe(
        self,
        pcm_int16: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        if pcm_int16.size == 0:
            raise STTError("Cannot transcribe empty audio buffer.")
        self._ensure_loaded()
        assert self._model is not None

        audio_f32 = _to_16khz_float32(pcm_int16, sample_rate)
        duration = round(audio_f32.size / 16000.0, 3)
        try:
            segments, info = self._model.transcribe(
                audio_f32,
                beam_size=self.beam_size,
                language=language if language is not None else self.default_language,
                initial_prompt=self.initial_prompt,
                vad_filter=False,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            self._last_used = time.monotonic()
            return TranscriptionResult(
                text=text,
                language=getattr(info, "language", "") or "",
                language_probability=float(getattr(info, "language_probability", 0.0) or 0.0),
                duration_seconds=duration,
            )
        except Exception as exc:
            raise STTError(f"Transcription failed: {exc}") from exc
        finally:
            audio_f32.fill(0)

    def maybe_unload_idle(self) -> bool:
        """Unload model if idle beyond configured threshold."""
        if self._model is not None and (time.monotonic() - self._last_used) >= self.unload_idle_seconds:
            self.unload()
            return True
        return False

    def unload(self) -> None:
        if self._model is not None:
            self._model = None
            gc.collect()
            if self._logger:
                self._logger.info("stt_model_unloaded", extra={"extra_data": {"model": self.model_size}})


def create_stt_engine(cfg: ChomuConfig, logger: logging.Logger | None = None) -> STTEngine:
    """Create configured lazy-loaded STT engine using active hardware profile."""
    profile = cfg.current_profile
    return FasterWhisperSTT(
        model_size=profile.stt_model,
        models_dir=cfg.models_path / cfg.stt.models_subdir,
        compute_type=cfg.stt.compute_type,
        cpu_threads=profile.cpu_threads,
        beam_size=cfg.stt.beam_size,
        default_language=cfg.stt.language,
        initial_prompt=cfg.stt.initial_prompt,
        unload_idle_seconds=profile.unload_idle_seconds,
        logger=logger,
    )
