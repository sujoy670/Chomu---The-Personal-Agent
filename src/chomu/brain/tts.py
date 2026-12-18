"""Offline-first modular Text-to-Speech (Piper TTS default + permission-gated cloud hook)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import gc
import logging
from pathlib import Path
import re
import time

import numpy as np

from chomu.audio.capture import wipe_audio_buffer
from chomu.config import ChomuConfig
from chomu.errors import AudioDeviceError, CloudPermissionError, TTSError

_BENGALI_CHAR_RE = re.compile(r"[\u0980-\u09FF]")


@dataclass(frozen=True)
class TTSStyle:
    """Prosody controls for Piper synthesis (limited expressiveness on CPU)."""

    name: str
    length_scale: float = 1.0
    noise_scale: float = 0.667
    noise_w_scale: float = 0.8
    sentence_silence: float = 0.08


TTS_STYLES: dict[str, TTSStyle] = {
    "normal": TTSStyle(name="normal", length_scale=1.0, noise_scale=0.667, noise_w_scale=0.8, sentence_silence=0.08),
    "soft": TTSStyle(name="soft", length_scale=1.12, noise_scale=0.75, noise_w_scale=0.85, sentence_silence=0.18),
}


@dataclass
class SynthesizedAudio:
    """In-memory synthesized speech ready for playback and subsequent RAM wipe."""

    audio: np.ndarray
    sample_rate: int
    voice_id: str
    language: str


def detect_text_language(text: str) -> str:
    """Detect Bengali script vs English text for automatic Piper voice selection."""
    return "bn" if _BENGALI_CHAR_RE.search(text) else "en"


class TTSEngine(ABC):
    """Modular TTS interface allowing zero-rewrite backend swaps."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether a voice model is currently resident in RAM."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        language: str | None = None,
        style: str = "normal",
    ) -> SynthesizedAudio:
        """Synthesize text to an in-memory mono int16 array."""

    @abstractmethod
    def unload(self) -> None:
        """Unload voice model from memory."""


class PiperTTSEngine(TTSEngine):
    """Offline lazy-loaded Piper TTS engine keeping at most one voice in RAM."""

    def __init__(
        self,
        models_dir: Path,
        voices: dict[str, str],
        auto_download: bool = True,
        unload_idle_seconds: int = 60,
        logger: logging.Logger | None = None,
    ) -> None:
        self.models_dir = models_dir
        self.voices = voices
        self.auto_download = auto_download
        self.unload_idle_seconds = unload_idle_seconds
        self._logger = logger
        self._voice = None
        self._loaded_voice_id: str | None = None
        self._last_used = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._voice is not None

    def _resolve_voice_id(self, lang: str) -> str:
        if lang in self.voices:
            return self.voices[lang]
        if "en" in self.voices:
            return self.voices["en"]
        raise TTSError(f"No Piper voice configured for language '{lang}'.")

    def _ensure_voice_loaded(self, voice_id: str) -> None:
        if self._voice is not None and self._loaded_voice_id == voice_id:
            return

        # Keep RAM low on 8GB machines by unloading previous voice before loading another.
        if self._voice is not None:
            self.unload()

        try:
            from piper_tts import PiperVoice
            from piper_tts.download_voices import download_voice
        except ImportError as exc:
            raise TTSError(f"piper-tts is not installed: {exc}") from exc

        self.models_dir.mkdir(parents=True, exist_ok=True)
        model_path = self.models_dir / f"{voice_id}.onnx"
        config_path = self.models_dir / f"{voice_id}.onnx.json"

        if (not model_path.exists() or not config_path.exists()) and self.auto_download:
            try:
                if self._logger:
                    self._logger.info("tts_voice_downloading", extra={"extra_data": {"voice": voice_id}})
                voice_id = download_voice(voice_id, self.models_dir)
                model_path = self.models_dir / f"{voice_id}.onnx"
                config_path = self.models_dir / f"{voice_id}.onnx.json"
            except Exception as exc:
                raise TTSError(f"Failed to download Piper voice '{voice_id}': {exc}") from exc

        if not model_path.exists() or not config_path.exists():
            raise TTSError(f"Piper voice files missing for '{voice_id}' in {self.models_dir}")

        try:
            self._voice = PiperVoice.load(model_path=model_path, config_path=config_path, use_cuda=False)
            self._loaded_voice_id = voice_id
            self._last_used = time.monotonic()
            if self._logger:
                self._logger.info("tts_voice_loaded", extra={"extra_data": {"voice": voice_id}})
        except Exception as exc:
            self._voice = None
            self._loaded_voice_id = None
            raise TTSError(f"Failed to load Piper voice '{voice_id}': {exc}") from exc

    def synthesize(
        self,
        text: str,
        language: str | None = None,
        style: str = "normal",
    ) -> SynthesizedAudio:
        cleaned = text.strip()
        if not cleaned:
            raise TTSError("Cannot synthesize empty text.")

        lang = language or detect_text_language(cleaned)
        voice_id = self._resolve_voice_id(lang)
        self._ensure_voice_loaded(voice_id)
        assert self._voice is not None

        from piper_tts import SynthesisConfig

        preset = TTS_STYLES.get(style, TTS_STYLES["normal"])
        syn_cfg = SynthesisConfig(
            length_scale=preset.length_scale,
            noise_scale=preset.noise_scale,
            noise_w_scale=preset.noise_w_scale,
            sentence_silence=preset.sentence_silence,
        )

        try:
            chunks = list(self._voice.synthesize(cleaned, syn_config=syn_cfg))
            if not chunks:
                raise TTSError("Piper returned zero audio chunks.")
            sample_rate = chunks[0].sample_rate
            pcm = np.concatenate([chunk.audio_int16_array for chunk in chunks]).astype(np.int16)
            self._last_used = time.monotonic()
            return SynthesizedAudio(
                audio=pcm,
                sample_rate=sample_rate,
                voice_id=self._loaded_voice_id or voice_id,
                language=lang,
            )
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"Piper synthesis failed: {exc}") from exc

    def maybe_unload_idle(self) -> bool:
        if self._voice is not None and (time.monotonic() - self._last_used) >= self.unload_idle_seconds:
            self.unload()
            return True
        return False

    def unload(self) -> None:
        if self._voice is not None:
            loaded = self._loaded_voice_id
            self._voice = None
            self._loaded_voice_id = None
            gc.collect()
            if self._logger:
                self._logger.info("tts_voice_unloaded", extra={"extra_data": {"voice": loaded}})


class CloudTTSAdapter(TTSEngine):
    """Permission-gated placeholder adapter for future optional Cloud TTS."""

    def __init__(self, require_permission: bool = True, permission_granted: bool = False) -> None:
        self.require_permission = require_permission
        self.permission_granted = permission_granted

    @property
    def is_loaded(self) -> bool:
        return False

    def synthesize(
        self,
        text: str,
        language: str | None = None,
        style: str = "normal",
    ) -> SynthesizedAudio:
        if self.require_permission and not self.permission_granted:
            raise CloudPermissionError("Cloud TTS requires explicit user permission before use.")
        raise TTSError("Cloud TTS backend is not configured; use local Piper TTS.")

    def unload(self) -> None:
        pass


def play_audio(synthesized: SynthesizedAudio, wipe_after: bool = True) -> None:
    """Play synthesized audio through the default output device, then wipe RAM buffer."""
    try:
        import sounddevice as sd

        sd.play(synthesized.audio, samplerate=synthesized.sample_rate, blocking=True)
    except Exception as exc:
        raise AudioDeviceError(f"Audio playback failed: {exc}") from exc
    finally:
        if wipe_after:
            wipe_audio_buffer(synthesized.audio)


def create_tts_engine(
    cfg: ChomuConfig,
    logger: logging.Logger | None = None,
    cloud_permission_granted: bool = False,
) -> TTSEngine:
    """Create configured TTS engine; refuses cloud engine without explicit permission."""
    if cfg.tts.engine == "cloud":
        if cfg.tts.require_permission_for_cloud and not cloud_permission_granted:
            raise CloudPermissionError("Cloud TTS is disabled until explicit user permission is granted.")
        return CloudTTSAdapter(
            require_permission=cfg.tts.require_permission_for_cloud,
            permission_granted=cloud_permission_granted,
        )

    return PiperTTSEngine(
        models_dir=cfg.models_path / cfg.tts.models_subdir,
        voices=cfg.tts.voices,
        auto_download=cfg.tts.auto_download,
        unload_idle_seconds=cfg.current_profile.unload_idle_seconds,
        logger=logger,
    )
