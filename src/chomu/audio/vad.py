"""Voice Activity Detection (VAD) adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from pathlib import Path

import numpy as np


class VADDetector(ABC):
    """Modular VAD interface returning (is_speech, confidence_score)."""

    @abstractmethod
    def is_speech(self, pcm_int16: np.ndarray) -> tuple[bool, float]:
        """Classify a 16kHz mono int16 audio frame as speech or silence."""

    def reset(self) -> None:
        """Reset internal state between utterances if stateful."""


class EnergyVAD(VADDetector):
    """Zero-dependency RMS energy VAD fallback."""

    def __init__(self, rms_threshold: float = 450.0) -> None:
        self.rms_threshold = rms_threshold

    def is_speech(self, pcm_int16: np.ndarray) -> tuple[bool, float]:
        if pcm_int16.size == 0:
            return False, 0.0
        rms = float(np.sqrt(np.mean(pcm_int16.astype(np.float32) ** 2)))
        score = min(1.0, rms / max(self.rms_threshold * 2.0, 1.0))
        return rms >= self.rms_threshold, score


class SileroOnnxVAD(VADDetector):
    """Lightweight ONNX Silero VAD running on CPU with 1 thread."""

    def __init__(self, model_path: Path, threshold: float = 0.45, n_threads: int = 1) -> None:
        from openwakeword.vad import VAD

        if not model_path.exists():
            raise FileNotFoundError(f"Silero VAD ONNX model not found: {model_path}")
        self._vad = VAD(model_path=str(model_path), n_threads=n_threads)
        self.threshold = threshold

    def is_speech(self, pcm_int16: np.ndarray) -> tuple[bool, float]:
        if pcm_int16.size == 0:
            return False, 0.0
        # 640 samples (40ms @ 16kHz) divides openWakeWord's 1280-sample (80ms) frame evenly.
        frame_size = 640 if pcm_int16.shape[0] % 640 == 0 else 480
        usable = (pcm_int16.shape[0] // frame_size) * frame_size
        if usable == 0:
            return False, 0.0
        score = float(self._vad.predict(pcm_int16[:usable], frame_size=frame_size))
        return score >= self.threshold, score

    def reset(self) -> None:
        self._vad.reset_states()


def create_vad(
    silero_model_path: Path,
    vad_threshold: float,
    energy_threshold: float,
    logger: logging.Logger | None = None,
) -> VADDetector:
    """Prefer Silero ONNX VAD when available; fall back gracefully to EnergyVAD."""
    if silero_model_path.exists():
        try:
            return SileroOnnxVAD(model_path=silero_model_path, threshold=vad_threshold)
        except Exception as exc:  # pragma: no cover - defensive fallback
            if logger:
                logger.warning("silero_vad_fallback", extra={"extra_data": {"reason": str(exc)}})
    elif logger:
        logger.info("vad_energy_fallback", extra={"extra_data": {"missing_model": str(silero_model_path)}})
    return EnergyVAD(rms_threshold=energy_threshold)
