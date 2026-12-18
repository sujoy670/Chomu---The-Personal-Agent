"""Modular wake-word detection engines (local-only, never grants identity auth)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging
from pathlib import Path
import time

import numpy as np

from chomu.config import ChomuConfig
from chomu.errors import DependencyError


@dataclass(frozen=True)
class WakeWordHit:
    """Wake-word trigger event; authenticated is always False until speaker auth runs."""

    keyword: str
    score: float
    timestamp: float
    authenticated: bool = False


class WakeWordEngine(ABC):
    """Engine-agnostic wake-word interface for easy custom-model replacement."""

    @abstractmethod
    def process_frame(self, pcm_int16: np.ndarray) -> WakeWordHit | None:
        """Score a single 16kHz mono int16 frame; return WakeWordHit on trigger."""

    def reset(self) -> None:
        """Reset sliding prediction buffers after a trigger or pause."""

    def close(self) -> None:
        """Release any engine resources."""


class EnergyStubWakeWord(WakeWordEngine):
    """Lightweight offline energy-trigger stub for environments/tests without ONNX models."""

    def __init__(
        self,
        keyword: str = "chomu_stub",
        rms_threshold: float = 1200.0,
        cooldown_seconds: float = 2.0,
    ) -> None:
        self.keyword = keyword
        self.rms_threshold = rms_threshold
        self.cooldown_seconds = cooldown_seconds
        self._last_trigger = 0.0

    def process_frame(self, pcm_int16: np.ndarray) -> WakeWordHit | None:
        if pcm_int16.size == 0:
            return None
        now = time.monotonic()
        if (now - self._last_trigger) < self.cooldown_seconds:
            return None
        rms = float(np.sqrt(np.mean(pcm_int16.astype(np.float32) ** 2)))
        if rms >= self.rms_threshold:
            self._last_trigger = now
            return WakeWordHit(
                keyword=self.keyword,
                score=min(1.0, rms / (self.rms_threshold * 2.0)),
                timestamp=now,
                authenticated=False,
            )
        return None


class OpenWakeWordEngine(WakeWordEngine):
    """Always-on ONNX wake-word engine (supports built-in or custom .onnx models)."""

    def __init__(
        self,
        models_dir: Path,
        model_name: str = "hey_jarvis_v0.1",
        custom_model_path: Path | None = None,
        threshold: float = 0.5,
        cooldown_seconds: float = 2.0,
        auto_download: bool = True,
    ) -> None:
        self.models_dir = models_dir
        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self._last_trigger = 0.0

        try:
            from openwakeword.model import Model
            from openwakeword.utils import download_models
        except ImportError as exc:
            raise DependencyError(f"openwakeword is not installed: {exc}") from exc

        self.models_dir.mkdir(parents=True, exist_ok=True)
        model_path = custom_model_path or (self.models_dir / f"{model_name}.onnx")
        melspec_path = self.models_dir / "melspectrogram.onnx"
        embedding_path = self.models_dir / "embedding_model.onnx"

        if auto_download and (
            not melspec_path.exists()
            or not embedding_path.exists()
            or (custom_model_path is None and not model_path.exists())
        ):
            download_models(model_names=[model_name], target_directory=str(self.models_dir))

        if not model_path.exists():
            raise DependencyError(f"Wake-word ONNX model not found: {model_path}")
        if not melspec_path.exists() or not embedding_path.exists():
            raise DependencyError(
                f"openWakeWord feature ONNX models missing in {self.models_dir}"
            )

        self._model = Model(
            wakeword_models=[str(model_path)],
            inference_framework="onnx",
            melspec_model_path=str(melspec_path),
            embedding_model_path=str(embedding_path),
            ncpu=1,
        )

    def process_frame(self, pcm_int16: np.ndarray) -> WakeWordHit | None:
        if pcm_int16.size == 0:
            return None
        now = time.monotonic()
        if (now - self._last_trigger) < self.cooldown_seconds:
            return None

        scores = self._model.predict(pcm_int16)
        best_label = ""
        best_score = 0.0
        for label, score in scores.items():
            val = float(score)
            if val > best_score:
                best_score = val
                best_label = label

        if best_score >= self.threshold:
            self._last_trigger = now
            self._model.reset()
            return WakeWordHit(
                keyword=best_label or "wakeword",
                score=best_score,
                timestamp=now,
                authenticated=False,
            )
        return None

    def reset(self) -> None:
        self._model.reset()


def create_wakeword_engine(
    cfg: ChomuConfig,
    logger: logging.Logger | None = None,
) -> WakeWordEngine:
    """Instantiate configured wake-word engine without modifying caller code."""
    models_dir = cfg.models_path / cfg.wakeword.models_subdir
    if cfg.wakeword.engine == "energy_stub":
        return EnergyStubWakeWord(cooldown_seconds=cfg.wakeword.cooldown_seconds)

    custom_path = (
        cfg.resolve_path(cfg.wakeword.custom_model_path)
        if cfg.wakeword.custom_model_path
        else None
    )
    if logger:
        logger.info(
            "wakeword_engine_init",
            extra={
                "extra_data": {
                    "engine": cfg.wakeword.engine,
                    "model_name": cfg.wakeword.model_name,
                    "custom_model": str(custom_path) if custom_path else None,
                }
            },
        )
    return OpenWakeWordEngine(
        models_dir=models_dir,
        model_name=cfg.wakeword.model_name,
        custom_model_path=custom_path,
        threshold=cfg.wakeword.threshold,
        cooldown_seconds=cfg.wakeword.cooldown_seconds,
        auto_download=cfg.wakeword.auto_download,
    )
