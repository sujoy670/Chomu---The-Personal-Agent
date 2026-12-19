"""Fail-closed speaker verification using local neural speaker embeddings."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import gc
import json
import logging
import os
from pathlib import Path
from typing import Sequence
import urllib.request

import numpy as np

from chomu.audio.capture import extract_speech_frames, wipe_audio_buffer
from chomu.audio.vad import VADDetector, create_vad
from chomu.config import ChomuConfig
from chomu.errors import AuthenticationError, DependencyError
from chomu.security.spoofing import check_audio_liveness


@dataclass(frozen=True)
class VoiceProfile:
    """Stored owner speaker embedding (never contains raw audio recordings)."""

    centroid: list[float]
    threshold: float
    sample_count: int
    created_at: str
    calibration_stats: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class AuthResult:
    authenticated: bool
    score: float
    threshold_used: float
    reason: str
    uncertain: bool = False
    note: str = "Speaker verification is probabilistic."


class EmbeddingBackend(ABC):
    """Modular speaker-embedding extractor interface."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the embedding model is currently resident in memory."""

    @abstractmethod
    def embed(self, pcm_int16: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Extract an L2-normalized 1-D speaker embedding vector."""

    @abstractmethod
    def unload(self) -> None:
        """Unload model from memory."""


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-9:
        raise AuthenticationError("Computed degenerate zero-norm speaker embedding.")
    return arr / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(_l2_normalize(a), _l2_normalize(b)))


class SherpaOnnxEmbeddingBackend(EmbeddingBackend):
    """Lightweight ONNX speaker embedding extractor (CPU, zero PyTorch/CUDA)."""

    def __init__(
        self,
        models_dir: Path,
        model_name: str,
        model_url: str,
        auto_download: bool = True,
        num_threads: int = 1,
        logger: logging.Logger | None = None,
    ) -> None:
        self.models_dir = models_dir
        self.model_name = model_name
        self.model_url = model_url
        self.auto_download = auto_download
        self.num_threads = num_threads
        self._logger = logger
        self._extractor = None

    @property
    def is_loaded(self) -> bool:
        return self._extractor is not None

    def _ensure_loaded(self) -> None:
        if self._extractor is not None:
            return
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise DependencyError(f"sherpa-onnx is not installed: {exc}") from exc

        self.models_dir.mkdir(parents=True, exist_ok=True)
        model_path = self.models_dir / self.model_name
        if not model_path.exists() and self.auto_download:
            if self._logger:
                self._logger.info("speaker_model_downloading", extra={"extra_data": {"model": self.model_name}})
            tmp_path = model_path.with_suffix(".onnx.tmp")
            try:
                urllib.request.urlretrieve(self.model_url, tmp_path)
                tmp_path.replace(model_path)
            except Exception as exc:
                tmp_path.unlink(missing_ok=True)
                raise DependencyError(f"Failed to download speaker model '{self.model_name}': {exc}") from exc

        if not model_path.exists():
            raise DependencyError(f"Speaker embedding model missing: {model_path}")

        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model_path),
            num_threads=self.num_threads,
            debug=False,
            provider="cpu",
        )
        if not cfg.validate():
            raise DependencyError(f"Invalid speaker embedding model config: {model_path}")
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

    def embed(self, pcm_int16: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        self._ensure_loaded()
        assert self._extractor is not None
        samples = (pcm_int16.astype(np.float32) / 32768.0).reshape(-1)
        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate, samples)
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            raise AuthenticationError("Audio sample too short to compute speaker embedding.")
        embedding = self._extractor.compute(stream)
        return _l2_normalize(np.asarray(embedding, dtype=np.float32))

    def unload(self) -> None:
        if self._extractor is not None:
            self._extractor = None
            gc.collect()


class SpeakerVerifier:
    """Fail-closed owner voiceprint enrollment, calibration, and verification."""

    def __init__(
        self,
        profile_path: Path,
        backend: EmbeddingBackend,
        default_threshold: float = 0.65,
        uncertain_margin: float = 0.05,
        min_enrollment_samples: int = 3,
        min_enrollment_consistency: float = 0.50,
        min_audio_seconds: float = 1.0,
        spoofing_checks_enabled: bool = True,
        vad: VADDetector | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.profile_path = profile_path
        self.backend = backend
        self.default_threshold = default_threshold
        self.uncertain_margin = uncertain_margin
        self.min_enrollment_samples = min_enrollment_samples
        self.min_enrollment_consistency = min_enrollment_consistency
        self.min_audio_seconds = min_audio_seconds
        self.spoofing_checks_enabled = spoofing_checks_enabled
        self.vad = vad
        self._logger = logger

    def has_profile(self) -> bool:
        return self.profile_path.exists()

    def load_profile(self) -> VoiceProfile | None:
        if not self.profile_path.exists():
            return None
        try:
            data = json.loads(self.profile_path.read_text(encoding="utf-8"))
            return VoiceProfile(**data)
        except Exception as exc:
            raise AuthenticationError(f"Corrupted voice profile at {self.profile_path}: {exc}") from exc

    def _save_profile(self, profile: VoiceProfile) -> None:
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.profile_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(profile), indent=2), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self.profile_path)

    def enroll(
        self,
        samples: Sequence[np.ndarray],
        sample_rate: int = 16000,
        *,
        replace_authorized: bool = False,
    ) -> VoiceProfile:
        """Enroll owner voiceprint from multiple samples; requires authorization to overwrite."""
        if self.has_profile() and not replace_authorized:
            raise AuthenticationError("Owner authorization is required before replacing an enrolled voice profile.")
        if len(samples) < self.min_enrollment_samples:
            raise AuthenticationError(
                f"Need at least {self.min_enrollment_samples} enrollment samples; got {len(samples)}."
            )

        embeddings: list[np.ndarray] = []
        for idx, pcm in enumerate(samples):
            speech_buf: np.ndarray | None = None
            target_pcm = pcm
            try:
                if self.vad is not None and sample_rate == 16000:
                    speech_buf = extract_speech_frames(
                        pcm,
                        self.vad,
                        sample_rate=sample_rate,
                        min_speech_seconds=max(1.2, self.min_audio_seconds),
                    )
                    target_pcm = speech_buf
                if self.spoofing_checks_enabled:
                    spoof = check_audio_liveness(
                        target_pcm,
                        sample_rate=sample_rate,
                        min_audio_seconds=max(1.2, self.min_audio_seconds) if self.vad is not None else self.min_audio_seconds,
                    )
                    if not spoof.passed:
                        raise AuthenticationError(
                            f"Enrollment sample {idx + 1} failed quality/liveness check: {spoof.reason}"
                        )
                embeddings.append(self.backend.embed(target_pcm, sample_rate=sample_rate))
            finally:
                wipe_audio_buffer(speech_buf)

        # Reject inconsistent or noise-polluted enrollment clips before overwriting any profile.
        min_pairwise = min(
            cosine_similarity(embeddings[i], embeddings[j])
            for i in range(len(embeddings))
            for j in range(i + 1, len(embeddings))
        )
        if min_pairwise < self.min_enrollment_consistency:
            raise AuthenticationError(
                f"Enrollment samples are inconsistent (min similarity={min_pairwise:.3f} < "
                f"{self.min_enrollment_consistency:.2f}); re-record clearly in a quiet room."
            )

        centroid = _l2_normalize(np.mean(np.stack(embeddings, axis=0), axis=0))
        profile = VoiceProfile(
            centroid=[float(x) for x in centroid.tolist()],
            threshold=self.default_threshold,
            sample_count=len(embeddings),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._save_profile(profile)
        if self._logger:
            self._logger.info("voice_profile_enrolled", extra={"extra_data": {"samples": len(embeddings)}})
        return profile

    def calibrate_threshold(
        self,
        genuine_samples: Sequence[np.ndarray],
        impostor_samples: Sequence[np.ndarray],
        sample_rate: int = 16000,
    ) -> VoiceProfile:
        """Calibrate threshold using genuine and impostor samples against enrolled centroid."""
        profile = self.load_profile()
        if profile is None:
            raise AuthenticationError("Enroll owner voice profile before calibration.")
        if not genuine_samples or not impostor_samples:
            raise AuthenticationError("Both genuine and impostor samples are required for calibration.")

        centroid = np.asarray(profile.centroid, dtype=np.float32)
        genuine_scores = [cosine_similarity(centroid, self.backend.embed(s, sample_rate)) for s in genuine_samples]
        impostor_scores = [cosine_similarity(centroid, self.backend.embed(s, sample_rate)) for s in impostor_samples]

        min_gen = min(genuine_scores)
        max_imp = max(impostor_scores)
        mean_gen = float(np.mean(genuine_scores))
        mean_imp = float(np.mean(impostor_scores))

        midpoint = (min_gen + max_imp) / 2.0 if min_gen > max_imp else (mean_gen + mean_imp) / 2.0
        calibrated = round(max(0.55, min(0.85, float(midpoint))), 4)

        updated = VoiceProfile(
            centroid=profile.centroid,
            threshold=calibrated,
            sample_count=profile.sample_count,
            created_at=profile.created_at,
            calibration_stats={
                "min_genuine": round(min_gen, 4),
                "max_impostor": round(max_imp, 4),
                "mean_genuine": round(mean_gen, 4),
                "mean_impostor": round(mean_imp, 4),
            },
        )
        self._save_profile(updated)
        if self._logger:
            self._logger.info("voice_threshold_calibrated", extra={"extra_data": {"threshold": calibrated}})
        return updated

    def reset_profile(self, *, owner_authorized: bool = False) -> bool:
        """Delete enrolled voice profile only when owner authorization is explicitly confirmed."""
        if not owner_authorized:
            raise AuthenticationError("Owner authorization is required before resetting voice profile.")
        if not self.profile_path.exists():
            return False
        self.profile_path.unlink()
        if self._logger:
            self._logger.info("voice_profile_reset")
        return True

    def verify(self, pcm_int16: np.ndarray, sample_rate: int = 16000) -> AuthResult:
        """Fail-closed owner speaker verification (rejects unknown and uncertain results)."""
        profile = self.load_profile()
        if profile is None:
            self._log_failure("no_enrolled_profile", 0.0)
            return AuthResult(authenticated=False, score=0.0, threshold_used=self.default_threshold, reason="no_enrolled_profile")

        strict_cutoff = profile.threshold + self.uncertain_margin
        speech_buf: np.ndarray | None = None
        target_pcm = pcm_int16
        try:
            if self.vad is not None and sample_rate == 16000:
                try:
                    speech_buf = extract_speech_frames(
                        pcm_int16,
                        self.vad,
                        sample_rate=sample_rate,
                        min_speech_seconds=max(1.2, self.min_audio_seconds),
                    )
                    target_pcm = speech_buf
                except AuthenticationError:
                    self._log_failure("insufficient_speech", 0.0)
                    return AuthResult(
                        authenticated=False,
                        score=0.0,
                        threshold_used=strict_cutoff,
                        reason="insufficient_speech",
                    )

            if self.spoofing_checks_enabled:
                spoof = check_audio_liveness(
                    target_pcm,
                    sample_rate=sample_rate,
                    min_audio_seconds=max(1.2, self.min_audio_seconds) if self.vad is not None else self.min_audio_seconds,
                )
                if not spoof.passed:
                    self._log_failure(f"spoof_check:{spoof.reason}", 0.0)
                    return AuthResult(
                        authenticated=False,
                        score=0.0,
                        threshold_used=strict_cutoff,
                        reason=f"spoof_check:{spoof.reason}",
                    )

            try:
                embedding = self.backend.embed(target_pcm, sample_rate=sample_rate)
                score = cosine_similarity(np.asarray(profile.centroid, dtype=np.float32), embedding)
            except Exception as exc:
                self._log_failure(f"embedding_error:{exc}", 0.0)
                return AuthResult(
                    authenticated=False,
                    score=0.0,
                    threshold_used=strict_cutoff,
                    reason="embedding_error",
                )
        finally:
            wipe_audio_buffer(speech_buf)

        if score >= strict_cutoff:
            if self._logger:
                self._logger.info("voice_auth_succeeded", extra={"extra_data": {"score": round(score, 4)}})
            return AuthResult(authenticated=True, score=score, threshold_used=strict_cutoff, reason="verified")

        is_uncertain = score >= profile.threshold
        reason = "uncertain_speaker_rejected" if is_uncertain else "unknown_speaker_rejected"
        self._log_failure(reason, score)
        return AuthResult(
            authenticated=False,
            score=score,
            threshold_used=strict_cutoff,
            reason=reason,
            uncertain=is_uncertain,
        )

    def _log_failure(self, reason: str, score: float) -> None:
        if self._logger:
            self._logger.warning(
                "voice_auth_failed",
                extra={"extra_data": {"reason": reason, "score": round(score, 4)}},
            )


def create_speaker_verifier(cfg: ChomuConfig, logger: logging.Logger | None = None) -> SpeakerVerifier:
    """Create configured fail-closed SpeakerVerifier."""
    va = cfg.security.voice_auth
    backend = SherpaOnnxEmbeddingBackend(
        models_dir=cfg.models_path / va.models_subdir,
        model_name=va.model_name,
        model_url=va.model_url,
        auto_download=va.auto_download,
        num_threads=1,
        logger=logger,
    )
    vad = create_vad(
        silero_model_path=cfg.models_path / cfg.wakeword.models_subdir / "silero_vad.onnx",
        vad_threshold=cfg.audio.vad_threshold,
        energy_threshold=cfg.audio.energy_vad_threshold,
        logger=logger,
    )
    return SpeakerVerifier(
        profile_path=cfg.data_path / "voiceprint" / "owner_profile.json",
        backend=backend,
        default_threshold=va.default_threshold,
        uncertain_margin=va.uncertain_margin,
        min_enrollment_samples=va.min_enrollment_samples,
        min_audio_seconds=va.min_audio_seconds,
        spoofing_checks_enabled=va.spoofing_checks_enabled,
        vad=vad,
        logger=logger,
    )
