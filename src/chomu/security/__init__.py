"""Chomu security modules: speaker verification, anti-spoofing, PIN auth, and permission gate."""

from chomu.security.permission_gate import PendingAction, PermissionGate, create_permission_gate, is_explicit_approval
from chomu.security.pin_auth import PinManager, create_pin_manager
from chomu.security.registry import ActionRegistry, ActionRisk, ActionSpec
from chomu.security.speaker_auth import (
    AuthResult,
    EmbeddingBackend,
    SherpaOnnxEmbeddingBackend,
    SpeakerVerifier,
    VoiceProfile,
    cosine_similarity,
    create_speaker_verifier,
)
from chomu.security.spoofing import SpoofCheckResult, check_audio_liveness

__all__ = [
    "ActionRegistry",
    "ActionRisk",
    "ActionSpec",
    "AuthResult",
    "EmbeddingBackend",
    "PendingAction",
    "PermissionGate",
    "PinManager",
    "SherpaOnnxEmbeddingBackend",
    "SpeakerVerifier",
    "SpoofCheckResult",
    "VoiceProfile",
    "check_audio_liveness",
    "cosine_similarity",
    "create_permission_gate",
    "create_pin_manager",
    "create_speaker_verifier",
    "is_explicit_approval",
]
