"""Structured exception hierarchy for Chomu."""


class ChomuError(Exception):
    """Base exception for all recoverable and fatal Chomu errors."""


class ConfigError(ChomuError):
    """Raised when configuration loading or validation fails."""


class PlatformError(ChomuError):
    """Raised when an OS-specific operation fails or platform is unsupported."""


class DependencyError(ChomuError):
    """Raised when a required runtime binary or library is missing."""


class AudioDeviceError(ChomuError):
    """Raised when no usable microphone or audio output device is detected."""


class STTError(ChomuError):
    """Raised when speech-to-text initialization or transcription fails."""


class TTSError(ChomuError):
    """Raised when text-to-speech initialization or synthesis fails."""


class CloudPermissionError(ChomuError):
    """Raised when a cloud service is invoked without explicit user permission."""


class LLMUnavailableError(ChomuError):
    """Raised when the local LLM backend is unreachable or model is missing."""


class MemoryError(ChomuError):
    """Raised when long-term SQLite memory operations fail."""


class AuthenticationError(ChomuError):
    """Raised when speaker or PIN authentication fails or is unconfigured."""


class PinLockoutError(AuthenticationError):
    """Raised when too many failed PIN attempts trigger temporary lockout."""


class PermissionDeniedError(ChomuError):
    """Raised when a system action is denied, ambiguous, expired, or not allowlisted."""


class ToolExecutionError(ChomuError):
    """Raised when an allowlisted system tool fails during execution."""
