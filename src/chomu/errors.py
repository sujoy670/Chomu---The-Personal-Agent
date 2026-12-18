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
