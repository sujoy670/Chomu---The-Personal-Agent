"""Local, privacy-first audio capture, VAD, and wake-word pipeline."""

from chomu.audio.capture import (
    AudioStream,
    SoundDeviceStream,
    capture_speech_clip,
    extract_speech_frames,
    wipe_audio_buffer,
)
from chomu.audio.listener import CapturedUtterance, ContinuousListener, ListenerState
from chomu.audio.vad import EnergyVAD, SileroOnnxVAD, VADDetector, create_vad
from chomu.audio.wakeword import (
    EnergyStubWakeWord,
    OpenWakeWordEngine,
    WakeWordEngine,
    WakeWordHit,
    create_wakeword_engine,
)

__all__ = [
    "AudioStream",
    "CapturedUtterance",
    "ContinuousListener",
    "EnergyStubWakeWord",
    "EnergyVAD",
    "ListenerState",
    "OpenWakeWordEngine",
    "SileroOnnxVAD",
    "SoundDeviceStream",
    "VADDetector",
    "WakeWordEngine",
    "WakeWordHit",
    "capture_speech_clip",
    "create_vad",
    "create_wakeword_engine",
    "extract_speech_frames",
    "wipe_audio_buffer",
]
