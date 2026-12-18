"""Chomu brain modules (Phase 3: lazy STT and offline-first modular TTS)."""

from chomu.brain.stt import FasterWhisperSTT, STTEngine, TranscriptionResult, create_stt_engine
from chomu.brain.tts import (
    CloudTTSAdapter,
    PiperTTSEngine,
    SynthesizedAudio,
    TTSEngine,
    TTSStyle,
    create_tts_engine,
    detect_text_language,
    play_audio,
)

__all__ = [
    "CloudTTSAdapter",
    "FasterWhisperSTT",
    "PiperTTSEngine",
    "STTEngine",
    "SynthesizedAudio",
    "TTSEngine",
    "TTSStyle",
    "TranscriptionResult",
    "create_stt_engine",
    "create_tts_engine",
    "detect_text_language",
    "play_audio",
]
