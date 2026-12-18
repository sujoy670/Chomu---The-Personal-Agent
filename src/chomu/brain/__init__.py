"""Chomu brain modules (Phase 3-4: STT, TTS, dual-mode router, memory, and hybrid LLM)."""

from chomu.brain.agent import AgentReply, ChomuAgent, create_agent
from chomu.brain.llm import (
    CloudLLMBackend,
    HybridLLM,
    LLMBackend,
    LLMResponse,
    OllamaBackend,
    create_llm,
)
from chomu.brain.memory import MemoryFact, MemoryManager, extract_explicit_save_request
from chomu.brain.mode_router import AgentMode, ModeDecision, ModeRouter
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
    "AgentMode",
    "AgentReply",
    "ChomuAgent",
    "CloudLLMBackend",
    "CloudTTSAdapter",
    "FasterWhisperSTT",
    "HybridLLM",
    "LLMBackend",
    "LLMResponse",
    "MemoryFact",
    "MemoryManager",
    "ModeDecision",
    "ModeRouter",
    "OllamaBackend",
    "PiperTTSEngine",
    "STTEngine",
    "SynthesizedAudio",
    "TTSEngine",
    "TTSStyle",
    "TranscriptionResult",
    "create_agent",
    "create_llm",
    "create_stt_engine",
    "create_tts_engine",
    "detect_text_language",
    "extract_explicit_save_request",
    "play_audio",
]
