"""Unit tests for Phase 3 lazy STT, modular TTS, cloud permission gate, and RAM wipe."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pytest

from chomu.brain import (
    CloudTTSAdapter,
    FasterWhisperSTT,
    PiperTTSEngine,
    SynthesizedAudio,
    create_stt_engine,
    create_tts_engine,
    detect_text_language,
    play_audio,
)
from chomu.brain.stt import _to_16khz_float32
from chomu.config import load_config
from chomu.errors import CloudPermissionError, STTError, TTSError


def test_detect_text_language_english_and_bengali() -> None:
    assert detect_text_language("Hello Chomu, how are you?") == "en"
    assert detect_text_language("আমি কি এটা করে দিব?") == "bn"
    assert detect_text_language("Hello আমি চমু") == "bn"


def test_stt_lazy_loading_and_empty_audio_guard(tmp_path: Path) -> None:
    stt = FasterWhisperSTT(model_size="tiny", models_dir=tmp_path)
    assert stt.is_loaded is False

    with pytest.raises(STTError):
        stt.transcribe(np.empty(0, dtype=np.int16))
    assert stt.is_loaded is False


def test_to_16khz_float32_resamples_and_normalizes() -> None:
    samples_22k = np.full(22050, 16384, dtype=np.int16)
    out = _to_16khz_float32(samples_22k, sample_rate=22050)
    assert out.dtype == np.float32
    assert 15990 <= out.size <= 16010
    assert np.allclose(out, 0.5, atol=0.01)


def test_cloud_tts_refuses_without_explicit_permission(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    shutil.copytree(repo_root / "config", tmp_path / "config")
    cfg_file = tmp_path / "config" / "default.yaml"
    cfg_file.write_text(
        cfg_file.read_text(encoding="utf-8").replace('engine: "piper"', 'engine: "cloud"'),
        encoding="utf-8",
    )
    cfg = load_config(project_root=tmp_path)

    with pytest.raises(CloudPermissionError):
        create_tts_engine(cfg, cloud_permission_granted=False)

    adapter = CloudTTSAdapter(require_permission=True, permission_granted=False)
    with pytest.raises(CloudPermissionError):
        adapter.synthesize("hello")


def test_piper_missing_voice_without_autodownload_raises_tts_error(tmp_path: Path) -> None:
    tts = PiperTTSEngine(
        models_dir=tmp_path,
        voices={"en": "en_US-amy-medium"},
        auto_download=False,
    )
    assert tts.is_loaded is False
    with pytest.raises(TTSError):
        tts.synthesize("hello")
    with pytest.raises(TTSError):
        tts.synthesize("   ")


def test_play_audio_wipes_ram_buffer_after_playback(monkeypatch: pytest.MonkeyPatch) -> None:
    played = []
    monkeypatch.setattr("sounddevice.play", lambda arr, samplerate, blocking: played.append((arr.copy(), samplerate, blocking)))
    synth = SynthesizedAudio(
        audio=np.array([1000, -1000, 500], dtype=np.int16),
        sample_rate=22050,
        voice_id="en_US-amy-medium",
        language="en",
    )
    play_audio(synth, wipe_after=True)
    assert len(played) == 1
    assert np.all(synth.audio == 0)


def test_stt_factory_uses_active_profile_settings(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    shutil.copytree(repo_root / "config", tmp_path / "config")
    cfg = load_config(project_root=tmp_path, profile_override="low")
    stt = create_stt_engine(cfg)
    assert isinstance(stt, FasterWhisperSTT)
    assert stt.model_size == "tiny"
    assert stt.cpu_threads == 2
