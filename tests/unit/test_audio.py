"""Unit tests for VAD, wake-word engines, and RAM audio buffer wiping."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pytest

from chomu.audio import (
    EnergyStubWakeWord,
    EnergyVAD,
    OpenWakeWordEngine,
    create_wakeword_engine,
    wipe_audio_buffer,
)
from chomu.config import load_config
from chomu.errors import DependencyError


def test_wipe_audio_buffer_zeroes_memory() -> None:
    buf = np.array([1200, -3400, 999, 42], dtype=np.int16)
    wipe_audio_buffer(buf)
    assert np.all(buf == 0)


def test_energy_vad_distinguishes_silence_and_speech() -> None:
    vad = EnergyVAD(rms_threshold=400.0)
    silence = np.zeros(1280, dtype=np.int16)
    speech = np.full(1280, 1500, dtype=np.int16)

    is_sp_sil, _ = vad.is_speech(silence)
    is_sp_loud, score_loud = vad.is_speech(speech)

    assert is_sp_sil is False
    assert is_sp_loud is True
    assert score_loud > 0.5


def test_wakeword_hit_is_never_authenticated_and_respects_cooldown() -> None:
    engine = EnergyStubWakeWord(rms_threshold=500.0, cooldown_seconds=5.0)
    loud = np.full(1280, 2000, dtype=np.int16)

    hit1 = engine.process_frame(loud)
    hit2 = engine.process_frame(loud)

    assert hit1 is not None
    assert hit1.authenticated is False
    assert hit2 is None


def test_openwakeword_missing_custom_model_raises_dependency_error(tmp_path: Path) -> None:
    with pytest.raises(DependencyError):
        OpenWakeWordEngine(
            models_dir=tmp_path,
            custom_model_path=tmp_path / "missing_chomu.onnx",
            auto_download=False,
        )


def test_wakeword_factory_switches_engines_via_config(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    shutil.copytree(repo_root / "config", tmp_path / "config")
    cfg_file = tmp_path / "config" / "default.yaml"
    text = cfg_file.read_text(encoding="utf-8").replace('engine: "openwakeword"', 'engine: "energy_stub"')
    cfg_file.write_text(text, encoding="utf-8")

    cfg = load_config(project_root=tmp_path)
    engine = create_wakeword_engine(cfg)
    assert isinstance(engine, EnergyStubWakeWord)
