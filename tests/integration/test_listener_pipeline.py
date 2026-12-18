"""Integration tests for ContinuousListener: capture, privacy wipe, mute, and recovery."""

from __future__ import annotations

import numpy as np

from chomu.audio import (
    AudioStream,
    CapturedUtterance,
    ContinuousListener,
    EnergyStubWakeWord,
    EnergyVAD,
    ListenerState,
)
from chomu.errors import AudioDeviceError


class FakeAudioStream(AudioStream):
    """Deterministic in-memory stream of 1280-sample int16 frames."""

    def __init__(self, frames: list[np.ndarray], fail_on_read_index: int | None = None) -> None:
        self._frames = frames
        self._idx = 0
        self._fail_on_read_index = fail_on_read_index
        self.closed = False

    def open(self) -> None:
        self.closed = False

    def read_frame(self) -> np.ndarray:
        if self._fail_on_read_index is not None and self._idx == self._fail_on_read_index:
            self._idx += 1
            raise AudioDeviceError("Simulated mic disconnect")
        if self._idx >= len(self._frames):
            raise AudioDeviceError("End of fake stream")
        frame = self._frames[self._idx]
        self._idx += 1
        return frame

    def close(self) -> None:
        self.closed = True


def test_listener_captures_utterance_and_wipes_buffer() -> None:
    silence = np.zeros(1280, dtype=np.int16)
    wake = np.full(1280, 2200, dtype=np.int16)
    speech = np.full(1280, 900, dtype=np.int16)

    frames = [silence, wake, speech, speech, silence, silence, silence]
    captured_sizes: list[int] = []
    captured_refs: list[np.ndarray] = []
    states: list[ListenerState] = []

    stream = FakeAudioStream(frames)
    wakeword = EnergyStubWakeWord(rms_threshold=1500.0, cooldown_seconds=10.0)
    vad = EnergyVAD(rms_threshold=450.0)

    def _on_utterance(utt: CapturedUtterance) -> None:
        assert utt.authenticated is False
        assert utt.wake_hit.authenticated is False
        captured_sizes.append(int(utt.audio.size))
        captured_refs.append(utt.audio)
        listener.stop()

    listener = ContinuousListener(
        stream_factory=lambda: stream,
        wakeword=wakeword,
        vad=vad,
        pre_roll_ms=80,
        silence_timeout_ms=160,
        max_retries=0,
        on_state_change=states.append,
        on_utterance=_on_utterance,
    )

    rc = listener.run()
    assert rc == 0
    assert len(captured_sizes) == 1
    assert captured_sizes[0] >= 1280 * 3
    # Buffer must be zeroed in RAM immediately after callback completes.
    assert np.all(captured_refs[0] == 0)
    assert ListenerState.WAKE_DETECTED in states
    assert ListenerState.CAPTURING in states
    assert listener.state == ListenerState.STOPPED


def test_listener_mute_discards_frames_without_wake_trigger() -> None:
    loud = np.full(1280, 2500, dtype=np.int16)
    stream = FakeAudioStream([loud, loud, loud])
    wakeword = EnergyStubWakeWord(rms_threshold=1000.0)
    vad = EnergyVAD(rms_threshold=450.0)
    hits: list[CapturedUtterance] = []

    listener = ContinuousListener(
        stream_factory=lambda: stream,
        wakeword=wakeword,
        vad=vad,
        max_retries=0,
        on_utterance=hits.append,
    )
    listener.mute()
    listener.run(max_seconds=0.5)

    assert listener.is_muted is True
    assert hits == []


def test_listener_bounds_retries_on_persistent_mic_failure() -> None:
    attempts = 0

    class FailingStream(AudioStream):
        def open(self) -> None:
            nonlocal attempts
            attempts += 1
            raise AudioDeviceError("Mic unavailable")

        def read_frame(self) -> np.ndarray:
            raise AudioDeviceError("Unreachable")

        def close(self) -> None:
            pass

    states: list[ListenerState] = []
    listener = ContinuousListener(
        stream_factory=FailingStream,
        wakeword=EnergyStubWakeWord(),
        vad=EnergyVAD(),
        max_retries=2,
        retry_backoff_seconds=0.01,
        on_state_change=states.append,
    )

    rc = listener.run()
    assert rc == 1
    assert attempts == 3  # 1 initial attempt + 2 retries
    assert ListenerState.RECOVERING in states
    assert listener.state == ListenerState.STOPPED
