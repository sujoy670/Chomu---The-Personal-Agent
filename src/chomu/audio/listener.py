"""Continuous background wake-word listener with privacy and error recovery."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import logging
import threading
import time
from typing import Callable

import numpy as np

from chomu.audio.capture import AudioStream, wipe_audio_buffer
from chomu.audio.vad import VADDetector
from chomu.audio.wakeword import WakeWordEngine, WakeWordHit
from chomu.errors import AudioDeviceError, ChomuError


class ListenerState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    MUTED = "muted"
    WAKE_DETECTED = "wake_detected"
    CAPTURING = "capturing"
    RECOVERING = "recovering"
    STOPPED = "stopped"


@dataclass
class CapturedUtterance:
    """In-memory utterance captured after wake word; cleared immediately after handling."""

    audio: np.ndarray
    sample_rate: int
    wake_hit: WakeWordHit
    authenticated: bool = False


class ContinuousListener:
    """Always-on local wake-word listener with mute control and bounded crash recovery."""

    def __init__(
        self,
        stream_factory: Callable[[], AudioStream],
        wakeword: WakeWordEngine,
        vad: VADDetector,
        sample_rate: int = 16000,
        frame_samples: int = 1280,
        pre_roll_ms: int = 480,
        silence_timeout_ms: int = 1200,
        max_utterance_seconds: int = 12,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
        logger: logging.Logger | None = None,
        on_state_change: Callable[[ListenerState], None] | None = None,
        on_wake: Callable[[WakeWordHit], None] | None = None,
        on_utterance: Callable[[CapturedUtterance], None] | None = None,
        external_mute_check: Callable[[], bool] | None = None,
    ) -> None:
        self._stream_factory = stream_factory
        self._wakeword = wakeword
        self._vad = vad
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self._logger = logger
        self._on_state_change = on_state_change
        self._on_wake = on_wake
        self._on_utterance = on_utterance
        self._external_mute_check = external_mute_check

        frame_ms = max(1, int(round((frame_samples / sample_rate) * 1000)))
        self._pre_roll_frames = max(0, pre_roll_ms // frame_ms)
        self._silence_limit_frames = max(1, silence_timeout_ms // frame_ms)
        self._max_utterance_frames = max(1, (max_utterance_seconds * 1000) // frame_ms)

        self._stop_event = threading.Event()
        self._muted = False
        self._state = ListenerState.IDLE

    @property
    def state(self) -> ListenerState:
        return self._state

    @property
    def is_muted(self) -> bool:
        return self._muted

    def _set_state(self, new_state: ListenerState) -> None:
        if new_state != self._state:
            self._state = new_state
            if self._on_state_change:
                self._on_state_change(new_state)

    def mute(self) -> None:
        self._muted = True
        self._set_state(ListenerState.MUTED)
        if self._logger:
            self._logger.info("mic_muted")

    def unmute(self) -> None:
        self._muted = False
        self._wakeword.reset()
        self._set_state(ListenerState.LISTENING)
        if self._logger:
            self._logger.info("mic_unmuted")

    def stop(self) -> None:
        self._stop_event.set()

    def _capture_utterance(self, stream: AudioStream, pre_roll: deque[np.ndarray], hit: WakeWordHit) -> None:
        """Capture command audio into RAM until silence timeout, then wipe buffers."""
        self._set_state(ListenerState.CAPTURING)
        self._vad.reset()
        frames: list[np.ndarray] = [f.copy() for f in pre_roll]
        pre_roll.clear()

        silent_frames = 0
        speech_seen = False
        captured_count = 0

        try:
            while not self._stop_event.is_set() and not self._muted and captured_count < self._max_utterance_frames:
                frame = stream.read_frame()
                frames.append(frame.copy())
                captured_count += 1
                is_speech, _ = self._vad.is_speech(frame)
                if is_speech:
                    speech_seen = True
                    silent_frames = 0
                else:
                    silent_frames += 1
                    if speech_seen and silent_frames >= self._silence_limit_frames:
                        break
                    if not speech_seen and silent_frames >= self._silence_limit_frames * 2:
                        break

            audio_array = np.concatenate(frames) if frames else np.empty(0, dtype=np.int16)
            utterance = CapturedUtterance(
                audio=audio_array,
                sample_rate=self.sample_rate,
                wake_hit=hit,
                authenticated=False,
            )
            try:
                if self._on_utterance and audio_array.size > 0:
                    self._on_utterance(utterance)
            finally:
                wipe_audio_buffer(audio_array)
        finally:
            for buf in frames:
                wipe_audio_buffer(buf)
            frames.clear()
            self._wakeword.reset()

    def run(self, max_seconds: float | None = None) -> int:
        """Run continuous listening loop with bounded exponential-backoff recovery."""
        deadline = (time.monotonic() + max_seconds) if max_seconds is not None else None
        retries = 0
        pre_roll: deque[np.ndarray] = deque(maxlen=self._pre_roll_frames)

        while not self._stop_event.is_set():
            if deadline is not None and time.monotonic() >= deadline:
                break

            stream: AudioStream | None = None
            try:
                stream = self._stream_factory()
                stream.open()
                retries = 0
                self._set_state(ListenerState.MUTED if self._muted else ListenerState.LISTENING)

                while not self._stop_event.is_set():
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    if self._external_mute_check is not None:
                        ext_muted = self._external_mute_check()
                        if ext_muted and not self._muted:
                            self.mute()
                        elif not ext_muted and self._muted:
                            self.unmute()
                    frame = stream.read_frame()
                    if self._muted:
                        pre_roll.clear()
                        wipe_audio_buffer(frame)
                        self._set_state(ListenerState.MUTED)
                        continue

                    self._set_state(ListenerState.LISTENING)
                    if self._pre_roll_frames > 0:
                        pre_roll.append(frame.copy())

                    hit = self._wakeword.process_frame(frame)
                    wipe_audio_buffer(frame)
                    if hit is not None:
                        self._set_state(ListenerState.WAKE_DETECTED)
                        if self._logger:
                            self._logger.info(
                                "wakeword_detected",
                                extra={
                                    "extra_data": {
                                        "keyword": hit.keyword,
                                        "score": round(hit.score, 3),
                                        "authenticated": hit.authenticated,
                                    }
                                },
                            )
                        if self._on_wake:
                            self._on_wake(hit)
                        self._capture_utterance(stream, pre_roll, hit)
                break
            except (AudioDeviceError, ChomuError) as exc:
                retries += 1
                if self._logger:
                    self._logger.error(
                        "audio_listener_error",
                        extra={"extra_data": {"error": str(exc), "attempt": retries, "max_retries": self.max_retries}},
                    )
                if retries > self.max_retries:
                    self._set_state(ListenerState.STOPPED)
                    return 1
                self._set_state(ListenerState.RECOVERING)
                delay = self.retry_backoff_seconds * (2 ** (retries - 1))
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    delay = min(delay, remaining)
                time.sleep(delay)
            finally:
                for buf in pre_roll:
                    wipe_audio_buffer(buf)
                pre_roll.clear()
                if stream is not None:
                    stream.close()

        self._set_state(ListenerState.STOPPED)
        return 0
