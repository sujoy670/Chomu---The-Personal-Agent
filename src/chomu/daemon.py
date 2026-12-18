"""Headless background voice daemon with graceful shutdown and fail-closed security."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import re
import signal
import threading
from typing import Callable

import numpy as np

from chomu.audio import (
    CapturedUtterance,
    ContinuousListener,
    ListenerState,
    SoundDeviceStream,
    create_vad,
    create_wakeword_engine,
    wipe_audio_buffer,
)
from chomu.brain import AgentMode, create_agent, create_stt_engine, create_tts_engine, play_audio
from chomu.config import ChomuConfig
from chomu.errors import AuthenticationError, ChomuError
from chomu.security import ActionRisk, create_speaker_verifier
from chomu.telemetry import ResourceMonitor, apply_thread_limits
from chomu.tools import create_tool_runner, parse_tool_intent

_MUTE_CMD_RE = re.compile(r"(?i)^\s*(?:mute\s+mic(?:rophone)?|stop\s+listening|মাইক\s+মিউট(?:\s+করো)?)\s*$")


class ChomuDaemon:
    """Background voice agent runtime independent of any GUI."""

    def __init__(
        self,
        cfg: ChomuConfig,
        logger: logging.Logger | None = None,
        pin_provider: Callable[[str], str | None] | None = None,
    ) -> None:
        self.cfg = cfg
        self._logger = logger
        self._pin_provider = pin_provider
        self._stop_requested = threading.Event()
        self.protected_tools_disabled = False
        self._session_state_path = cfg.data_path / "runtime" / "session_state.json"
        self._mute_flag_path = cfg.data_path / "runtime" / "mute.flag"
        apply_thread_limits(cfg.current_profile.cpu_threads)
        self.monitor = ResourceMonitor(
            max_process_ram_mb=cfg.current_profile.max_ram_mb,
            logger=logger,
        )

        self.wakeword = create_wakeword_engine(cfg, logger=logger)
        silero_path = cfg.models_path / cfg.wakeword.models_subdir / "silero_vad.onnx"
        self.vad = create_vad(
            silero_model_path=silero_path,
            vad_threshold=cfg.audio.vad_threshold,
            energy_threshold=cfg.audio.energy_vad_threshold,
            logger=logger,
        )
        self.verifier = create_speaker_verifier(cfg, logger=logger)
        self.stt = create_stt_engine(cfg, logger=logger)
        self.tts = create_tts_engine(cfg, logger=logger)
        self.agent = create_agent(cfg, logger=logger)
        self.tool_runner = create_tool_runner(cfg, logger=logger)

        self.listener = ContinuousListener(
            stream_factory=lambda: SoundDeviceStream(
                sample_rate=cfg.audio.sample_rate,
                frame_samples=cfg.audio.frame_samples,
            ),
            wakeword=self.wakeword,
            vad=self.vad,
            sample_rate=cfg.audio.sample_rate,
            frame_samples=cfg.audio.frame_samples,
            pre_roll_ms=cfg.audio.pre_roll_ms,
            silence_timeout_ms=cfg.audio.silence_timeout_ms,
            max_utterance_seconds=cfg.audio.max_utterance_seconds,
            max_retries=cfg.audio.max_retries,
            retry_backoff_seconds=cfg.audio.retry_backoff_seconds,
            logger=logger,
            on_state_change=self._record_session_state,
            on_wake=self._acknowledge_wake,
            on_utterance=self._handle_utterance,
            external_mute_check=self._is_mute_flag_set,
        )

    def _is_mute_flag_set(self) -> bool:
        return self._mute_flag_path.exists()

    def _acknowledge_wake(self, _hit) -> None:
        """Short low-latency audio chime varying by recent conversational mode."""
        try:
            import sounddevice as sd

            sr = 16000
            t = np.linspace(0.0, 0.12, int(sr * 0.12), endpoint=False, dtype=np.float32)
            env = np.sin(np.pi * t / 0.12)
            if self.agent.router.current_mode == AgentMode.CUSTOM_MODE:
                tone = (0.12 * env * (np.sin(2 * np.pi * 392 * t) + 0.5 * np.sin(2 * np.pi * 494 * t)))
            else:
                tone = 0.15 * env * np.sin(2 * np.pi * 587.3 * t)
            sd.play(tone.astype(np.float32), samplerate=sr, blocking=True)
        except Exception:
            pass

    def _record_session_state(self, state: ListenerState) -> None:
        """Persist non-sensitive session indicator (idle/listening/muted/capturing)."""
        try:
            self._session_state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "state": state.value,
                "protected_tools_disabled": self.protected_tools_disabled,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            self._session_state_path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            pass

    def _speak_safe(self, text: str, style: str = "normal") -> None:
        try:
            synth = self.tts.synthesize(text, style=style)
            self.tts.unload()
            play_audio(synth, wipe_after=True)
        except ChomuError as exc:
            if self._logger:
                self._logger.error("daemon_tts_error", extra={"extra_data": {"error": str(exc)}})

    def _capture_confirmation_clip(self, seconds: float = 2.5) -> np.ndarray:
        stream = SoundDeviceStream(
            sample_rate=self.cfg.audio.sample_rate,
            frame_samples=self.cfg.audio.frame_samples,
        )
        total = max(1, int((seconds * self.cfg.audio.sample_rate) / self.cfg.audio.frame_samples))
        frames: list[np.ndarray] = []
        stream.open()
        try:
            for _ in range(total):
                if self._stop_requested.is_set():
                    break
                frames.append(stream.read_frame().copy())
            return np.concatenate(frames) if frames else np.empty(0, dtype=np.int16)
        finally:
            for frame in frames:
                wipe_audio_buffer(frame)
            stream.close()

    def _handle_utterance(self, utt: CapturedUtterance) -> None:
        try:
            try:
                auth = self.verifier.verify(utt.audio, sample_rate=utt.sample_rate)
            except Exception as sec_exc:
                # Security-critical component failure -> disable protected actions (fail-closed).
                self.protected_tools_disabled = True
                if self._logger:
                    self._logger.error(
                        "security_component_failed_tools_disabled",
                        extra={"extra_data": {"error": str(sec_exc)}},
                    )
                auth = None
            finally:
                self.verifier.backend.unload()

            transcript = self.stt.transcribe(utt.audio, sample_rate=utt.sample_rate)
            self.stt.unload()
            user_text = transcript.text.strip()
            if not user_text:
                return

            if _MUTE_CMD_RE.match(user_text):
                self._mute_flag_path.parent.mkdir(parents=True, exist_ok=True)
                self._mute_flag_path.write_text("muted", encoding="utf-8")
                self.listener.mute()
                self._speak_safe("Microphone muted.")
                return

            intent = parse_tool_intent(user_text)
            if intent is not None:
                self._execute_tool_intent(intent, auth=auth, user_text=user_text)
                return

            reply = self.agent.handle_turn(user_text)
            llm_intent = parse_tool_intent(reply.text)
            if llm_intent is not None:
                self._execute_tool_intent(llm_intent, auth=auth, user_text=user_text)
                return
            self._speak_safe(reply.text, style=reply.tts_style)
        except ChomuError as exc:
            if self._logger:
                self._logger.error("daemon_turn_error", extra={"extra_data": {"error": str(exc)}})
            self._speak_safe(str(exc))
        except Exception as exc:
            # Unexpected crash containment: disable protected actions and keep daemon recoverable.
            self.protected_tools_disabled = True
            if self._logger:
                self._logger.exception("daemon_unexpected_error", extra={"extra_data": {"error": str(exc)}})
        finally:
            self.monitor.enforce_budget(
                unload_callbacks=(self.stt.unload, self.tts.unload, self.verifier.backend.unload),
            )

    def _execute_tool_intent(self, intent, *, auth, user_text: str) -> None:
        if self.protected_tools_disabled or auth is None or not auth.authenticated:
            self._speak_safe("Voice authentication unavailable or failed. System action cancelled.")
            return

        pending = self.tool_runner.request(intent, mode=self.agent.router.current_mode)
        self._speak_safe(pending.prompt_text, style=self.agent.router.route(user_text).tts_style)

        conf_clip = self._capture_confirmation_clip()
        try:
            conf_auth = self.verifier.verify(conf_clip, sample_rate=self.cfg.audio.sample_rate)
            self.verifier.backend.unload()
            if not conf_auth.authenticated:
                self._speak_safe("Voice confirmation failed. Action cancelled.")
                return
            conf_text = self.stt.transcribe(conf_clip, sample_rate=self.cfg.audio.sample_rate).text
            self.stt.unload()
        finally:
            wipe_audio_buffer(conf_clip)

        pin_val: str | None = None
        if (
            self.cfg.security.pin.enabled_for_sensitive
            and pending.risk in {ActionRisk.SENSITIVE, ActionRisk.DESTRUCTIVE}
        ):
            if self._pin_provider is None:
                self._speak_safe("PIN verification is required in an interactive session.")
                return
            pin_val = self._pin_provider(pending.action_id)

        res = self.tool_runner.confirm_and_run(
            pending,
            response_text=conf_text,
            owner_voice_verified=True,
            pin=pin_val,
            mode=self.agent.router.current_mode,
        )
        self._speak_safe(res.confirmation_message)

    def request_shutdown(self) -> None:
        self._stop_requested.set()
        self.listener.stop()

    def _cleanup(self) -> None:
        self.wakeword.close()
        self.agent.shutdown()
        self.stt.unload()
        self.tts.unload()
        self.verifier.backend.unload()
        if self._logger:
            self._logger.info("chomu_daemon_stopped")

    def run(self, max_seconds: float | None = None) -> int:
        """Start daemon loop with SIGTERM/SIGINT graceful shutdown support."""
        if self._logger:
            self._logger.info("chomu_daemon_started", extra={"extra_data": {"profile": self.cfg.app.active_profile}})

        prev_sigterm = None
        prev_sigint = None
        if threading.current_thread() is threading.main_thread():
            def _on_signal(_signum, _frame) -> None:
                self.request_shutdown()

            prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
            prev_sigint = signal.signal(signal.SIGINT, _on_signal)

        try:
            return self.listener.run(max_seconds=max_seconds)
        finally:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            self._cleanup()
