"""Chomu CLI entrypoint (Phase 1: config, platform, and environment diagnostics)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from typing import Sequence

from chomu import __version__
from chomu.audio import (
    ContinuousListener,
    ListenerState,
    SoundDeviceStream,
    create_vad,
    create_wakeword_engine,
    wipe_audio_buffer,
)
from chomu.brain import create_agent, create_stt_engine, create_tts_engine, play_audio
from chomu.config import ProfileName, load_config
from chomu.errors import ChomuError
from chomu.platform import detect_platform
from chomu.telemetry import get_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chomu", description="Chomu Personal AI Agent")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--profile",
        choices=("low", "balanced", "performance"),
        default=None,
        help="Override active hardware performance profile.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration, paths, hardware, audio, and OS dependencies.",
    )
    parser.add_argument(
        "--listen",
        action="store_true",
        help="Start local privacy-first wake-word & continuous listening loop.",
    )
    parser.add_argument(
        "--listen-seconds",
        type=float,
        default=None,
        help="Optional duration limit (seconds) for listening tests.",
    )
    parser.add_argument(
        "--speak",
        type=str,
        default=None,
        help="Synthesize and play text using offline Piper TTS.",
    )
    parser.add_argument(
        "--voice-lang",
        choices=("en", "bn"),
        default=None,
        help="Optional language override ('en' or 'bn') for --speak.",
    )
    parser.add_argument(
        "--voice-style",
        choices=("normal", "soft"),
        default="normal",
        help="Prosody preset for --speak.",
    )
    parser.add_argument(
        "--voice-roundtrip",
        type=str,
        default=None,
        help="Offline TTS -> RAM -> faster-whisper STT verification without disk audio.",
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help="Send a single text prompt to ChomuAgent (local Ollama + dual-mode + opt-in memory).",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start interactive text chat loop with ChomuAgent.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print diagnostic output as JSON.",
    )
    return parser


def run_check(profile: ProfileName | None = None, as_json: bool = False) -> int:
    """Validate configuration, initialize runtime dirs, and run platform diagnostics."""
    cfg = load_config(profile_override=profile)
    platform_adapter = detect_platform()
    platform_adapter.ensure_runtime_dirs((cfg.data_path, cfg.logs_path, cfg.models_path))

    logger = get_logger(
        logs_dir=cfg.logs_path,
        level=cfg.logging.level,
        redact=cfg.logging.redact_secrets,
    )
    logger.info(
        "chomu_startup_check",
        extra={"extra_data": {"profile": cfg.app.active_profile, "platform": platform_adapter.name}},
    )

    report = platform_adapter.collect_system_report()
    summary = {
        "app": cfg.app.name,
        "version": __version__,
        "project_root": str(cfg.project_root),
        "active_profile": cfg.app.active_profile,
        "profile_limits": cfg.current_profile.model_dump(),
        "llm_local_only": cfg.llm.local_only,
        "pin_enabled_for_sensitive": cfg.security.pin.enabled_for_sensitive,
        "cloud_api_key_configured": cfg.get_cloud_api_key() is not None,
        "system": asdict(report),
    }

    if as_json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(f"{cfg.app.name} v{__version__} ({report.distro})")
        print(f"Root:    {cfg.project_root}")
        print(
            f"Profile: {cfg.app.active_profile} "
            f"(max_ram={cfg.current_profile.max_ram_mb}MB, "
            f"threads={cfg.current_profile.cpu_threads}, "
            f"llm={cfg.current_profile.llm_model})"
        )
        print(
            f"System:  {report.cpu_logical_cores} threads | "
            f"RAM {report.ram_available_gb}/{report.ram_total_gb} GiB free"
        )
        print(
            f"Audio:   {report.audio_backend} | "
            f"mic={'ok' if report.audio_input_available else 'missing'} | "
            f"speaker={'ok' if report.audio_output_available else 'missing'}"
        )
        deps_str = ", ".join(f"{k}={'ok' if v else 'missing'}" for k, v in report.dependencies.items())
        print(f"Deps:    {deps_str}")
        if report.warnings:
            for warn in report.warnings:
                print(f"Warning: {warn}")

    logger.info("chomu_shutdown_check")
    return 0


def run_listener(profile: ProfileName | None = None, listen_seconds: float | None = None) -> int:
    """Run continuous local wake-word listening loop (Phase 2)."""
    cfg = load_config(profile_override=profile)
    platform_adapter = detect_platform()
    platform_adapter.ensure_runtime_dirs((cfg.data_path, cfg.logs_path, cfg.models_path))
    logger = get_logger(
        logs_dir=cfg.logs_path,
        level=cfg.logging.level,
        redact=cfg.logging.redact_secrets,
    )
    wakeword = create_wakeword_engine(cfg, logger=logger)
    silero_path = cfg.models_path / cfg.wakeword.models_subdir / "silero_vad.onnx"
    vad = create_vad(
        silero_model_path=silero_path,
        vad_threshold=cfg.audio.vad_threshold,
        energy_threshold=cfg.audio.energy_vad_threshold,
        logger=logger,
    )

    def _on_state(state: ListenerState) -> None:
        print(f"[chomu:audio] state={state.value}", flush=True)

    def _on_utterance(utt) -> None:
        duration = utt.audio.size / max(utt.sample_rate, 1)
        print(
            f"[chomu:wake] keyword={utt.wake_hit.keyword} score={utt.wake_hit.score:.2f} "
            f"captured={duration:.2f}s auth={utt.authenticated}",
            flush=True,
        )

    listener = ContinuousListener(
        stream_factory=lambda: SoundDeviceStream(
            sample_rate=cfg.audio.sample_rate,
            frame_samples=cfg.audio.frame_samples,
        ),
        wakeword=wakeword,
        vad=vad,
        sample_rate=cfg.audio.sample_rate,
        frame_samples=cfg.audio.frame_samples,
        pre_roll_ms=cfg.audio.pre_roll_ms,
        silence_timeout_ms=cfg.audio.silence_timeout_ms,
        max_utterance_seconds=cfg.audio.max_utterance_seconds,
        max_retries=cfg.audio.max_retries,
        retry_backoff_seconds=cfg.audio.retry_backoff_seconds,
        logger=logger,
        on_state_change=_on_state,
        on_utterance=_on_utterance,
    )
    try:
        return listener.run(max_seconds=listen_seconds)
    except KeyboardInterrupt:
        listener.stop()
        return 0
    finally:
        wakeword.close()


def run_speak(
    text: str,
    profile: ProfileName | None = None,
    language: str | None = None,
    style: str = "normal",
) -> int:
    """Synthesize and play speech via modular offline TTS, then unload and wipe RAM."""
    cfg = load_config(profile_override=profile)
    platform_adapter = detect_platform()
    platform_adapter.ensure_runtime_dirs((cfg.data_path, cfg.logs_path, cfg.models_path))
    logger = get_logger(
        logs_dir=cfg.logs_path,
        level=cfg.logging.level,
        redact=cfg.logging.redact_secrets,
    )
    tts = create_tts_engine(cfg, logger=logger)
    try:
        synth = tts.synthesize(text=text, language=language, style=style)
        print(f"[chomu:tts] voice={synth.voice_id} lang={synth.language} rate={synth.sample_rate}Hz")
        play_audio(synth, wipe_after=True)
        return 0
    finally:
        tts.unload()


def run_voice_roundtrip(text: str, profile: ProfileName | None = None, language: str | None = None) -> int:
    """Verify offline TTS -> RAM -> STT pipeline end-to-end with zero temp audio files."""
    cfg = load_config(profile_override=profile)
    platform_adapter = detect_platform()
    platform_adapter.ensure_runtime_dirs((cfg.data_path, cfg.logs_path, cfg.models_path))
    logger = get_logger(
        logs_dir=cfg.logs_path,
        level=cfg.logging.level,
        redact=cfg.logging.redact_secrets,
    )
    tts = create_tts_engine(cfg, logger=logger)
    stt = create_stt_engine(cfg, logger=logger)
    synth = None
    try:
        synth = tts.synthesize(text=text, language=language, style=cfg.tts.default_style)
        tts.unload()  # Unload TTS before loading STT to respect 8GB RAM budget.
        result = stt.transcribe(synth.audio, sample_rate=synth.sample_rate, language=language)
        print(
            f"[chomu:roundtrip] voice={synth.voice_id} -> stt_lang={result.language} "
            f"prob={result.language_probability:.2f} text={result.text!r}"
        )
        return 0
    finally:
        if synth is not None:
            wipe_audio_buffer(synth.audio)
        tts.unload()
        stt.unload()


def run_ask(text: str, profile: ProfileName | None = None) -> int:
    """Process one text turn via ChomuAgent and unload model cleanly."""
    cfg = load_config(profile_override=profile)
    platform_adapter = detect_platform()
    platform_adapter.ensure_runtime_dirs((cfg.data_path, cfg.logs_path, cfg.models_path))
    logger = get_logger(
        logs_dir=cfg.logs_path,
        level=cfg.logging.level,
        redact=cfg.logging.redact_secrets,
    )
    agent = create_agent(cfg, logger=logger)
    try:
        reply = agent.handle_turn(text)
        print(f"[{reply.mode.value} | {reply.backend}:{reply.model}] {reply.text}")
        return 0
    finally:
        agent.shutdown()


def run_chat(profile: ProfileName | None = None) -> int:
    """Interactive text chat loop (Phase 4)."""
    cfg = load_config(profile_override=profile)
    platform_adapter = detect_platform()
    platform_adapter.ensure_runtime_dirs((cfg.data_path, cfg.logs_path, cfg.models_path))
    logger = get_logger(
        logs_dir=cfg.logs_path,
        level=cfg.logging.level,
        redact=cfg.logging.redact_secrets,
    )
    agent = create_agent(cfg, logger=logger)
    print(f"{cfg.app.name} text chat ready (type 'exit' or Ctrl+C to quit).")
    try:
        while True:
            try:
                user_text = input("You> ").strip()
            except EOFError:
                break
            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit"}:
                break
            try:
                reply = agent.handle_turn(user_text)
                print(f"Chomu [{reply.mode.value}]> {reply.text}")
            except ChomuError as exc:
                print(f"Chomu [error]> {exc}", file=sys.stderr)
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        agent.shutdown()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.listen:
            return run_listener(profile=args.profile, listen_seconds=args.listen_seconds)
        if args.speak is not None:
            return run_speak(
                text=args.speak,
                profile=args.profile,
                language=args.voice_lang,
                style=args.voice_style,
            )
        if args.voice_roundtrip is not None:
            return run_voice_roundtrip(
                text=args.voice_roundtrip,
                profile=args.profile,
                language=args.voice_lang,
            )
        if args.ask is not None:
            return run_ask(text=args.ask, profile=args.profile)
        if args.chat:
            return run_chat(profile=args.profile)
        return run_check(profile=args.profile, as_json=args.json)
    except ChomuError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
