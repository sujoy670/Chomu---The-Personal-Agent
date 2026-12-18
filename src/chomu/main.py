"""Chomu CLI entrypoint (Phase 1: config, platform, and environment diagnostics)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import getpass
import json
import sys
from typing import Sequence

import numpy as np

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
from chomu.daemon import ChomuDaemon
from chomu.errors import ChomuError
from chomu.platform import detect_platform, get_service_manager
from chomu.security import create_pin_manager, create_speaker_verifier
from chomu.telemetry import ResourceMonitor, apply_thread_limits, get_logger
from chomu.tools import create_tool_runner, parse_tool_intent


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
        "--setup-pin",
        action="store_true",
        help="Configure hashed security PIN for sensitive/destructive actions.",
    )
    parser.add_argument(
        "--enroll-voice",
        action="store_true",
        help="Record multiple mic samples to enroll owner voiceprint (stores embeddings only).",
    )
    parser.add_argument(
        "--verify-voice",
        action="store_true",
        help="Record a short mic sample and verify against enrolled owner voiceprint.",
    )
    parser.add_argument(
        "--calibrate-voice",
        action="store_true",
        help="Calibrate speaker-auth threshold using genuine and impostor mic samples.",
    )
    parser.add_argument(
        "--reset-voice",
        action="store_true",
        help="Reset enrolled owner voice profile after PIN authorization.",
    )
    parser.add_argument(
        "--voice-tool",
        action="store_true",
        help="Voice-authenticated command -> permission gate -> PIN -> allowlisted system tool.",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run Chomu headless background voice agent daemon.",
    )
    parser.add_argument(
        "--service",
        choices=("install", "uninstall", "status", "start", "stop"),
        default=None,
        help="Manage OS background auto-start service (systemd --user / Windows Task Scheduler).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Benchmark lazy-load RSS memory and latency across wakeword, TTS, STT, and speaker auth.",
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


def _record_mic_clip(sample_rate: int, frame_samples: int, seconds: float = 2.5) -> np.ndarray:
    """Capture a short mono int16 clip in RAM only (caller must wipe after use)."""
    stream = SoundDeviceStream(sample_rate=sample_rate, frame_samples=frame_samples)
    total_frames = max(1, int((seconds * sample_rate) / frame_samples))
    frames: list[np.ndarray] = []
    stream.open()
    try:
        for _ in range(total_frames):
            frames.append(stream.read_frame().copy())
        return np.concatenate(frames) if frames else np.empty(0, dtype=np.int16)
    finally:
        for frame in frames:
            wipe_audio_buffer(frame)
        stream.close()


def run_setup_pin(profile: ProfileName | None = None) -> int:
    """Interactive hidden PIN enrollment (never echoes or logs PIN)."""
    cfg = load_config(profile_override=profile)
    platform_adapter = detect_platform()
    platform_adapter.ensure_runtime_dirs((cfg.data_path, cfg.logs_path, cfg.models_path))
    logger = get_logger(logs_dir=cfg.logs_path, level=cfg.logging.level, redact=cfg.logging.redact_secrets)
    pin_mgr = create_pin_manager(cfg, logger=logger)
    pin1 = getpass.getpass("Enter new PIN (min 4 chars): ")
    pin2 = getpass.getpass("Confirm new PIN: ")
    if pin1 != pin2:
        print("Error: PIN entries do not match.", file=sys.stderr)
        return 1
    if pin_mgr.is_configured():
        cur = getpass.getpass("Enter current PIN to authorize reset: ")
        pin_mgr.reset_pin(pin1, current_pin=cur)
        print("PIN reset successfully (hashed).")
    else:
        pin_mgr.setup_pin(pin1)
        print("PIN configured successfully (hashed).")
    return 0


def run_enroll_voice(profile: ProfileName | None = None) -> int:
    """Interactive owner voiceprint enrollment; raw audio buffers are wiped immediately."""
    cfg = load_config(profile_override=profile)
    platform_adapter = detect_platform()
    platform_adapter.ensure_runtime_dirs((cfg.data_path, cfg.logs_path, cfg.models_path))
    logger = get_logger(logs_dir=cfg.logs_path, level=cfg.logging.level, redact=cfg.logging.redact_secrets)
    verifier = create_speaker_verifier(cfg, logger=logger)
    replace_ok = False
    if verifier.has_profile():
        pin_mgr = create_pin_manager(cfg, logger=logger)
        pin = getpass.getpass("Existing voice profile found. Enter PIN to authorize replacement: ")
        replace_ok = pin_mgr.is_configured() and pin_mgr.verify_pin(pin)
        if not replace_ok:
            print("Error: Owner authorization failed.", file=sys.stderr)
            return 1

    count = cfg.security.voice_auth.min_enrollment_samples
    samples: list[np.ndarray] = []
    try:
        for i in range(count):
            input(f"Press Enter and speak clearly for 2.5s (sample {i + 1}/{count})...")
            samples.append(_record_mic_clip(cfg.audio.sample_rate, cfg.audio.frame_samples, seconds=2.5))
        vp = verifier.enroll(samples, sample_rate=cfg.audio.sample_rate, replace_authorized=replace_ok)
        print(f"Voice profile enrolled ({vp.sample_count} samples, threshold={vp.threshold}).")
        return 0
    finally:
        for buf in samples:
            wipe_audio_buffer(buf)
        verifier.backend.unload()


def run_verify_voice(profile: ProfileName | None = None) -> int:
    """Record one short mic sample and test fail-closed speaker verification."""
    cfg = load_config(profile_override=profile)
    platform_adapter = detect_platform()
    platform_adapter.ensure_runtime_dirs((cfg.data_path, cfg.logs_path, cfg.models_path))
    logger = get_logger(logs_dir=cfg.logs_path, level=cfg.logging.level, redact=cfg.logging.redact_secrets)
    verifier = create_speaker_verifier(cfg, logger=logger)
    input("Press Enter and speak for 2.5s to verify speaker...")
    clip = _record_mic_clip(cfg.audio.sample_rate, cfg.audio.frame_samples, seconds=2.5)
    try:
        res = verifier.verify(clip, sample_rate=cfg.audio.sample_rate)
        print(
            f"[chomu:auth] authenticated={res.authenticated} score={res.score:.3f} "
            f"cutoff={res.threshold_used:.3f} reason={res.reason}"
        )
        return 0 if res.authenticated else 1
    finally:
        wipe_audio_buffer(clip)
        verifier.backend.unload()


def run_calibrate_voice(profile: ProfileName | None = None) -> int:
    """Calibrate speaker threshold from genuine and impostor samples (wipes RAM buffers)."""
    cfg, _, logger = _init_runtime(profile=profile)
    verifier = create_speaker_verifier(cfg, logger=logger)
    genuine: list[np.ndarray] = []
    impostor: list[np.ndarray] = []
    try:
        for i in range(2):
            input(f"Press Enter and speak as OWNER for 2.5s (genuine {i + 1}/2)...")
            genuine.append(_record_mic_clip(cfg.audio.sample_rate, cfg.audio.frame_samples, seconds=2.5))
        for i in range(2):
            input(f"Press Enter and record IMPOSTOR/other voice for 2.5s (impostor {i + 1}/2)...")
            impostor.append(_record_mic_clip(cfg.audio.sample_rate, cfg.audio.frame_samples, seconds=2.5))
        updated = verifier.calibrate_threshold(genuine, impostor, sample_rate=cfg.audio.sample_rate)
        print(f"Calibrated threshold={updated.threshold} stats={updated.calibration_stats}")
        return 0
    finally:
        for buf in genuine + impostor:
            wipe_audio_buffer(buf)
        verifier.backend.unload()


def run_reset_voice(profile: ProfileName | None = None) -> int:
    """Reset owner voiceprint only after verifying PIN."""
    cfg, _, logger = _init_runtime(profile=profile)
    verifier = create_speaker_verifier(cfg, logger=logger)
    if not verifier.has_profile():
        print("No enrolled voice profile found.")
        return 0
    pin_mgr = create_pin_manager(cfg, logger=logger)
    pin = getpass.getpass("Enter PIN to authorize voice profile reset: ")
    if not pin_mgr.is_configured() or not pin_mgr.verify_pin(pin):
        print("Error: Owner PIN authorization failed.", file=sys.stderr)
        return 1
    verifier.reset_profile(owner_authorized=True)
    print("Owner voice profile reset.")
    return 0


def run_voice_tool(profile: ProfileName | None = None) -> int:
    """Capture spoken command -> verify speaker -> STT -> permission gate -> execute tool."""
    cfg = load_config(profile_override=profile)
    platform_adapter = detect_platform()
    platform_adapter.ensure_runtime_dirs((cfg.data_path, cfg.logs_path, cfg.models_path))
    logger = get_logger(logs_dir=cfg.logs_path, level=cfg.logging.level, redact=cfg.logging.redact_secrets)

    verifier = create_speaker_verifier(cfg, logger=logger)
    stt = create_stt_engine(cfg, logger=logger)
    tts = create_tts_engine(cfg, logger=logger)
    runner = create_tool_runner(cfg, logger=logger)

    input("Press Enter and speak your system command for 3.0s...")
    clip = _record_mic_clip(cfg.audio.sample_rate, cfg.audio.frame_samples, seconds=3.0)
    try:
        auth = verifier.verify(clip, sample_rate=cfg.audio.sample_rate)
        verifier.backend.unload()
        if not auth.authenticated:
            print(f"Blocked: speaker verification failed ({auth.reason}).", file=sys.stderr)
            return 1
        transcript = stt.transcribe(clip, sample_rate=cfg.audio.sample_rate)
        stt.unload()
    finally:
        wipe_audio_buffer(clip)

    intent = parse_tool_intent(transcript.text)
    if intent is None:
        print(f"No allowlisted tool matched command: {transcript.text!r}")
        return 0

    def _confirm(pending) -> str:
        synth = tts.synthesize(pending.prompt_text)
        tts.unload()
        play_audio(synth, wipe_after=True)
        input("Press Enter and speak confirmation ('yes'/'হ্যাঁ' or 'no') for 2.0s...")
        conf_clip = _record_mic_clip(cfg.audio.sample_rate, cfg.audio.frame_samples, seconds=2.0)
        try:
            conf_auth = verifier.verify(conf_clip, sample_rate=cfg.audio.sample_rate)
            verifier.backend.unload()
            if not conf_auth.authenticated:
                return ""
            res = stt.transcribe(conf_clip, sample_rate=cfg.audio.sample_rate)
            stt.unload()
            return res.text
        finally:
            wipe_audio_buffer(conf_clip)

    res = runner.run_interactive(
        intent,
        owner_voice_verified=True,
        prompt_confirmation=_confirm,
        prompt_pin=lambda p: getpass.getpass(f"Enter PIN for {p.action_id}: "),
    )
    print(f"[chomu:tool] {res.confirmation_message} -> {res.result}")
    return 0


def run_daemon(profile: ProfileName | None = None, listen_seconds: float | None = None) -> int:
    """Run headless background voice daemon."""
    cfg = load_config(profile_override=profile)
    platform_adapter = detect_platform()
    platform_adapter.ensure_runtime_dirs((cfg.data_path, cfg.logs_path, cfg.models_path))
    logger = get_logger(logs_dir=cfg.logs_path, level=cfg.logging.level, redact=cfg.logging.redact_secrets)
    daemon = ChomuDaemon(cfg, logger=logger)
    return daemon.run(max_seconds=listen_seconds)


def run_service(action: str, profile: ProfileName | None = None) -> int:
    """Install, uninstall, start, stop, or inspect OS auto-start service."""
    cfg = load_config(profile_override=profile)
    mgr = get_service_manager(project_root=cfg.project_root)
    if action == "install":
        print(mgr.install())
    elif action == "uninstall":
        print(mgr.uninstall())
    elif action == "start":
        print(mgr.start())
    elif action == "stop":
        print(mgr.stop())
    elif action == "status":
        st = mgr.status()
        print(
            f"[chomu:service] backend={st.backend} installed={st.installed} "
            f"active={st.active} detail={st.detail}"
        )
    return 0


def _init_runtime(profile: ProfileName | None = None):
    cfg = load_config(profile_override=profile)
    apply_thread_limits(cfg.current_profile.cpu_threads)
    platform_adapter = detect_platform()
    platform_adapter.ensure_runtime_dirs((cfg.data_path, cfg.logs_path, cfg.models_path))
    logger = get_logger(
        logs_dir=cfg.logs_path,
        level=cfg.logging.level,
        redact=cfg.logging.redact_secrets,
        max_bytes=cfg.logging.max_bytes,
        backup_count=cfg.logging.backup_count,
    )
    return cfg, platform_adapter, logger


def run_benchmark(profile: ProfileName | None = None) -> int:
    """Measure RAM RSS and latency for lazy-loaded local models under active profile."""
    import time

    cfg, _, logger = _init_runtime(profile=profile)
    mon = ResourceMonitor(max_process_ram_mb=cfg.current_profile.max_ram_mb, logger=logger)
    base = mon.snapshot()
    print(f"[bench] profile={cfg.app.active_profile} budget={cfg.current_profile.max_ram_mb}MB base_rss={base.process_rss_mb}MB")

    t0 = time.perf_counter()
    ww = create_wakeword_engine(cfg, logger=logger)
    ww.process_frame(np.zeros(cfg.audio.frame_samples, dtype=np.int16))
    print(f"[bench] wakeword_rss={mon.snapshot().process_rss_mb}MB init_s={time.perf_counter()-t0:.2f}")
    ww.close()

    tts = create_tts_engine(cfg, logger=logger)
    t1 = time.perf_counter()
    synth = tts.synthesize("Benchmark ready.", language="en")
    print(f"[bench] tts_loaded_rss={mon.snapshot().process_rss_mb}MB synth_s={time.perf_counter()-t1:.2f}")
    tts.unload()

    stt = create_stt_engine(cfg, logger=logger)
    t2 = time.perf_counter()
    stt.transcribe(synth.audio, sample_rate=synth.sample_rate)
    print(f"[bench] stt_loaded_rss={mon.snapshot().process_rss_mb}MB stt_s={time.perf_counter()-t2:.2f}")
    stt.unload()
    wipe_audio_buffer(synth.audio)

    verifier = create_speaker_verifier(cfg, logger=logger)
    t3 = time.perf_counter()
    verifier.backend.embed(np.random.default_rng(0).integers(-2000, 2000, size=24000, dtype=np.int16))
    print(f"[bench] speaker_loaded_rss={mon.snapshot().process_rss_mb}MB embed_s={time.perf_counter()-t3:.2f}")
    verifier.backend.unload()

    after = mon.enforce_budget()
    print(f"[bench] post_unload_rss={after.process_rss_mb}MB sys_avail={after.system_ram_available_mb}MB")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.benchmark:
            return run_benchmark(profile=args.profile)
        if args.daemon:
            return run_daemon(profile=args.profile, listen_seconds=args.listen_seconds)
        if args.service is not None:
            return run_service(action=args.service, profile=args.profile)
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
        if args.setup_pin:
            return run_setup_pin(profile=args.profile)
        if args.enroll_voice:
            return run_enroll_voice(profile=args.profile)
        if args.verify_voice:
            return run_verify_voice(profile=args.profile)
        if args.calibrate_voice:
            return run_calibrate_voice(profile=args.profile)
        if args.reset_voice:
            return run_reset_voice(profile=args.profile)
        if args.voice_tool:
            return run_voice_tool(profile=args.profile)
        return run_check(profile=args.profile, as_json=args.json)
    except ChomuError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
