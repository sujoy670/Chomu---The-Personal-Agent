# Chomu — Personal AI Agent

Portable, privacy-first personal voice AI agent targeting Kali Linux, Linux, and Windows 10/11.

## Phase 1 Setup (Python 3.11 + `uv`)

```bash
# Install dependencies into project-local .venv using Python 3.11
uv sync --python 3.11

# Run Phase 1 environment, hardware, audio, and config diagnostics
uv run chomu --check

# Run Phase 2 local continuous wake-word listening (auto-downloads ONNX models on first run)
uv run chomu --listen --listen-seconds 5

# Run Phase 3 offline Piper TTS (English or Bengali) and TTS -> STT RAM roundtrip
uv run chomu --speak "Hello, I am Chomu."
uv run chomu --speak "আমি কি এটা করে দিব?" --voice-lang bn
uv run chomu --profile low --voice-roundtrip "System check complete"

# Run Phase 4 local LLM brain & opt-in memory chat (requires Ollama running locally)
uv run chomu --ask "Hello Chomu"
uv run chomu --chat

# Run Phase 5-6 security & voice-gated tool execution
uv run chomu --setup-pin
uv run chomu --enroll-voice
uv run chomu --verify-voice
uv run chomu --voice-tool

# Run Phase 7 background daemon & auto-start service (Linux systemd / Windows Task Scheduler)
uv run chomu --service install
uv run chomu --service start
uv run chomu --service status
uv run chomu --service stop
uv run chomu --service uninstall

# Run unit and integration tests
uv run pytest -v
```

## Wake Word Swapping (Custom "Chomu / চমু" Ready)
- Phase 2 starts with `openWakeWord` (`hey_jarvis_v0.1` ONNX) + `Silero VAD` ONNX stored locally in `models/wakeword/`.
- To switch to a custom `"Chomu / চমু"` model later, place the `.onnx` file under `models/wakeword/` and set `wakeword.custom_model_path: "models/wakeword/chomu.onnx"` in [config/default.yaml](config/default.yaml) — no source edits needed.

## TTS Voice Selection & Known Limitations
- **Voices:** English uses `en_US-amy-medium`; Bengali uses `bn_BD-google-medium` (auto-detected by script or `--voice-lang`), downloaded locally into `models/tts/`.
- **Modular Replacement:** `TTSEngine` (`src/chomu/brain/tts.py`) isolates Piper from callers; future expressive local or permission-gated cloud TTS backends can replace it via config.
- **Emotional Expression Limit:** Offline CPU synthesis via `Piper TTS` is fast and low-RAM, but its emotional, breathy, and intimate vocal range is inherently limited (prosody presets `normal` and `soft` only adjust pacing/variability).

## Configuration & Portability
- All paths in [config/default.yaml](config/default.yaml) are relative to the project root (no hardcoded user paths).
- Performance profiles: `low`, `balanced` (default), `performance` (`uv run chomu --profile low --check`).
- Secrets (such as `CHOMU_CLOUD_API_KEY`) are read only from environment variables and automatically redacted from logs.

## Current Limitations
- Speaker verification (`sherpa-onnx` neural speaker embeddings + acoustic liveness checks) is **probabilistic** and does not guarantee protection against every replay or advanced voice-cloning attack.
- System tool execution, OS auto-start services, and final hardening are scheduled for Phases 6–10.
- Local LLM requires `ollama` (not yet installed on this host).
