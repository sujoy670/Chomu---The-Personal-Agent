# Chomu — Personal AI Agent

Portable, privacy-first personal voice AI agent targeting Kali Linux, Linux, and Windows 10/11.

## Phase 1 Setup (Python 3.11 + `uv`)

```bash
# Install dependencies into project-local .venv using Python 3.11
uv sync --python 3.11

# Run Phase 1 environment, hardware, audio, and config diagnostics
uv run chomu --check

# Run unit tests
uv run pytest -v
```

## Configuration & Portability
- All paths in [config/default.yaml](config/default.yaml) are relative to the project root (no hardcoded user paths).
- Performance profiles: `low`, `balanced` (default), `performance` (`uv run chomu --profile low --check`).
- Secrets (such as `CHOMU_CLOUD_API_KEY`) are read only from environment variables and automatically redacted from logs.

## Current Limitations (Phase 1)
- Wake word, speaker verification (ECAPA-TDNN), STT, TTS, LLM brain, permission gate, and background services are scheduled for Phases 2–10.
- Default offline TTS (`Piper TTS` in Phase 3) has limited emotional/breathy expressiveness on CPU; a modular TTS adapter will allow future expressive or permission-gated cloud alternatives.
- Local LLM requires `ollama` (not yet installed on this host).
