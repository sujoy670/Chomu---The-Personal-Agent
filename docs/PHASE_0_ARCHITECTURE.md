# Chomu — Phase 0: Architecture & Engineering Plan

## 1. Host Baseline & Constraints
- **Target Hardware (verified on host):** Intel Core i5-8365U (4C/8T @ 1.60 GHz), ~7.6 GiB RAM (~2.4 GiB typically available under desktop load), integrated GPU, Kali Linux Rolling, PipeWire + FFmpeg, Python 3.13.11.
- **Portability:** Project-root-relative paths (`pathlib`), YAML config, OS adapters (`linux` / `windows`), no hardcoded user paths, secrets only via env/OS keyring.

## 2. Final Recommended Tech Stack
| Layer | Choice | Why (i5-8365U / 8GB RAM + Offline First) |
|---|---|---|
| Runtime | Python 3.11–3.12 venv (via `uv` or `pyenv`/`venv`, verify 3.13 wheels in Phase 1) | ML audio packages (`speechbrain`, `openwakeword`, `faster-whisper`) have widest wheel support on 3.11/3.12. |
| Audio I/O | `sounddevice` + `numpy` + `silero-vad` (ONNX) | Cross-platform (PipeWire/Pulse/WASAPI), zero-disk RAM ring buffer, tiny CPU footprint. |
| Wake Word | `openWakeWord` (ONNX) + custom wake-word fallback | Always-on CPU < 5%. Custom `"Chomu / চমু"` `.onnx` trained offline, with optional `faster-whisper` tiny confirmation fallback. |
| Speaker Auth | `SpeechBrain` ECAPA-TDNN (or exported ONNX embedding) + anti-spoof heuristics | Fail-closed cosine similarity against enrolled local voiceprint + anti-replay/liveness checks (energy variance, spectral/clipping checks, optional challenge phrase). |
| STT | `faster-whisper` (`tiny`/`base` `int8` on CPU; `small` in Performance mode) | Fastest CPU inference via CTranslate2, supports Bengali + English code-switching, lazy-loaded/unloaded. |
| LLM Brain | `Ollama` (`qwen2.5:1.5b` / `3b` Q4_K_M, `keep_alive=60s`) + optional OpenAI-compatible cloud | Fits in ~1.2–2.2 GB RAM on demand and auto-unloads when idle; Local-Only toggle disables cloud completely. |
| TTS | `Piper TTS` (ONNX, multi-speaker/style) + swappable adapter | Fast offline CPU synthesis (<100 MB RAM) with prosody/rate/pitch shaping; optional heavier backend in Performance profile. |
| Memory & Audit | SQLite (`sqlite3` stdlib) + JSONL structured logs | Zero external DB daemon; short-term RAM context + opt-in long-term facts + immutable action audit trail. |
| Service | `systemd --user` (Linux) / Task Scheduler (Windows) | Auto-starts after login, bounded restart backoff (prevents crash loops), runs independent of any UI. |

## 3. Project Folder Structure
```text
CHOMU/
├── config/
│   ├── default.yaml            # Balanced/Low/Performance profiles & thresholds
│   └── prompts/
│       ├── normal.yaml         # Mode 1 prompt
│       └── custom_mode.yaml    # Mode 2 user-editable persona prompt
├── docs/
│   └── PHASE_0_ARCHITECTURE.md
├── scripts/
│   ├── install_linux.sh
│   ├── install_windows.ps1
│   ├── enroll_voice.py
│   └── service_linux.sh / service_windows.ps1
├── src/chomu/
│   ├── __init__.py
│   ├── main.py                 # Daemon entrypoint & recovery supervisor
│   ├── config.py               # Pathlib + YAML + env/keyring loader
│   ├── audio/
│   │   ├── capture.py          # Mic stream, mute flag, RAM-only buffer
│   │   ├── vad.py              # Silero VAD
│   │   └── wakeword.py         # Always-on openWakeWord engine
│   ├── security/
│   │   ├── speaker_auth.py     # ECAPA-TDNN enrollment, calibration, fail-closed gate
│   │   ├── spoofing.py         # Basic replay/recording heuristics
│   │   ├── permission_gate.py  # Action binding, timeout, PIN check, audit log
│   │   └── registry.py         # Allowlisted system tools + arg validators
│   ├── brain/
│   │   ├── llm.py              # Ollama + optional Local-Only-guarded cloud adapter
│   │   ├── mode_router.py      # Dual-mode detector & prompt selector
│   │   ├── memory.py           # Short-term RAM + opt-in SQLite long-term memory
│   │   └── stt_tts.py          # Lazy-loaded faster-whisper & Piper adapters
│   ├── platform/
│   │   ├── base.py             # Abstract OS interface
│   │   ├── linux.py            # systemd, PipeWire/ALSA, xdg-open adapters
│   │   └── windows.py          # Task Scheduler, WASAPI, Windows app adapters
│   └── telemetry/
│       ├── logger.py           # Secret-redacting structured logs
│       └── monitor.py          # RAM/CPU guard & model unload triggers
├── tests/
│   ├── unit/
│   ├── integration/
│   └── security/
├── pyproject.toml
└── .gitignore
```

## 4. Dual-Mode Detection & Switching (`mode_router.py`)
1. **Signals:** Combine fast local keyword/phrase scoring (EN + BN/Banglish) + lightweight LLM intent tag (`[MODE:NORMAL]` vs `[MODE:MODE2]`) with hysteresis (avoids rapid flip-flopping on a single ambiguous word).
2. **Smooth Return:** Returning to casual/technical/task speech shifts the active mode back to `NORMAL` on the next turn without meta-commentary.
3. **Security Invariant:** Mode state *only* affects conversational style & TTS prosody parameters; `permission_gate.py`, `speaker_auth.py`, allowlist validation, and PIN checks are mode-agnostic and cannot be bypassed.
4. **Prompt Ownership & Safety Scope:** The agent framework ships with zero hardcoded refusal/moralizing middleware for local LLMs; Mode 2's explicit persona instructions live in the user-editable local `config/prompts/custom_mode.yaml` (not authored by the coding assistant).

## 5. High-Level Runtime Architecture
```text
[Mic (Mute-able, RAM ring buffer)]
   │
   ▼ (always-on, <5% CPU)
[Wake Word Engine] ──(no)──▶ discard RAM buffer immediately
   │ (yes: short chime/ack)
   ▼
[VAD + Utterance Capture (RAM only)]
   ├──▶ [Speaker Auth (ECAPA-TDNN + Anti-Spoof)] ──▶ auth_state (VERIFIED / REJECTED)
   └──▶ [Lazy STT (faster-whisper)] ──▶ text
                                         │
                                         ▼
                              [Mode Router + Memory + LLM]
                                 (Local Ollama / Opt-in Cloud)
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼ (chat only)                                   ▼ (tool intent)
          [Lazy TTS (Piper)]                            [Permission Gate (Fail-Closed)]
                                                          ├─ Requires auth_state == VERIFIED
                                                          ├─ Allowlist + arg validation
                                                          ├─ Speak exact target + resource
                                                          ├─ Explicit voice YES (+ PIN if sensitive)
                                                          ▼
                                                  [Platform Adapter] + [Audit Log]
```

## 6. Conflicts & Engineering Resolutions (Prompt 1 vs. Prompt 2)
1. **Wake word alone vs. Fail-closed auth:** Wake word only opens the utterance window; all protected actions/memory writes require verified speaker embedding (+ optional PIN for sensitive/destructive actions).
2. **Simultaneous heavy models vs. 8GB RAM (~2.4 GB free):** Replaced Coqui XTTS with Piper TTS (`<100 MB`), added lazy load + idle unload (`keep_alive`), and quantized 1.5B/3B local LLM with `Low / Balanced / Performance` profiles.
3. **Unrestricted shell vs. Allowlisted tools:** LLM never executes arbitrary shell strings; it emits structured `{action, args}` validated against `registry.py` and bound to a single timed confirmation.
4. **Explicit sexual text generation:** Assistant will not author graphic pornographic text; the `custom_mode.yaml` template lets the user supply their own local persona prompt cleanly.
