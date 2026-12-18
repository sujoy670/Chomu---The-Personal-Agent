# Chomu — Architecture & Engineering Specification

## 1. Host Baseline & Constraints
- **Target Hardware (verified on host):** Intel Core i5-8365U (4C/8T @ 1.60 GHz), ~7.6 GiB RAM (~2.4 GiB typically available under desktop load), integrated GPU, Kali Linux Rolling, PipeWire + FFmpeg.
- **Portability:** Project-root-relative paths (`pathlib`), YAML config, OS adapters (`linux` / `windows`), no hardcoded user paths, secrets only via env/OS keyring.

## 2. Final Confirmed Tech Stack & Decisions
| Layer | Choice | Decision & Justification |
|---|---|---|
| Runtime | **Python 3.11** via project-local `uv` `.venv` | System Python untouched; pinned, tested dependency versions in `pyproject.toml` + `uv.lock`. |
| Audio I/O | `sounddevice` + `numpy` + `silero-vad` (ONNX) | Cross-platform (PipeWire/Pulse/WASAPI), zero-disk RAM ring buffer, low CPU footprint. |
| Wake Word | Modular adapter (`openWakeWord` / lightweight keyword spotter in Phase 2) | Engine-agnostic interface so custom `"Chomu / চমু"` `.onnx` model training slots in cleanly later without rewriting source code. |
| Speaker Auth | `SpeechBrain` ECAPA-TDNN + anti-spoof heuristics + **PIN Gate** | Fail-closed voiceprint auth + **hashed PIN verification enabled by default** for destructive & sensitive actions (rate-limited with temporary lockout, never logged, secure enrollment/reset). Non-sensitive actions use voice confirmation. |
| STT | `faster-whisper` (`tiny`/`base` `int8` on CPU; `small` in Performance mode) | CPU-optimized CTranslate2 inference, Bengali + English support, lazy-loaded/unloaded. |
| LLM Brain | **Hybrid**: Local `Ollama` (`1.5B Q4_K_M` default) + optional Cloud fallback | Lazy-loaded; offline uses local model; if local model is unavailable, show clear error — **never** switch to cloud without explicit user permission. |
| TTS | **Offline-first modular**: `Piper TTS` default + swappable adapter | Bengali & English voices benchmarked for pronunciation. *Known limitation:* Piper's emotional/breathy expressiveness is limited on CPU; modular interface allows future expressive local or permission-gated cloud TTS adapters. |
| Memory & Audit | SQLite (`sqlite3` stdlib) + JSONL structured logs | Short-term RAM context + opt-in long-term facts + immutable action audit trail (secrets/PINs/raw audio never logged). |
| Service | `systemd --user` (Linux) / Task Scheduler (Windows) | Auto-starts after login, bounded restart backoff, independent of optional UI. |

## 3. Project Folder Structure
```text
CHOMU/
├── config/
│   ├── default.yaml            # Balanced/Low/Performance profiles, privacy, PIN & LLM policy
│   └── prompts/
│       ├── normal.yaml         # Mode 1 prompt
│       └── custom_mode.yaml    # Mode 2 user-editable persona prompt
├── docs/
│   └── PHASE_0_ARCHITECTURE.md
├── scripts/                    # Phase 7-8 OS install & service helpers
├── src/chomu/
│   ├── __init__.py
│   ├── main.py                 # CLI / daemon entrypoint & Phase 1 diagnostics
│   ├── config.py               # Pathlib + YAML + env/credential loader & validation
│   ├── errors.py               # Structured exception hierarchy
│   ├── platform/               # Cross-platform OS adapters (Linux / Windows)
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── linux.py
│   │   └── windows.py
│   └── telemetry/              # Secret-redacting structured logging & diagnostics
│       ├── __init__.py
│       └── logger.py
├── tests/
│   └── unit/
├── pyproject.toml
├── uv.lock
└── .gitignore
```
*(Phase 2–9 packages—`audio/`, `security/`, `brain/`, `tools/`—will be added phase by phase without premature implementation.)*

## 4. Dual-Mode Detection & Switching
1. **Signals:** Fast local keyword/phrase scoring (EN + BN/Banglish) + LLM mode tag with hysteresis for smooth switching and return to `NORMAL` on casual speech.
2. **Security Invariant:** Mode state *only* shapes conversational style & TTS parameters; `speaker_auth`, `permission_gate`, allowlist validation, and PIN checks are mode-agnostic and cannot be bypassed.
3. **Prompt Ownership & Safety Scope:** The local agent framework adds no hardcoded censorship/refusal wrapper; Mode 2's user-defined persona prompt lives in local `config/prompts/custom_mode.yaml`.

## 5. High-Level Runtime Pipeline (Target across Phases 2–9)
```text
[Mic (Mute-able, RAM ring buffer)]
   │
   ▼ (always-on, <5% CPU)
[Modular Wake Word] ──(no)──▶ discard RAM buffer immediately
   │ (yes: short ack)
   ▼
[VAD + Utterance Capture (RAM only)]
   ├──▶ [Speaker Auth (ECAPA-TDNN + Anti-Spoof)] ──▶ auth_state (VERIFIED / REJECTED)
   └──▶ [Lazy STT (faster-whisper)] ──▶ text
                                         │
                                         ▼
                              [Mode Router + Memory + Hybrid LLM]
                              (Local Ollama; Cloud only with permission)
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼ (chat only)                                   ▼ (tool intent)
          [Modular TTS (Piper)]                         [Permission Gate (Fail-Closed)]
                                                          ├─ Requires auth_state == VERIFIED
                                                          ├─ Allowlist + arg validation
                                                          ├─ Speak exact target + resource
                                                          ├─ Voice YES (+ Hashed PIN if sensitive)
                                                          ▼
                                                  [Platform Adapter] + [Audit Log]
```
