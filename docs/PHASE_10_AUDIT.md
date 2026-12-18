# Phase 10: Security Hardening, Privacy & Reliability Audit

## 1. Security Hardening Implemented
- **Input & Path Validation (`registry.py`, `system_tools.py`):** Blocks shell metacharacters, null bytes (`\x00`), URL-encoded traversal (`%2e%2e`), `..` traversal, symlinks escaping `data/notes/`, recursive deletion, and unallowlisted applications. Verified zero `shell=True` calls in `src/`.
- **Atomic State Persistence (`pin_auth.py`, `speaker_auth.py`):** PIN state (`scrypt` + random salt) and owner voiceprint embeddings write atomically via `.tmp` + `0o600` + `replace()`. Corrupted state files fail closed (`AuthenticationError`).
- **Permission Gate Invariance (`permission_gate.py`):** Enforces speaker auth, explicit yes-only confirmation, timeout, single-use nonce binding, and PIN for sensitive/destructive actions regardless of `AgentMode`.
- **Cloud Privacy Guard (`llm.py`, `tts.py`):** Refuses cloud LLM/TTS without explicit user permission, sends minimal text only, and blocks outbound Cloud LLM payloads containing unredacted tokens or PIN patterns.

## 2. Verification & Benchmarks (Kali GNU/Linux Rolling, Intel i5-8365U, 7.57 GiB RAM)
- **Full Test Suite (`uv run pytest -v`):** `58 passed in 3.12s` (unit, integration, portability, and Phase 10 penetration/spoofing/privacy tests).
- **Low Profile Benchmark:** `base_rss=54.2MB`, `wakeword_rss=189.8MB`, `tts_loaded_rss=308.2MB`, `stt_loaded_rss=380.0MB`, `speaker_loaded_rss=351.8MB` (`sys_avail=2134.1MB`).
- **Balanced Profile Benchmark:** `base_rss=54.0MB`, `wakeword_rss=190.1MB`, `tts_loaded_rss=309.4MB`, `stt_loaded_rss=497.5MB`, `speaker_loaded_rss=412.2MB` (`sys_avail=2063.3MB`).
- **Logs & Audio Privacy:** `logs/chomu.jsonl` contains zero leaked secrets/PINs; `data/` contains zero `.wav`/`.pcm`/`.raw` recordings.

## 3. Honest Residual Limitations
1. **Probabilistic Speaker Verification:** Neural embeddings (`wespeaker_en_voxceleb_CAM++.onnx`) + liveness heuristics reduce casual spoofing risk but cannot guarantee immunity to advanced replay or neural voice cloning.
2. **Offline Emotional TTS:** `Piper TTS` CPU voices (`en_US-amy-medium`, `bn_BD-google-medium`) have limited emotional/breathy range.
3. **Host Dependencies Not Verified Live:** `ollama` is not installed on this host (tested via local mock HTTP server), and Windows 10/11 scripts (`install_windows.ps1`, `service_windows.ps1`) were verified via mocked unit tests rather than a live Windows machine.
