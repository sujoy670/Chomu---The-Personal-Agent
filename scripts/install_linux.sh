#!/usr/bin/env bash
set -euo pipefail

# Portable installer for Kali Linux / Debian / Ubuntu / Fedora / Arch.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SKIP_SYSTEM_DEPS="${SKIP_SYSTEM_DEPS:-0}"

for arg in "$@"; do
  case "$arg" in
    --skip-system-deps) SKIP_SYSTEM_DEPS=1 ;;
    *) echo "Unknown option: $arg"; exit 1 ;;
  esac
done

echo "[chomu] Project root: $ROOT_DIR"

if [ "$SKIP_SYSTEM_DEPS" != "1" ]; then
  if command -v apt-get >/dev/null 2>&1; then
    MISSING=()
    command -v curl >/dev/null 2>&1 || MISSING+=(curl)
    command -v ffmpeg >/dev/null 2>&1 || MISSING+=(ffmpeg)
    ldconfig -p 2>/dev/null | grep -q libportaudio || MISSING+=(libportaudio2)
    if [ "${#MISSING[@]}" -gt 0 ]; then
      echo "[chomu] Installing missing system packages: ${MISSING[*]}"
      sudo apt-get update -qq && sudo apt-get install -y --no-install-recommends "${MISSING[@]}"
    fi
  elif command -v pacman >/dev/null 2>&1; then
    echo "[chomu] Ensure ffmpeg and portaudio are installed: sudo pacman -S --needed curl ffmpeg portaudio"
  elif command -v dnf >/dev/null 2>&1; then
    echo "[chomu] Ensure ffmpeg and portaudio are installed: sudo dnf install -y curl ffmpeg portaudio"
  fi
fi

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "[chomu] Installing uv into ~/.local/bin..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

cd "$ROOT_DIR"
uv python install 3.11
uv sync --python 3.11 --frozen
uv run chomu --check

if ! command -v ollama >/dev/null 2>&1; then
  echo ""
  echo "[chomu] Optional local LLM (Ollama) is not installed yet."
  echo "        Install: curl -fsSL https://ollama.com/install.sh | sh"
  echo "        Pull model: ollama pull qwen2.5:1.5b-instruct-q4_K_M"
fi

echo ""
echo "[chomu] Installation complete. Next steps:"
echo "  1. uv run chomu --setup-pin"
echo "  2. uv run chomu --enroll-voice"
echo "  3. uv run chomu --service install && uv run chomu --service start"
