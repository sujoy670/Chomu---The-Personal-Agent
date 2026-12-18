#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CMD="${1:-status}"

cd "$ROOT_DIR"
case "$CMD" in
  install|uninstall|status|start|stop)
    uv run chomu --service "$CMD"
    ;;
  logs)
    journalctl --user -u chomu.service -n 50 --no-pager
    ;;
  *)
    echo "Usage: $0 {install|uninstall|status|start|stop|logs}"
    exit 1
    ;;
esac
