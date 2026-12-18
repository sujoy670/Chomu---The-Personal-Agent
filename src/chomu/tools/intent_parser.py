"""Structured tool-intent parser for user commands and LLM tool tags."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

from chomu.errors import PermissionDeniedError

_LLM_TOOL_TAG_RE = re.compile(r"\[\[TOOL\s*:\s*(\{.*?\})\s*\]\]", re.DOTALL)
_OPEN_APP_RE = re.compile(r"(?i)^\s*(?:open|launch|start|খোলো|চালু\s*করো)\s+([a-zA-Z0-9_-]+)\s*$")
_SYS_STATUS_RE = re.compile(r"(?i)^\s*(?:system\s+status|check\s+(?:cpu|ram|system)|সিস্টেম\s+স্ট্যাটাস)\s*$")
_FILE_INFO_RE = re.compile(r"(?i)^\s*(?:file\s+info|inspect\s+file)\s+(.+?)\s*$")
_WRITE_NOTE_RE = re.compile(r"(?i)^\s*write\s+note\s+([^\s:]+)\s*:\s*(.+)\s*$")
_TRASH_NOTE_RE = re.compile(r"(?i)^\s*(?:trash|move\s+to\s+trash)\s+note\s+([^\s]+)\s*$")
_DELETE_NOTE_RE = re.compile(r"(?i)^\s*delete\s+note\s+([^\s]+)\s*$")


@dataclass(frozen=True)
class ToolIntent:
    action_id: str
    args: dict[str, Any]


def parse_tool_intent(text: str) -> ToolIntent | None:
    """Parse an allowlisted tool intent from user text or an LLM [[TOOL:{...}]] tag."""
    stripped = text.strip()
    if not stripped:
        return None

    tag = _LLM_TOOL_TAG_RE.search(stripped)
    if tag:
        try:
            payload = json.loads(tag.group(1))
        except json.JSONDecodeError as exc:
            raise PermissionDeniedError(f"Malformed LLM tool tag JSON: {exc}") from exc
        action_id = payload.get("action") or payload.get("tool")
        args = payload.get("args") or {}
        if not isinstance(action_id, str) or not isinstance(args, dict):
            raise PermissionDeniedError("LLM tool tag must contain string 'action' and dict 'args'.")
        return ToolIntent(action_id=action_id.strip(), args=args)

    if _SYS_STATUS_RE.match(stripped):
        return ToolIntent(action_id="system.status", args={})

    m_open = _OPEN_APP_RE.match(stripped)
    if m_open:
        return ToolIntent(action_id="app.open", args={"app_name": m_open.group(1).lower()})

    m_info = _FILE_INFO_RE.match(stripped)
    if m_info:
        return ToolIntent(action_id="file.read_info", args={"path": m_info.group(1)})

    m_write = _WRITE_NOTE_RE.match(stripped)
    if m_write:
        return ToolIntent(
            action_id="file.write_note",
            args={"path": m_write.group(1), "content": m_write.group(2)},
        )

    m_trash = _TRASH_NOTE_RE.match(stripped)
    if m_trash:
        return ToolIntent(action_id="file.trash_single", args={"path": m_trash.group(1)})

    m_del = _DELETE_NOTE_RE.match(stripped)
    if m_del:
        return ToolIntent(action_id="file.delete_single", args={"path": m_del.group(1)})

    return None
