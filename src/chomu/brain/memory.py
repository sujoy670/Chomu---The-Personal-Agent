"""Short-term RAM context and strict opt-in SQLite long-term memory."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3

from chomu.errors import MemoryError
from chomu.telemetry import redact_text

_EXPLICIT_SAVE_PATTERNS = (
    re.compile(r"(?i)^\s*(?:please\s+)?(?:remember\s+that|remember\s+this|remember|save\s+that|save\s+this)\s*[:,\-]?\s*(.+)$"),
    re.compile(r"^\s*(?:মনে\s+রেখো|মনে\s+রাখো|মনে\s+রাখবে|সেভ\s+করো|সেভ\s+করে\s+রাখো)\s*[:,\-]?\s*(.+)$"),
    re.compile(r"(?i)^\s*(?:mone\s+rekho|mone\s+rakho|save\s+koro)\s*[:,\-]?\s*(.+)$"),
)


@dataclass(frozen=True)
class MemoryFact:
    id: int
    fact: str
    created_at: str


def extract_explicit_save_request(user_text: str) -> str | None:
    """Return fact text only when the user explicitly commands Chomu to remember/save it."""
    stripped = user_text.strip()
    for pattern in _EXPLICIT_SAVE_PATTERNS:
        match = pattern.match(stripped)
        if match:
            candidate = match.group(1).strip()
            return candidate if candidate else None
    return None


class MemoryManager:
    """Manages ephemeral RAM history and strictly opt-in SQLite long-term facts."""

    def __init__(
        self,
        db_path: Path,
        short_term_max_turns: int = 8,
        max_recall_items: int = 5,
    ) -> None:
        self.db_path = db_path
        self.max_recall_items = max_recall_items
        self._short_term: deque[dict[str, str]] = deque(maxlen=short_term_max_turns * 2)
        self._db_initialized = False

    def add_turn(self, role: str, content: str) -> None:
        """Append a short-term message in RAM only (never persisted automatically)."""
        self._short_term.append({"role": role, "content": content})

    def get_recent_messages(self) -> list[dict[str, str]]:
        return list(self._short_term)

    def clear_short_term(self) -> None:
        self._short_term.clear()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            conn = sqlite3.connect(self.db_path, timeout=5.0)
            if not self._db_initialized:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS long_term_facts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        fact TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
                self._db_initialized = True
            return conn
        except sqlite3.Error as exc:
            raise MemoryError(f"Failed to open memory database: {exc}") from exc

    def remember(self, fact: str, *, explicit_user_consent: bool = False) -> MemoryFact:
        """Save a fact to SQLite ONLY when explicit_user_consent is True."""
        if not explicit_user_consent:
            raise MemoryError("Long-term memory requires explicit user consent.")

        cleaned = redact_text(fact.strip())
        if not cleaned:
            raise MemoryError("Cannot save an empty fact.")
        if "[REDACTED]" in cleaned:
            raise MemoryError("Refusing to store secrets, tokens, or PINs in memory.")

        now = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO long_term_facts (fact, created_at) VALUES (?, ?)",
                    (cleaned, now),
                )
                conn.commit()
                fact_id = int(cur.lastrowid or 0)
            return MemoryFact(id=fact_id, fact=cleaned, created_at=now)
        except sqlite3.Error as exc:
            raise MemoryError(f"Failed to save fact: {exc}") from exc

    def recall(self, query: str, limit: int | None = None) -> list[MemoryFact]:
        """Recall only relevant opt-in facts matching query keywords."""
        if not self.db_path.exists():
            return []
        max_items = limit or self.max_recall_items
        tokens = [tok.lower() for tok in re.findall(r"[\w\u0980-\u09FF]{2,}", query)]
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT id, fact, created_at FROM long_term_facts ORDER BY id DESC LIMIT 100"
                ).fetchall()
        except sqlite3.Error as exc:
            raise MemoryError(f"Failed to query long-term memory: {exc}") from exc

        if not tokens:
            return [MemoryFact(id=r[0], fact=r[1], created_at=r[2]) for r in rows[:max_items]]

        scored: list[tuple[int, MemoryFact]] = []
        for row_id, fact_text, created_at in rows:
            lower = fact_text.lower()
            hits = sum(1 for tok in tokens if tok in lower)
            if hits > 0:
                scored.append((hits, MemoryFact(id=row_id, fact=fact_text, created_at=created_at)))
        scored.sort(key=lambda item: (-item[0], -item[1].id))
        return [item[1] for item in scored[:max_items]]

    def list_facts(self) -> list[MemoryFact]:
        if not self.db_path.exists():
            return []
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT id, fact, created_at FROM long_term_facts ORDER BY id DESC"
                ).fetchall()
            return [MemoryFact(id=r[0], fact=r[1], created_at=r[2]) for r in rows]
        except sqlite3.Error as exc:
            raise MemoryError(f"Failed to list facts: {exc}") from exc

    def forget(self, fact_id: int) -> bool:
        if not self.db_path.exists():
            return False
        try:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM long_term_facts WHERE id = ?", (fact_id,))
                conn.commit()
                return cur.rowcount > 0
        except sqlite3.Error as exc:
            raise MemoryError(f"Failed to delete fact {fact_id}: {exc}") from exc
