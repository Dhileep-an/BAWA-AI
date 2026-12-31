"""SQLite conversation memory for BAWA AI.

Stores user and assistant messages locally in `data/bawa.db`.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "bawa.db"
DEFAULT_CONTEXT_LIMIT = 20


class MemoryError(Exception):
    """Raised when a local SQLite storage operation fails."""


class ConversationMemory:
    """Persistent SQLite storage for offline chat history."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()
        except (OSError, sqlite3.Error) as exc:
            raise MemoryError(f"Failed to initialize database: {exc}") from exc

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add_message(self, role: str, content: str) -> str:
        """Persist a single message and return its formatted timestamp."""
        if role not in ("user", "assistant"):
            raise MemoryError(f"Invalid message role: {role}")
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO messages (role, content, timestamp) VALUES (?, ?, ?)",
                    (role, content, timestamp),
                )
                conn.commit()
        except sqlite3.Error as exc:
            raise MemoryError(f"Failed to save message: {exc}") from exc
        return timestamp

    def get_history(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Return stored messages ordered oldest-to-newest.

        If `limit` is provided, returns the most recent `limit` messages.
        """
        try:
            with self._connect() as conn:
                if limit is None:
                    rows = conn.execute(
                        "SELECT id, role, content, timestamp FROM messages ORDER BY id ASC"
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT id, role, content, timestamp FROM (
                            SELECT id, role, content, timestamp
                            FROM messages
                            ORDER BY id DESC
                            LIMIT ?
                        ) ORDER BY id ASC
                        """,
                        (max(0, limit),),
                    ).fetchall()
        except sqlite3.Error as exc:
            raise MemoryError(f"Failed to load history: {exc}") from exc

        return [
            {
                "id": row["id"],
                "role": row["role"],
                "content": row["content"],
                "timestamp": row["timestamp"],
            }
            for row in rows
        ]

    def get_context(self, max_messages: int = DEFAULT_CONTEXT_LIMIT) -> list[dict[str, str]]:
        """Return recent messages formatted for the Ollama chat API."""
        history = self.get_history(limit=max_messages)
        return [{"role": item["role"], "content": item["content"]} for item in history]

    def clear_history(self) -> None:
        """Delete all saved messages from the local database."""
        try:
            with self._connect() as conn:
                conn.execute("DELETE FROM messages")
                conn.commit()
        except sqlite3.Error as exc:
            raise MemoryError(f"Failed to clear history: {exc}") from exc
