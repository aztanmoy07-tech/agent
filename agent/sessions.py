from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any
import uuid


@dataclass(frozen=True)
class SessionSummary:
    id: str
    title: str
    model: str
    message_count: int
    created_at: str
    updated_at: str


def _make_title(text: str, max_len: int = 52) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return "New chat"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


class SessionStore:
    """SQLite-backed persistent chat session storage."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    model TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    display_text TEXT NOT NULL,
                    tools_json TEXT NOT NULL,
                    elapsed_ms INTEGER NOT NULL DEFAULT 0,
                    raw_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
                )
                """
            )
            conn.commit()

    def create_session(self, title: str = "New chat", model: str = "") -> SessionSummary:
        session_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).isoformat()
        clean_title = _make_title(title)
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO sessions (id, title, model, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, clean_title, model, now, now),
            )
            conn.commit()
        return SessionSummary(
            id=session_id,
            title=clean_title,
            model=model,
            message_count=0,
            created_at=now,
            updated_at=now,
        )

    def ensure_session(
        self,
        session_id: str | None,
        first_prompt: str,
        model: str,
    ) -> str:
        if session_id:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT id FROM sessions WHERE id = ?",
                    (session_id,),
                ).fetchone()
                if row is not None:
                    return session_id
        summary = self.create_session(title=first_prompt, model=model)
        return summary.id

    def append_display_message(
        self,
        session_id: str,
        role: str,
        display_text: str,
        tools: list[str] | None = None,
        elapsed_ms: int = 0,
        model: str = "",
        raw_message: dict[str, Any] | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            seq_row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM session_messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            next_seq = int(seq_row[0]) if seq_row else 1

            conn.execute(
                """
                INSERT INTO session_messages
                    (session_id, seq, role, display_text, tools_json, elapsed_ms, raw_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    next_seq,
                    role,
                    display_text,
                    json.dumps(tools or []),
                    int(elapsed_ms),
                    json.dumps(raw_message or {"role": role, "content": display_text}, default=str),
                    now,
                ),
            )
            if model:
                conn.execute(
                    "UPDATE sessions SET updated_at = ?, model = ? WHERE id = ?",
                    (now, model, session_id),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE id = ?",
                    (now, session_id),
                )
            conn.commit()

    def save_llm_messages(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        model: str = "",
    ) -> None:
        """Persist raw LLM message history snapshot for CLI resume."""
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM session_messages WHERE session_id = ?", (session_id,))
            for seq, msg in enumerate(messages, start=1):
                role = str(msg.get("role", "user"))
                content = msg.get("content")
                display = content if isinstance(content, str) else json.dumps(content, default=str)
                conn.execute(
                    """
                    INSERT INTO session_messages
                        (session_id, seq, role, display_text, tools_json, elapsed_ms, raw_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        seq,
                        role,
                        display,
                        "[]",
                        0,
                        json.dumps(msg, default=str),
                        now,
                    ),
                )
            conn.execute(
                "UPDATE sessions SET updated_at = ?, model = ? WHERE id = ?",
                (now, model, session_id),
            )
            conn.commit()

    def list_sessions(self, limit: int = 40) -> list[SessionSummary]:
        bounded = max(1, min(int(limit), 200))
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT s.id, s.title, s.model, COUNT(m.id), s.created_at, s.updated_at
                FROM sessions s
                LEFT JOIN session_messages m ON m.session_id = s.id
                GROUP BY s.id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (bounded,),
            ).fetchall()
        return [
            SessionSummary(
                id=row[0],
                title=row[1],
                model=row[2],
                message_count=int(row[3]),
                created_at=row[4],
                updated_at=row[5],
            )
            for row in rows
        ]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            s_row = conn.execute(
                "SELECT id, title, model, created_at, updated_at FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if s_row is None:
                return None

            m_rows = conn.execute(
                """
                SELECT role, display_text, tools_json, elapsed_ms, raw_json, created_at
                FROM session_messages
                WHERE session_id = ?
                ORDER BY seq ASC
                """,
                (session_id,),
            ).fetchall()

        display_messages: list[dict[str, Any]] = []
        raw_messages: list[dict[str, Any]] = []
        for role, display_text, tools_json, elapsed_ms, raw_json, created_at in m_rows:
            try:
                tools = json.loads(tools_json)
            except json.JSONDecodeError:
                tools = []
            try:
                raw_msg = json.loads(raw_json)
            except json.JSONDecodeError:
                raw_msg = {"role": role, "content": display_text}
            display_messages.append(
                {
                    "role": role,
                    "text": display_text,
                    "tools": tools,
                    "elapsed_ms": elapsed_ms,
                    "created_at": created_at,
                }
            )
            raw_messages.append(raw_msg)

        return {
            "id": s_row[0],
            "title": s_row[1],
            "model": s_row[2],
            "created_at": s_row[3],
            "updated_at": s_row[4],
            "messages": display_messages,
            "raw_messages": raw_messages,
        }

    def delete_session(self, session_id: str) -> int:
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM session_messages WHERE session_id = ?", (session_id,))
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            conn.commit()
            return cur.rowcount
