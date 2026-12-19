from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sqlite3


VALID_SCOPES = {"project", "preferences", "lessons", "knowledge"}


@dataclass(frozen=True)
class MemoryEntry:
    id: int
    scope: str
    key: str
    content: str
    updated_at: str


class MemoryStore:
    """SQLite-backed persistent memory separated by project and scope."""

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
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scope TEXT NOT NULL,
                    key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(scope, key)
                )
                """
            )
            conn.commit()

    def save(self, key: str, content: str, scope: str = "project") -> MemoryEntry:
        clean_key = key.strip()
        clean_content = content.strip()
        clean_scope = scope.strip().casefold()
        if not clean_key or not clean_content:
            raise ValueError("Memory key and content must be non-empty.")
        if clean_scope not in VALID_SCOPES:
            raise ValueError(
                f"Invalid scope '{scope}'. Must be one of: {', '.join(sorted(VALID_SCOPES))}."
            )

        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO memories (scope, key, content, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(scope, key) DO UPDATE SET
                    content = excluded.content,
                    updated_at = excluded.updated_at
                """,
                (clean_scope, clean_key, clean_content, now),
            )
            row = conn.execute(
                "SELECT id, scope, key, content, updated_at FROM memories WHERE scope = ? AND key = ?",
                (clean_scope, clean_key),
            ).fetchone()
            conn.commit()
        return MemoryEntry(*row)

    def search(
        self,
        query: str = "",
        scope: str | None = None,
        limit: int = 20,
    ) -> list[MemoryEntry]:
        clauses: list[str] = []
        params: list[str | int] = []

        if scope:
            clean_scope = scope.strip().casefold()
            if clean_scope not in VALID_SCOPES:
                raise ValueError(f"Invalid scope '{scope}'.")
            clauses.append("scope = ?")
            params.append(clean_scope)

        if query.strip():
            like = f"%{query.strip()}%"
            clauses.append("(key LIKE ? OR content LIKE ?)")
            params.extend([like, like])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT id, scope, key, content, updated_at FROM memories "
            f"{where} ORDER BY updated_at DESC LIMIT ?"
        )
        params.append(max(1, min(limit, 100)))

        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [MemoryEntry(*row) for row in rows]

    def delete(self, key: str, scope: str | None = None) -> int:
        clean_key = key.strip()
        if not clean_key:
            raise ValueError("Memory key must be non-empty.")

        with closing(self._connect()) as conn:
            if scope:
                cur = conn.execute(
                    "DELETE FROM memories WHERE key = ? AND scope = ?",
                    (clean_key, scope.strip().casefold()),
                )
            else:
                cur = conn.execute(
                    "DELETE FROM memories WHERE key = ?",
                    (clean_key,),
                )
            conn.commit()
            return cur.rowcount
