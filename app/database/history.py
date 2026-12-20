"""SQLite storage for sessions, questions, generated answers, and privacy deletion."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class HistoryStore:
    """Thread-safe SQLite repository for interview practice sessions and Q&A logs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    consent_acknowledged INTEGER NOT NULL DEFAULT 0,
                    audio_source TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS turns (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    llm_backend TEXT NOT NULL DEFAULT '',
                    tts_backend TEXT NOT NULL DEFAULT '',
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_turns_created_at ON turns(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_turns_session_id ON turns(session_id);
                """
            )

    def create_session(
        self,
        mode: str = "practice",
        consent_acknowledged: bool = False,
        audio_source: str = "",
    ) -> str:
        session_id = uuid.uuid4().hex[:12]
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (id, mode, consent_acknowledged, audio_source, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, mode, int(consent_acknowledged), audio_source, _utc_now()),
            )
        return session_id

    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        sources: list[dict] | None = None,
        llm_backend: str = "",
        tts_backend: str = "",
        latency_ms: float = 0.0,
        turn_id: str | None = None,
    ) -> dict:
        tid = turn_id or uuid.uuid4().hex[:12]
        created_at = _utc_now()
        sources_json = json.dumps(sources or [])
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO sessions (id, mode, consent_acknowledged, audio_source, created_at)
                VALUES (?, 'practice', 0, '', ?)
                """,
                (session_id, created_at),
            )
            conn.execute(
                """
                INSERT INTO turns (
                    id, session_id, question, answer, sources_json,
                    llm_backend, tts_backend, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    session_id,
                    question,
                    answer,
                    sources_json,
                    llm_backend,
                    tts_backend,
                    round(latency_ms, 1),
                    created_at,
                ),
            )
        return {
            "id": tid,
            "session_id": session_id,
            "question": question,
            "answer": answer,
            "sources": sources or [],
            "llm_backend": llm_backend,
            "tts_backend": tts_backend,
            "latency_ms": round(latency_ms, 1),
            "created_at": created_at,
        }

    def list_turns(
        self,
        limit: int = 100,
        search: str = "",
        session_id: str | None = None,
    ) -> list[dict]:
        clauses: list[str] = []
        params: list[object] = []

        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if search.strip():
            like = f"%{search.strip()}%"
            clauses.append("(question LIKE ? OR answer LIKE ?)")
            params.extend([like, like])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM turns {where} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[dict] = []
        for row in rows:
            try:
                sources = json.loads(row["sources_json"])
            except Exception:
                sources = []
            results.append(
                {
                    "id": row["id"],
                    "session_id": row["session_id"],
                    "question": row["question"],
                    "answer": row["answer"],
                    "sources": sources,
                    "llm_backend": row["llm_backend"],
                    "tts_backend": row["tts_backend"],
                    "latency_ms": row["latency_ms"],
                    "created_at": row["created_at"],
                }
            )
        return results

    def list_sessions(self, limit: int = 50) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*, COUNT(t.id) AS turn_count
                FROM sessions s
                LEFT JOIN turns t ON t.session_id = s.id
                GROUP BY s.id
                ORDER BY s.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_turn(self, turn_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM turns WHERE id = ?", (turn_id,))
            return cur.rowcount > 0

    def delete_session(self, session_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cur.rowcount > 0

    def clear_all(self) -> int:
        with self._lock, self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
            conn.execute("DELETE FROM turns")
            conn.execute("DELETE FROM sessions")
            return int(count)
