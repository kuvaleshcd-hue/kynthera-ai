"""Tests for SQLite session & Q&A history store."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from app.database.history import HistoryStore


class HistoryStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="avatar_hist_test_"))
        self.store = HistoryStore(self.tmp_dir / "test.db")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_session_turn_search_and_delete(self) -> None:
        sid = self.store.create_session(mode="practice", consent_acknowledged=True, audio_source="mic")
        t1 = self.store.add_turn(
            session_id=sid,
            question="Explain ZIVANA",
            answer="ZIVANA is an AI video dubbing project.",
            sources=[{"source": "zivana.md"}],
            llm_backend="fallback:extractive",
            tts_backend="silent",
            latency_ms=42.3,
        )
        self.store.add_turn(
            session_id=sid,
            question="What are your Python skills?",
            answer="Python, FastAPI, PySide6, and SQLite.",
            llm_backend="fallback:extractive",
        )

        self.assertEqual(len(self.store.list_turns()), 2)
        self.assertEqual(len(self.store.list_turns(search="ZIVANA")), 1)
        self.assertEqual(self.store.list_sessions()[0]["turn_count"], 2)

        self.assertTrue(self.store.delete_turn(t1["id"]))
        self.assertEqual(len(self.store.list_turns()), 1)

        removed = self.store.clear_all()
        self.assertEqual(removed, 1)
        self.assertEqual(len(self.store.list_turns()), 0)
        self.assertEqual(len(self.store.list_sessions()), 0)


if __name__ == "__main__":
    unittest.main()
