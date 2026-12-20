"""Tests for RAG chunking, indexing, retrieval, and document lifecycle."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from app.intelligence.rag import RAGEngine, chunk_text


class RAGEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="avatar_rag_test_"))
        (self.tmp_dir / "resume").mkdir(parents=True)
        (self.tmp_dir / "projects").mkdir(parents=True)
        (self.tmp_dir / "projects" / "zivana.md").write_text(
            "# ZIVANA\n\nZIVANA is an AI video dubbing and speech translation platform using Whisper and FFmpeg.",
            encoding="utf-8",
        )
        (self.tmp_dir / "resume" / "bio.md").write_text(
            "# Resume\n\nSkills include Python, FastAPI, PySide6, and SQLite.",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_chunk_text_splits_long_content(self) -> None:
        text = " ".join(["sentence"] * 200)
        chunks = chunk_text(text, max_chars=250, overlap_chars=40)
        self.assertGreater(len(chunks), 3)

    def test_retrieve_matches_zivana_project(self) -> None:
        rag = RAGEngine(knowledge_dir=self.tmp_dir, backend="local")
        self.assertEqual(rag.backend_name, "local")
        self.assertGreaterEqual(rag.chunk_count, 2)

        hits = rag.retrieve("How does your ZIVANA video dubbing project work?", top_k=2)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["source"], "zivana.md")
        self.assertEqual(hits[0]["category"], "projects")

    def test_add_and_delete_document(self) -> None:
        rag = RAGEngine(knowledge_dir=self.tmp_dir, backend="local")
        saved = rag.add_document(
            "notes.txt",
            b"Prepared system design notes for latency benchmarking on Apple Silicon.",
            category="projects",
        )
        self.assertTrue(saved.exists())
        hits = rag.retrieve("Apple Silicon latency benchmarking", top_k=1)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["source"], "notes.txt")

        removed = rag.delete_document("projects/notes.txt")
        self.assertTrue(removed)
        self.assertFalse(saved.exists())


if __name__ == "__main__":
    unittest.main()
