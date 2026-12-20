"""FastAPI REST & WebSocket tests for Avatar Copilot."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.server import create_app


class ServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="avatar_srv_test_"))
        knowledge_dir = self.tmp_dir / "knowledge"
        (knowledge_dir / "projects").mkdir(parents=True)
        (knowledge_dir / "resume").mkdir(parents=True)
        (knowledge_dir / "projects" / "zivana.md").write_text(
            "ZIVANA translates and dubs videos using Whisper and FFmpeg.",
            encoding="utf-8",
        )
        self.settings = Settings(
            require_consent=True,
            stt_backend="mock",
            vad_backend="energy",
            rag_backend="local",
            llm_backend="fallback",
            tts_backend="silent",
            db_path=self.tmp_dir / "copilot.db",
            knowledge_dir=knowledge_dir,
            assets_dir=self.tmp_dir / "assets",
            avatar_portrait_path=self.tmp_dir / "assets" / "avatar" / "portrait.png",
        )
        self.app = create_app(settings=self.settings)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_rest_lifecycle_and_consent(self) -> None:
        with TestClient(self.app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")

            # Live capture must fail with 403 until consent is acknowledged
            denied = client.post("/listen/start", json={"consent_acknowledged": False})
            self.assertEqual(denied.status_code, 403)

            # Knowledge listing
            kb = client.get("/knowledge")
            self.assertEqual(kb.status_code, 200)
            self.assertEqual(len(kb.json()["documents"]), 1)

            # Ask question grounded in ZIVANA
            ask = client.post("/ask", json={"question": "Explain ZIVANA", "speak": False})
            self.assertEqual(ask.status_code, 200)
            body = ask.json()
            self.assertIn("ZIVANA", body["answer"])

            # History + delete
            hist = client.get("/history")
            self.assertEqual(hist.status_code, 200)
            self.assertEqual(len(hist.json()["turns"]), 1)

            del_res = client.delete(f"/history/{body['id']}")
            self.assertEqual(del_res.status_code, 200)
            self.assertEqual(len(client.get("/history").json()["turns"]), 0)

    def test_websocket_receives_answer_events(self) -> None:
        with TestClient(self.app) as client:
            with client.websocket_connect("/ws") as ws:
                initial = ws.receive_json()
                self.assertEqual(initial["type"], "session.status")

                ws.send_json({"action": "ask", "question": "Explain ZIVANA", "speak": False})
                seen_types: set[str] = set()
                for _ in range(25):
                    msg = ws.receive_json()
                    seen_types.add(msg["type"])
                    if msg["type"] == "answer.generated":
                        break
                self.assertIn("transcript.final", seen_types)
                self.assertIn("answer.generated", seen_types)


if __name__ == "__main__":
    unittest.main()
