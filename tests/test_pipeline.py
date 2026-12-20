"""End-to-end tests for CopilotPipeline and AvatarAnimator."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import unittest
from pathlib import Path

from app.config import Settings
from app.events import CopilotEvent
from app.pipeline import CopilotPipeline


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="avatar_pipe_test_"))
        knowledge_dir = self.tmp_dir / "knowledge"
        (knowledge_dir / "projects").mkdir(parents=True)
        (knowledge_dir / "resume").mkdir(parents=True)
        (knowledge_dir / "projects" / "zivana.md").write_text(
            "ZIVANA is a multilingual AI video dubbing and real-time translation platform.",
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

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_consent_required_before_listening(self) -> None:
        pipe = CopilotPipeline(self.settings)
        with self.assertRaises(PermissionError):
            pipe.start_listening()

    def test_ask_emits_events_and_persists(self) -> None:
        async def _run() -> None:
            pipe = CopilotPipeline(self.settings)
            pipe.bind_loop(asyncio.get_running_loop())
            events: list[CopilotEvent] = []
            pipe.add_listener(events.append)

            result = await pipe.ask("Can you explain your ZIVANA project?", speak=False)
            self.assertIn("ZIVANA", result["answer"])
            self.assertEqual(result["sources"][0]["source"], "zivana.md")

            types = [e.type for e in events]
            self.assertIn("transcript.final", types)
            self.assertIn("answer.chunk", types)
            self.assertIn("answer.generated", types)
            self.assertEqual(len(pipe.history.list_turns()), 1)

            # Verify avatar frame renders cleanly in both idle and speaking modes
            idle_frame = pipe.avatar.render_frame(audio_level=0.0, speaking=False)
            talk_frame = pipe.avatar.render_frame(audio_level=0.85, speaking=True)
            self.assertEqual(idle_frame.size, (512, 512))
            self.assertEqual(talk_frame.size, (512, 512))

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
