"""Async orchestrator connecting Audio -> VAD -> Whisper -> RAG -> LLM -> TTS -> Avatar."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import numpy as np

from app.audio.capture import AudioCaptureEngine
from app.audio.vad import UtteranceResult, VoiceActivityDetector
from app.avatar.animation import AvatarAnimator
from app.config import Settings
from app.database.history import HistoryStore
from app.events import CopilotEvent
from app.intelligence.llm import LLMEngine
from app.intelligence.rag import RAGEngine
from app.transcription.whisper_engine import WhisperEngine
from app.voice.tts_engine import SpeechAudio, TTSEngine

logger = logging.getLogger(__name__)

EventListener = Callable[[CopilotEvent], Awaitable[None] | None]


class CopilotPipeline:
    """Coordinates every Avatar Copilot module with interruption handling."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.settings.ensure_directories()

        self.audio_capture = AudioCaptureEngine(
            sample_rate=self.settings.audio_sample_rate,
            channels=self.settings.audio_channels,
            block_ms=self.settings.audio_block_ms,
            device=self.settings.audio_input_device or None,
        )
        self.vad = VoiceActivityDetector(
            sample_rate=self.settings.audio_sample_rate,
            backend=self.settings.vad_backend,
            energy_threshold=self.settings.vad_energy_threshold,
            silence_ms=self.settings.vad_silence_ms,
            min_speech_ms=self.settings.vad_min_speech_ms,
        )
        self.stt = WhisperEngine(
            backend=self.settings.stt_backend,
            model_name=self.settings.whisper_model,
            language=self.settings.whisper_language,
            sample_rate=self.settings.audio_sample_rate,
        )
        self.rag = RAGEngine(
            knowledge_dir=self.settings.knowledge_dir,
            backend=self.settings.rag_backend,
        )
        self.llm = LLMEngine(
            backend=self.settings.llm_backend,
            ollama_base_url=self.settings.ollama_base_url,
            ollama_model=self.settings.ollama_model,
            gemini_api_key=self.settings.gemini_api_key,
            gemini_model=self.settings.gemini_model,
        )
        self.tts = TTSEngine(
            backend=self.settings.tts_backend,
            piper_bin=self.settings.piper_bin,
            piper_model_path=self.settings.piper_model_path,
            macos_voice=self.settings.macos_voice,
            macos_speech_rate=self.settings.macos_speech_rate,
            elevenlabs_api_key=self.settings.elevenlabs_api_key,
            elevenlabs_voice_id=self.settings.elevenlabs_voice_id,
        )
        self.avatar = AvatarAnimator(portrait_path=self.settings.avatar_portrait_path)
        self.history = HistoryStore(self.settings.db_path)

        self.mode: str = self.settings.app_mode
        self.consent_acknowledged: bool = not self.settings.require_consent
        self.speak_enabled: bool = True
        self.session_id: str = self.history.create_session(
            mode=self.mode,
            consent_acknowledged=self.consent_acknowledged,
            audio_source=self.settings.audio_input_device or "default",
        )

        self._listeners: list[EventListener] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._active_turn_task: asyncio.Task | None = None
        self._current_audio_level: float = 0.0
        self._is_speaking: bool = False
        self._last_partial_time: float = 0.0
        self._lock = threading.Lock()

    @property
    def audio_level(self) -> float:
        return self._current_audio_level

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    @property
    def is_listening(self) -> bool:
        return self.audio_capture.is_running

    def add_listener(self, listener: EventListener) -> None:
        self._listeners.append(listener)

    def remove_listener(self, listener: EventListener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def emit(
        self,
        event_type: str,
        payload: dict[str, Any] | None = None,
        turn_id: str | None = None,
    ) -> None:
        event = CopilotEvent(
            type=event_type,
            payload=payload or {},
            session_id=self.session_id,
            turn_id=turn_id,
        )
        for listener in list(self._listeners):
            try:
                res = listener(event)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as exc:
                logger.debug("Event listener error (%s): %s", event_type, exc)

    def _emit_threadsafe(self, event_type: str, payload: dict[str, Any] | None = None, turn_id: str | None = None) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self.emit(event_type, payload, turn_id), self._loop)

    def get_status(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "mode": self.mode,
            "consent_acknowledged": self.consent_acknowledged,
            "listening": self.is_listening,
            "speaking": self._is_speaking,
            "speak_enabled": self.speak_enabled,
            "audio_device": self.audio_capture.device or "default",
            "backends": {
                "vad": self.vad.backend_name,
                "stt": self.stt.backend_name,
                "rag": self.rag.backend_name,
                "llm": self.llm.active_backend,
                "tts": self.tts.resolve_backend(),
                "avatar": self.settings.avatar_backend,
            },
            "knowledge_chunks": self.rag.chunk_count,
            "knowledge_documents": len(self.rag.list_documents()),
        }

    def start_new_session(self, mode: str | None = None, consent_acknowledged: bool | None = None) -> str:
        if mode is not None:
            self.mode = mode
        if consent_acknowledged is not None:
            self.consent_acknowledged = consent_acknowledged
        self.session_id = self.history.create_session(
            mode=self.mode,
            consent_acknowledged=self.consent_acknowledged,
            audio_source=str(self.audio_capture.device or "default"),
        )
        self._emit_threadsafe("session.status", self.get_status())
        return self.session_id

    def start_listening(self, device: str | int | None = None) -> None:
        if self.settings.require_consent and not self.consent_acknowledged:
            raise PermissionError(
                "Consent must be acknowledged before capturing live meeting audio."
            )
        if device is not None:
            self.audio_capture.device = device
        self.vad.reset()
        self.audio_capture.start(callback=self._on_audio_chunk, device=device)
        self._emit_threadsafe("session.status", self.get_status())

    def stop_listening(self) -> None:
        self.audio_capture.stop()
        leftover = self.vad.flush()
        if leftover is not None:
            self._handle_utterance_threadsafe(leftover)
        self._emit_threadsafe("session.status", self.get_status())

    def replay_wav(self, wav_path: Path, realtime: bool = False) -> None:
        self.vad.reset()
        self.audio_capture.replay_wav(
            wav_path,
            callback=self._on_audio_chunk,
            realtime=realtime,
            on_done=self._on_replay_done,
        )

    def _on_replay_done(self) -> None:
        leftover = self.vad.flush()
        if leftover is not None:
            self._handle_utterance_threadsafe(leftover)
        self._emit_threadsafe("session.status", self.get_status())

    def _on_audio_chunk(self, chunk: np.ndarray) -> None:
        active, utterance = self.vad.process_chunk(chunk)
        if active and (time.monotonic() - self._last_partial_time) > 1.2:
            self._last_partial_time = time.monotonic()
            # Only emit lightweight partial transcripts if a real Whisper engine is active
            if self.stt.backend_name != "mock":
                partial_audio = self.vad.get_active_audio()
                if partial_audio.size > self.settings.audio_sample_rate * 0.6:
                    res = self.stt.transcribe(partial_audio, is_partial=True)
                    if res.text:
                        self._emit_threadsafe(
                            "transcript.partial",
                            {"text": res.text, "backend": res.backend},
                        )

        if utterance is not None:
            self._handle_utterance_threadsafe(utterance)

    def _handle_utterance_threadsafe(self, utterance: UtteranceResult) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self._process_utterance(utterance), self._loop)

    async def _process_utterance(self, utterance: UtteranceResult) -> None:
        try:
            res = await asyncio.to_thread(self.stt.transcribe, utterance.audio, False)
            question = res.text.strip()
            if not question:
                return
            await self.emit(
                "transcript.final",
                {
                    "text": question,
                    "backend": res.backend,
                    "language": res.language,
                    "elapsed_ms": round(res.elapsed_ms, 1),
                    "duration_ms": round(utterance.duration_ms, 1),
                },
            )
            if res.backend == "mock":
                return
            await self.ask(question, emit_transcript=False)
        except Exception as exc:
            logger.exception("Error processing utterance: %s", exc)
            await self.emit("session.error", {"message": str(exc)})

    async def interrupt(self) -> None:
        """Stop current speech playback and cancel any in-flight answer generation."""
        self.tts.stop()
        self._current_audio_level = 0.0
        self._is_speaking = False
        task = self._active_turn_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._active_turn_task = None
        await self.emit("speech.finished", {"interrupted": True})

    async def ask(
        self,
        question: str,
        speak: bool | None = None,
        emit_transcript: bool = True,
    ) -> dict[str, Any]:
        """Interrupt any prior response, run RAG + LLM + TTS, and persist history."""
        clean_q = question.strip()
        if not clean_q:
            raise ValueError("Question cannot be empty.")

        # Interruption handling: never overlap two spoken answers
        await self.interrupt()

        should_speak = self.speak_enabled if speak is None else speak
        turn_id = uuid.uuid4().hex[:12]

        async def _run_turn() -> dict[str, Any]:
            t0 = time.perf_counter()
            if emit_transcript:
                await self.emit(
                    "transcript.final",
                    {"text": clean_q, "backend": "text", "language": self.settings.whisper_language},
                    turn_id=turn_id,
                )

            sources = self.rag.retrieve(clean_q, top_k=self.settings.rag_top_k)
            chunks: list[str] = []
            async for piece in self.llm.stream_answer(clean_q, sources):
                chunks.append(piece)
                await self.emit(
                    "answer.chunk",
                    {"delta": piece, "text": "".join(chunks)},
                    turn_id=turn_id,
                )

            answer = "".join(chunks).strip()
            llm_backend = self.llm.active_backend
            latency_ms = (time.perf_counter() - t0) * 1000.0
            tts_backend = "silent"

            record = self.history.add_turn(
                session_id=self.session_id,
                question=clean_q,
                answer=answer,
                sources=sources,
                llm_backend=llm_backend,
                tts_backend=self.tts.resolve_backend() if should_speak else "silent",
                latency_ms=latency_ms,
                turn_id=turn_id,
            )

            await self.emit("answer.generated", record, turn_id=turn_id)

            if should_speak and answer:
                try:
                    speech: SpeechAudio = await asyncio.to_thread(self.tts.synthesize, answer)
                    tts_backend = speech.backend
                    if speech.backend != "silent":
                        self._is_speaking = True
                        await self.emit(
                            "speech.started",
                            {
                                "backend": speech.backend,
                                "duration_seconds": round(speech.duration_seconds, 2),
                            },
                            turn_id=turn_id,
                        )

                        def _on_level(level: float, elapsed: float) -> None:
                            self._current_audio_level = level
                            self._emit_threadsafe(
                                "avatar.frame",
                                {
                                    "audio_level": round(level, 4),
                                    "elapsed_seconds": round(elapsed, 2),
                                    "speaking": level > 0.02,
                                },
                                turn_id=turn_id,
                            )

                        completed = await asyncio.to_thread(self.tts.play_audio, speech, _on_level)
                        self._is_speaking = False
                        self._current_audio_level = 0.0
                        await self.emit(
                            "speech.finished",
                            {"interrupted": not completed, "backend": speech.backend},
                            turn_id=turn_id,
                        )
                except asyncio.CancelledError:
                    self.tts.stop()
                    self._is_speaking = False
                    self._current_audio_level = 0.0
                    raise
                except Exception as exc:
                    self._is_speaking = False
                    self._current_audio_level = 0.0
                    logger.warning("TTS playback error: %s", exc)
                    await self.emit("session.error", {"message": f"TTS error: {exc}"}, turn_id=turn_id)

            record["tts_backend"] = tts_backend
            return record

        task = asyncio.create_task(_run_turn())
        self._active_turn_task = task
        try:
            return await task
        finally:
            if self._active_turn_task is task:
                self._active_turn_task = None
