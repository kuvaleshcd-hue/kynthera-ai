"""LLM client supporting local Ollama, optional Gemini API, and grounded fallback."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator, Sequence

import httpx

from app.intelligence.prompts import SYSTEM_PROMPT, build_rag_prompt

logger = logging.getLogger(__name__)


class LLMEngine:
    """Generates conversational, source-grounded interview answers."""

    def __init__(
        self,
        backend: str = "auto",
        ollama_base_url: str = "http://127.0.0.1:11434",
        ollama_model: str = "llama3.2:3b",
        gemini_api_key: str = "",
        gemini_model: str = "gemini-2.0-flash",
    ) -> None:
        self.requested_backend = backend
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_model = ollama_model
        self.gemini_api_key = gemini_api_key
        self.gemini_model = gemini_model
        self.active_backend = backend

    async def probe_ollama(self, timeout: float = 1.5) -> tuple[bool, list[str]]:
        """Check whether a local Ollama server is reachable and return installed models."""
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.get(f"{self.ollama_base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                models = [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]
                return True, models
        except Exception:
            return False, []

    async def _pick_ollama_model(self) -> str:
        ok, models = await self.probe_ollama()
        if not ok or not models:
            return self.ollama_model
        if self.ollama_model in models:
            return self.ollama_model
        # Match prefix (e.g. "llama3.2:3b" vs "llama3.2:latest")
        base = self.ollama_model.split(":")[0]
        for model in models:
            if model.startswith(base):
                return model
        return models[0]

    async def stream_answer(
        self,
        question: str,
        context_chunks: Sequence[dict],
    ) -> AsyncIterator[str]:
        """Yield answer tokens/chunks from the best available LLM backend."""
        user_prompt = build_rag_prompt(question, context_chunks)
        choice = self.requested_backend

        if choice in {"auto", "ollama"}:
            ok, _ = await self.probe_ollama()
            if ok:
                model = await self._pick_ollama_model()
                self.active_backend = f"ollama:{model}"
                try:
                    async for token in self._stream_ollama(user_prompt, model):
                        yield token
                    return
                except Exception as exc:
                    logger.warning("Ollama generation failed: %s", exc)
                    if choice == "ollama":
                        raise

        if choice in {"auto", "gemini"} and self.gemini_api_key:
            self.active_backend = f"gemini:{self.gemini_model}"
            try:
                text = await self._generate_gemini(user_prompt)
                for piece in self._chunk_for_stream(text):
                    yield piece
                return
            except Exception as exc:
                logger.warning("Gemini generation failed: %s", exc)
                if choice == "gemini":
                    raise

        # Grounded offline fallback: synthesize a clean spoken answer directly from RAG chunks
        self.active_backend = "fallback:extractive"
        fallback_text = self._extractive_fallback(question, context_chunks)
        for piece in self._chunk_for_stream(fallback_text):
            yield piece

    async def generate_answer(
        self,
        question: str,
        context_chunks: Sequence[dict],
    ) -> tuple[str, str]:
        """Return `(full_answer_text, backend_used)`."""
        parts: list[str] = []
        async for token in self.stream_answer(question, context_chunks):
            parts.append(token)
        return "".join(parts).strip(), self.active_backend

    async def _stream_ollama(self, user_prompt: str, model: str) -> AsyncIterator[str]:
        payload = {
            "model": model,
            "stream": True,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": 0.3,
                "num_predict": 220,
            },
        }
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=5.0)) as client:
            async with client.stream(
                "POST",
                f"{self.ollama_base_url}/api/chat",
                json=payload,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        yield content
                    if chunk.get("done"):
                        break

    async def _generate_gemini(self, user_prompt: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.gemini_model}:generateContent?key={self.gemini_api_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 240},
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return "I could not generate a response from Gemini for that question."
        parts = candidates[0].get("content", {}).get("parts") or []
        return " ".join(str(p.get("text", "")) for p in parts).strip()

    def _extractive_fallback(self, question: str, context_chunks: Sequence[dict]) -> str:
        if not context_chunks:
            return (
                "I do not have enough information in my current resume or project notes "
                "to answer that question accurately. Please add the relevant details to "
                "the knowledge base and try again."
            )

        best = context_chunks[0]
        raw = str(best.get("text", ""))
        cleaned_lines = []
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith(">"):
                continue
            stripped = re.sub(r"^[-*•]\s*", "", stripped)
            stripped = re.sub(r"^\d+\.\s*", "", stripped)
            cleaned_lines.append(stripped)
        summary = " ".join(cleaned_lines)
        sentences = re.split(r"(?<=[.!?])\s+", summary)
        spoken = " ".join(sentences[:3]).strip()
        if len(spoken) > 420:
            spoken = spoken[:417].rsplit(" ", 1)[0] + "..."

        source = best.get("source", "my notes")
        return (
            f"Based on {source}, here is what I have ready: {spoken} "
            "(Running in offline grounded preview mode — start Ollama for full conversational phrasing.)"
        )

    @staticmethod
    def _chunk_for_stream(text: str, words_per_chunk: int = 5) -> list[str]:
        words = text.split()
        if not words:
            return []
        chunks: list[str] = []
        for i in range(0, len(words), words_per_chunk):
            piece = " ".join(words[i : i + words_per_chunk])
            if i + words_per_chunk < len(words):
                piece += " "
            chunks.append(piece)
        return chunks
