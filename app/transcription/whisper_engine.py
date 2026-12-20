"""Speech-to-text engine optimized for Apple Silicon with multi-backend support."""

from __future__ import annotations

import logging
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.audio.audio_buffer import pcm_to_wav_bytes

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    text: str
    language: str
    backend: str
    elapsed_ms: float
    is_partial: bool = False


class WhisperEngine:
    """Unified wrapper over mlx-whisper, faster-whisper, and a safe mock fallback."""

    MLX_MODEL_MAP = {
        "tiny": "mlx-community/whisper-tiny-mlx",
        "base": "mlx-community/whisper-base-mlx",
        "small": "mlx-community/whisper-small-mlx",
        "medium": "mlx-community/whisper-medium-mlx",
        "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    }

    def __init__(
        self,
        backend: str = "auto",
        model_name: str = "small",
        language: str = "en",
        sample_rate: int = 16000,
    ) -> None:
        self.requested_backend = backend
        self.model_name = model_name
        self.language = language or None
        self.sample_rate = sample_rate

        self._backend = "mock"
        self._faster_model = None
        self._mlx_module = None
        self._initialized = False

    @property
    def backend_name(self) -> str:
        if not self._initialized:
            self._detect_backend()
        return self._backend

    def _detect_backend(self) -> None:
        if self._initialized:
            return
        self._initialized = True

        choice = self.requested_backend
        if choice in {"auto", "mlx-whisper"}:
            try:
                import mlx_whisper  # type: ignore

                self._mlx_module = mlx_whisper
                self._backend = "mlx-whisper"
                logger.info("Using mlx-whisper backend (%s)", self.model_name)
                return
            except ImportError:
                if choice == "mlx-whisper":
                    logger.warning("mlx-whisper requested but not installed; falling back to mock.")
                    self._backend = "mock"
                    return

        if choice in {"auto", "faster-whisper"}:
            try:
                from faster_whisper import WhisperModel  # type: ignore

                self._faster_model = WhisperModel(
                    self.model_name,
                    device="cpu",
                    compute_type="int8",
                )
                self._backend = "faster-whisper"
                logger.info("Using faster-whisper backend (%s, int8 CPU)", self.model_name)
                return
            except ImportError:
                if choice == "faster-whisper":
                    logger.warning("faster-whisper requested but not installed; falling back to mock.")
                    self._backend = "mock"
                    return
            except Exception as exc:
                logger.warning("Failed to initialize faster-whisper: %s", exc)
                if choice == "faster-whisper":
                    self._backend = "mock"
                    return

        self._backend = "mock"
        logger.info(
            "No local Whisper backend installed (mlx-whisper / faster-whisper). "
            "Use typed questions or install one for live mic transcription."
        )

    def transcribe(
        self,
        audio: np.ndarray,
        is_partial: bool = False,
    ) -> TranscriptionResult:
        """Transcribe mono float32 PCM audio into text."""
        self._detect_backend()
        start = time.perf_counter()
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return TranscriptionResult("", self.language or "en", self._backend, 0.0, is_partial)

        text = ""
        detected_lang = self.language or "en"

        if self._backend == "mlx-whisper" and self._mlx_module is not None:
            repo = self.MLX_MODEL_MAP.get(self.model_name, self.model_name)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                tmp.write(pcm_to_wav_bytes(arr, self.sample_rate))
                tmp.flush()
                result = self._mlx_module.transcribe(
                    tmp.name,
                    path_or_hf_repo=repo,
                    language=self.language,
                )
            text = str(result.get("text", "")).strip()
            detected_lang = str(result.get("language", detected_lang))

        elif self._backend == "faster-whisper" and self._faster_model is not None:
            segments, info = self._faster_model.transcribe(
                arr,
                language=self.language,
                vad_filter=False,
                beam_size=1 if is_partial else 3,
            )
            text = " ".join(seg.text.strip() for seg in segments).strip()
            detected_lang = getattr(info, "language", detected_lang) or detected_lang

        else:
            # Mock fallback for environments without Whisper weights installed yet
            text = (
                "[STT backend not installed — install mlx-whisper (recommended on M2) "
                "or faster-whisper, or type a question in the box below.]"
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return TranscriptionResult(
            text=text,
            language=detected_lang,
            backend=self._backend,
            elapsed_ms=elapsed_ms,
            is_partial=is_partial,
        )

    def transcribe_file(self, path: Path) -> TranscriptionResult:
        from app.audio.audio_buffer import read_wav_mono_float32

        audio, _ = read_wav_mono_float32(path, target_rate=self.sample_rate)
        return self.transcribe(audio, is_partial=False)
