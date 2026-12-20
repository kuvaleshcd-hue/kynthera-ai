"""Voice activity detection and question-endpointing segmentation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from app.audio.audio_buffer import compute_rms


@dataclass
class UtteranceResult:
    """Completed utterance returned when silence follows speech."""

    audio: np.ndarray
    duration_ms: float
    peak_rms: float


class VoiceActivityDetector:
    """Streaming VAD with Silero support and fast adaptive RMS energy fallback."""

    def __init__(
        self,
        sample_rate: int = 16000,
        backend: str = "auto",
        energy_threshold: float = 0.015,
        silence_ms: int = 900,
        min_speech_ms: int = 350,
        pre_roll_ms: int = 240,
        max_utterance_ms: int = 25000,
    ) -> None:
        self.sample_rate = sample_rate
        self.energy_threshold = energy_threshold
        self.silence_ms = silence_ms
        self.min_speech_ms = min_speech_ms
        self.pre_roll_ms = pre_roll_ms
        self.max_utterance_ms = max_utterance_ms

        self._backend = "energy"
        self._silero_model = None
        if backend in {"auto", "silero"}:
            self._try_load_silero(force=(backend == "silero"))

        self._pre_roll: deque[np.ndarray] = deque()
        self._pre_roll_samples = 0
        self._max_pre_roll_samples = int(sample_rate * pre_roll_ms / 1000.0)

        self._speech_chunks: list[np.ndarray] = []
        self._speech_samples = 0
        self._silence_samples = 0
        self._in_speech = False
        self._peak_rms = 0.0

        # Adaptive noise floor for cleaner classroom/meeting audio detection
        self._noise_floor = energy_threshold * 0.4

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def is_speaking(self) -> bool:
        return self._in_speech

    def _try_load_silero(self, force: bool = False) -> None:
        try:
            import torch  # type: ignore

            model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
            )
            model.eval()
            self._silero_model = model
            self._backend = "silero"
        except Exception:
            if force:
                raise
            self._silero_model = None
            self._backend = "energy"

    def reset(self) -> None:
        self._pre_roll.clear()
        self._pre_roll_samples = 0
        self._speech_chunks.clear()
        self._speech_samples = 0
        self._silence_samples = 0
        self._in_speech = False
        self._peak_rms = 0.0

    def is_speech_chunk(self, chunk: np.ndarray) -> tuple[bool, float]:
        """Classify a single float32 chunk as speech or silence."""
        rms = compute_rms(chunk)
        if self._backend == "silero" and self._silero_model is not None:
            try:
                import torch  # type: ignore

                tensor = torch.from_numpy(np.asarray(chunk, dtype=np.float32))
                with torch.no_grad():
                    prob = float(self._silero_model(tensor, self.sample_rate).item())
                return prob >= 0.5, rms
            except Exception:
                self._backend = "energy"

        # Adaptive energy gate: stay above configured floor and ambient noise
        dynamic_threshold = max(self.energy_threshold, self._noise_floor * 2.5)
        is_voice = rms >= dynamic_threshold
        if not self._in_speech and not is_voice:
            # Smoothly track background room tone when idle
            self._noise_floor = 0.95 * self._noise_floor + 0.05 * rms
        return is_voice, rms

    def process_chunk(self, chunk: np.ndarray) -> tuple[bool, UtteranceResult | None]:
        """Feed one chunk into the segmenter.

        Returns `(speech_active, completed_utterance)`.
        """
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return self._in_speech, None

        is_voice, rms = self.is_speech_chunk(arr)

        if not self._in_speech:
            self._pre_roll.append(arr)
            self._pre_roll_samples += arr.size
            while self._pre_roll_samples > self._max_pre_roll_samples and self._pre_roll:
                dropped = self._pre_roll.popleft()
                self._pre_roll_samples -= dropped.size

            if is_voice:
                self._in_speech = True
                self._speech_chunks = list(self._pre_roll)
                self._speech_samples = self._pre_roll_samples
                self._pre_roll.clear()
                self._pre_roll_samples = 0
                self._silence_samples = 0
                self._peak_rms = rms
            return self._in_speech, None

        # Already inside an utterance
        self._speech_chunks.append(arr)
        self._speech_samples += arr.size
        self._peak_rms = max(self._peak_rms, rms)

        if is_voice:
            self._silence_samples = 0
        else:
            self._silence_samples += arr.size

        silence_ms = self._silence_samples * 1000.0 / self.sample_rate
        total_ms = self._speech_samples * 1000.0 / self.sample_rate

        if silence_ms >= self.silence_ms or total_ms >= self.max_utterance_ms:
            return False, self._finalize_utterance(total_ms)

        return True, None

    def flush(self) -> UtteranceResult | None:
        """Force-finalize any active utterance (e.g., when stopping capture)."""
        if not self._speech_chunks:
            self.reset()
            return None
        total_ms = self._speech_samples * 1000.0 / self.sample_rate
        return self._finalize_utterance(total_ms)

    def _finalize_utterance(self, total_ms: float) -> UtteranceResult | None:
        audio = np.concatenate(self._speech_chunks) if self._speech_chunks else np.empty(0, dtype=np.float32)
        peak_rms = self._peak_rms
        voiced_ms = total_ms - (self._silence_samples * 1000.0 / self.sample_rate)
        self.reset()

        if audio.size == 0 or max(voiced_ms, 0.0) < self.min_speech_ms:
            return None
        return UtteranceResult(audio=audio, duration_ms=total_ms, peak_rms=peak_rms)

    def get_active_audio(self) -> np.ndarray:
        """Return audio accumulated so far during the current utterance."""
        if not self._speech_chunks:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(self._speech_chunks)
