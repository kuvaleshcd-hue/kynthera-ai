"""Thread-safe audio buffering and RMS helpers."""

from __future__ import annotations

import threading
import wave
from io import BytesIO
from pathlib import Path

import numpy as np


def compute_rms(samples: np.ndarray) -> float:
    """Return root-mean-square amplitude for mono float32 PCM samples."""
    if samples.size == 0:
        return 0.0
    arr = np.asarray(samples, dtype=np.float32)
    return float(np.sqrt(np.mean(np.square(arr))))


def float32_to_int16(samples: np.ndarray) -> np.ndarray:
    """Clip float32 audio in [-1, 1] and convert to int16 PCM."""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)


def pcm_to_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode mono float32 PCM samples as WAV bytes."""
    int16_pcm = float32_to_int16(samples)
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16_pcm.tobytes())
    return buf.getvalue()


def read_wav_mono_float32(path: Path, target_rate: int = 16000) -> tuple[np.ndarray, int]:
    """Load a PCM WAV file as mono float32 and resample linearly if needed."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    if framerate != target_rate and data.size > 0:
        duration = data.size / float(framerate)
        target_len = max(1, int(round(duration * target_rate)))
        old_idx = np.linspace(0.0, 1.0, num=data.size, endpoint=False)
        new_idx = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        data = np.interp(new_idx, old_idx, data).astype(np.float32)
        framerate = target_rate

    return data.astype(np.float32), framerate


class AudioBuffer:
    """Thread-safe FIFO buffer holding mono float32 audio chunks."""

    def __init__(self, sample_rate: int = 16000, max_seconds: float = 60.0) -> None:
        self.sample_rate = sample_rate
        self.max_samples = max(1, int(sample_rate * max_seconds))
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._total_samples = 0

    def push(self, chunk: np.ndarray) -> None:
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        with self._lock:
            self._chunks.append(arr)
            self._total_samples += arr.size
            while self._total_samples > self.max_samples and self._chunks:
                overflow = self._total_samples - self.max_samples
                head = self._chunks[0]
                if head.size <= overflow:
                    self._chunks.pop(0)
                    self._total_samples -= head.size
                else:
                    self._chunks[0] = head[overflow:]
                    self._total_samples -= overflow

    def pop_all(self) -> np.ndarray:
        with self._lock:
            if not self._chunks:
                return np.empty(0, dtype=np.float32)
            out = np.concatenate(self._chunks)
            self._chunks.clear()
            self._total_samples = 0
            return out

    def snapshot(self) -> np.ndarray:
        with self._lock:
            if not self._chunks:
                return np.empty(0, dtype=np.float32)
            return np.concatenate(self._chunks)

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._total_samples = 0

    @property
    def duration_seconds(self) -> float:
        with self._lock:
            return self._total_samples / float(self.sample_rate)

    @property
    def size(self) -> int:
        with self._lock:
            return self._total_samples
