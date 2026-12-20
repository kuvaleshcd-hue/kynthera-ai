"""Meeting / microphone audio capture with device discovery and graceful fallback."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from app.audio.audio_buffer import read_wav_mono_float32

logger = logging.getLogger(__name__)

ChunkCallback = Callable[[np.ndarray], None]


@dataclass
class AudioDeviceInfo:
    index: int
    name: str
    max_input_channels: int
    default_samplerate: float
    is_loopback_hint: bool = False


def list_input_devices() -> list[AudioDeviceInfo]:
    """List available input audio devices via sounddevice (if installed)."""
    try:
        import sounddevice as sd  # type: ignore

        devices = sd.query_devices()
        results: list[AudioDeviceInfo] = []
        for idx, dev in enumerate(devices):
            in_ch = int(dev.get("max_input_channels", 0))
            if in_ch <= 0:
                continue
            name = str(dev.get("name", f"Device {idx}"))
            hint = any(
                tag in name.lower()
                for tag in ("blackhole", "loopback", "soundflower", "virtual", "vb-cable")
            )
            results.append(
                AudioDeviceInfo(
                    index=idx,
                    name=name,
                    max_input_channels=in_ch,
                    default_samplerate=float(dev.get("default_samplerate", 16000.0)),
                    is_loopback_hint=hint,
                )
            )
        return results
    except Exception as exc:
        logger.debug("Unable to query sounddevice inputs: %s", exc)
        return []


def resolve_device_index(device_spec: str | int | None) -> int | None:
    """Resolve a device name substring or integer index into a sounddevice index."""
    if device_spec is None or device_spec == "":
        return None
    if isinstance(device_spec, int):
        return device_spec
    spec = device_spec.strip()
    if spec.isdigit():
        return int(spec)

    spec_lower = spec.lower()
    for dev in list_input_devices():
        if spec_lower in dev.name.lower():
            return dev.index
    return None


class AudioCaptureEngine:
    """Captures mono float32 audio chunks from mic, BlackHole loopback, or a WAV file."""

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        block_ms: int = 30,
        device: str | int | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.block_ms = block_ms
        self.block_size = max(160, int(sample_rate * block_ms / 1000.0))
        self.device = device

        self._stream = None
        self._running = False
        self._callback: ChunkCallback | None = None
        self._lock = threading.Lock()
        self._replay_thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self, callback: ChunkCallback, device: str | int | None = None) -> None:
        """Start live capture from sounddevice."""
        with self._lock:
            if self._running:
                return
            self._callback = callback
            selected = self.device if device is None else device

            try:
                import sounddevice as sd  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "sounddevice is not installed. Run `pip install sounddevice`."
                ) from exc

            device_index = resolve_device_index(selected)

            def _audio_cb(indata, frames, time_info, status) -> None:
                if status:
                    logger.debug("Audio stream status: %s", status)
                if not self._running or self._callback is None:
                    return
                mono = np.asarray(indata, dtype=np.float32)
                if mono.ndim > 1:
                    mono = mono.mean(axis=1)
                self._callback(mono.copy())

            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                blocksize=self.block_size,
                dtype="float32",
                device=device_index,
                callback=_audio_cb,
            )
            self._running = True
            self._stream.start()
            logger.info(
                "Audio capture started (rate=%s, block=%s, device=%s)",
                self.sample_rate,
                self.block_size,
                device_index if device_index is not None else "default",
            )

    def replay_wav(
        self,
        wav_path: Path,
        callback: ChunkCallback,
        realtime: bool = False,
        on_done: Callable[[], None] | None = None,
    ) -> None:
        """Feed a WAV file into the callback as chunks (useful for testing/demos)."""
        samples, _ = read_wav_mono_float32(wav_path, target_rate=self.sample_rate)

        def _worker() -> None:
            self._running = True
            try:
                for start in range(0, samples.size, self.block_size):
                    if not self._running:
                        break
                    chunk = samples[start : start + self.block_size]
                    callback(chunk)
                    if realtime:
                        time.sleep(self.block_ms / 1000.0)
            finally:
                self._running = False
                if on_done is not None:
                    on_done()

        self._replay_thread = threading.Thread(target=_worker, daemon=True)
        self._replay_thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception as exc:
                    logger.debug("Error closing audio stream: %s", exc)
                finally:
                    self._stream = None
            self._callback = None
        if self._replay_thread and self._replay_thread.is_alive():
            self._replay_thread.join(timeout=1.0)
        self._replay_thread = None
