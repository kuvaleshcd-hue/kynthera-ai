"""TTS engine supporting Piper, macOS `say`, ElevenLabs, and silent testing mode."""

from __future__ import annotations

import logging
import platform
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx
import numpy as np

from app.audio.audio_buffer import compute_rms, read_wav_mono_float32

logger = logging.getLogger(__name__)


@dataclass
class SpeechAudio:
    wav_path: Path
    duration_seconds: float
    backend: str
    sample_rate: int = 16000
    envelope: list[float] | None = None


def extract_amplitude_envelope(
    wav_path: Path,
    fps: int = 30,
    target_rate: int = 16000,
) -> tuple[list[float], float]:
    """Compute normalized [0..1] mouth-openness envelope per avatar video frame."""
    try:
        samples, sr = read_wav_mono_float32(wav_path, target_rate=target_rate)
    except Exception as exc:
        logger.debug("Envelope extraction failed for %s: %s", wav_path, exc)
        return [], 0.0

    if samples.size == 0:
        return [], 0.0

    duration = samples.size / float(sr)
    hop = max(1, int(sr / fps))
    raw_levels: list[float] = []
    for start in range(0, samples.size, hop):
        window = samples[start : start + hop]
        raw_levels.append(compute_rms(window))

    peak = max(raw_levels) if raw_levels else 0.0
    if peak < 1e-5:
        return [0.0 for _ in raw_levels], duration
    normalized = [min(1.0, (val / peak) ** 0.75) for val in raw_levels]
    return normalized, duration


class TTSEngine:
    """Synthesizes spoken audio and supports playback with pause/resume/cancel."""

    def __init__(
        self,
        backend: str = "auto",
        piper_bin: str = "piper",
        piper_model_path: Path | None = None,
        macos_voice: str = "Samantha",
        macos_speech_rate: int = 185,
        elevenlabs_api_key: str = "",
        elevenlabs_voice_id: str = "",
    ) -> None:
        self.requested_backend = backend
        self.piper_bin = piper_bin
        self.piper_model_path = piper_model_path
        self.macos_voice = macos_voice
        self.macos_speech_rate = macos_speech_rate
        self.elevenlabs_api_key = elevenlabs_api_key
        self.elevenlabs_voice_id = elevenlabs_voice_id

        self._active_proc: subprocess.Popen | None = None
        self._cancel_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # set == not paused
        self._lock = threading.Lock()
        self._temp_dir = Path(tempfile.mkdtemp(prefix="avatar_copilot_tts_"))

    def resolve_backend(self) -> str:
        choice = self.requested_backend
        if choice == "silent":
            return "silent"

        if choice in {"auto", "piper"}:
            if shutil.which(self.piper_bin) and self.piper_model_path and self.piper_model_path.exists():
                return "piper"
            if choice == "piper":
                logger.warning("Piper binary or model missing; falling back to next TTS option.")

        if choice in {"auto", "elevenlabs"} and self.elevenlabs_api_key and self.elevenlabs_voice_id:
            return "elevenlabs"

        if choice in {"auto", "macos_say"} and platform.system() == "Darwin" and shutil.which("say"):
            return "macos_say"

        return "silent"

    def synthesize(self, text: str) -> SpeechAudio:
        """Generate a WAV file + amplitude envelope for the given answer text."""
        clean_text = text.strip()
        backend = self.resolve_backend()
        stamp = int(time.time() * 1000)
        wav_path = self._temp_dir / f"speech_{stamp}.wav"

        if not clean_text or backend == "silent":
            return SpeechAudio(wav_path=wav_path, duration_seconds=0.0, backend="silent", envelope=[])

        if backend == "piper":
            assert self.piper_model_path is not None
            proc = subprocess.run(
                [
                    self.piper_bin,
                    "--model",
                    str(self.piper_model_path),
                    "--output_file",
                    str(wav_path),
                ],
                input=clean_text.encode("utf-8"),
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            _ = proc
            envelope, duration = extract_amplitude_envelope(wav_path)
            return SpeechAudio(wav_path=wav_path, duration_seconds=duration, backend="piper", envelope=envelope)

        if backend == "elevenlabs":
            mp3_path = self._temp_dir / f"speech_{stamp}.mp3"
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.elevenlabs_voice_id}"
            headers = {
                "xi-api-key": self.elevenlabs_api_key,
                "Content-Type": "application/json",
            }
            payload = {
                "text": clean_text,
                "model_id": "eleven_multilingual_v2",
            }
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                mp3_path.write_bytes(resp.content)
            if shutil.which("ffmpeg"):
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(mp3_path), "-ar", "16000", "-ac", "1", str(wav_path)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                envelope, duration = extract_amplitude_envelope(wav_path)
                return SpeechAudio(wav_path=wav_path, duration_seconds=duration, backend="elevenlabs", envelope=envelope)
            return SpeechAudio(wav_path=mp3_path, duration_seconds=max(1.0, len(clean_text) / 14.0), backend="elevenlabs", envelope=[])

        # Native macOS `say` (supports AIFF output converted to 16kHz mono WAV via afconvert/ffmpeg)
        aiff_path = self._temp_dir / f"speech_{stamp}.aiff"
        cmd = ["say", "-r", str(self.macos_speech_rate), "-o", str(aiff_path)]
        if self.macos_voice:
            cmd.extend(["-v", self.macos_voice])
        cmd.append(clean_text)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        converted = False
        if shutil.which("afconvert"):
            res = subprocess.run(
                ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff_path), str(wav_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            converted = res.returncode == 0 and wav_path.exists()
        if not converted and shutil.which("ffmpeg"):
            res = subprocess.run(
                ["ffmpeg", "-y", "-i", str(aiff_path), "-ar", "16000", "-ac", "1", str(wav_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            converted = res.returncode == 0 and wav_path.exists()

        target = wav_path if converted else aiff_path
        envelope, duration = extract_amplitude_envelope(target) if converted else ([], max(1.0, len(clean_text) / 14.0))
        return SpeechAudio(wav_path=target, duration_seconds=duration, backend="macos_say", envelope=envelope)

    def play_audio(
        self,
        speech: SpeechAudio,
        on_level: Callable[[float, float], None] | None = None,
    ) -> bool:
        """Play synthesized audio while streaming amplitude levels for lip-sync.

        Returns True if playback finished cleanly, False if interrupted.
        """
        if speech.backend == "silent" or not speech.wav_path.exists():
            return True

        self._cancel_event.clear()
        self._pause_event.set()

        player_cmd = None
        if platform.system() == "Darwin" and shutil.which("afplay"):
            player_cmd = ["afplay", str(speech.wav_path)]
        elif shutil.which("ffplay"):
            player_cmd = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(speech.wav_path)]

        if player_cmd is None:
            logger.info("No local audio player found (afplay/ffplay); skipping audible playback.")
            return True

        with self._lock:
            self._active_proc = subprocess.Popen(
                player_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            proc = self._active_proc

        start = time.perf_counter()
        fps = 30.0
        envelope = speech.envelope or []
        paused_accum = 0.0

        try:
            while proc.poll() is None:
                if self._cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    return False

                if not self._pause_event.is_set():
                    pause_start = time.perf_counter()
                    proc.send_signal(17 if platform.system() == "Darwin" else 19)  # SIGSTOP
                    self._pause_event.wait()
                    if self._cancel_event.is_set():
                        proc.send_signal(18)  # SIGCONT
                        proc.terminate()
                        return False
                    proc.send_signal(19 if platform.system() == "Darwin" else 18)  # SIGCONT
                    paused_accum += time.perf_counter() - pause_start

                elapsed = max(0.0, time.perf_counter() - start - paused_accum)
                idx = int(elapsed * fps)
                level = envelope[idx] if idx < len(envelope) else 0.0
                if on_level is not None:
                    on_level(level, elapsed)
                time.sleep(1.0 / fps)

            return not self._cancel_event.is_set()
        finally:
            if on_level is not None:
                on_level(0.0, speech.duration_seconds)
            with self._lock:
                self._active_proc = None

    def pause(self) -> None:
        self._pause_event.clear()

    def resume(self) -> None:
        self._pause_event.set()

    def stop(self) -> None:
        """Immediately interrupt active playback."""
        self._cancel_event.set()
        self._pause_event.set()
        with self._lock:
            if self._active_proc is not None and self._active_proc.poll() is None:
                try:
                    self._active_proc.terminate()
                except Exception:
                    pass
